"""Controller: public NVARC → Qwen3.8-27B direct xhigh answers (+ tool agent with leftover time) → safe merge.

competition  (scoring rerun): all hidden tasks, 11.5-hour budget.
validate     (normal commit): a seeded subset of public evaluation tasks with the same
             per-task time budget, then a paired NVARC-only vs hybrid score.

NVARC runs until its queue is empty (capped so the agent keeps a minimum window) while
vLLM 0.32 installs offline into an isolated venv on CPU. The agent then works through
tasks most-uncertain-for-NVARC first. A valid submission exists at every stage:
placeholder → NVARC-only → hybrid.
"""
import argparse
import glob
import json
import os
import random
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import traceback
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from arc.codegen import merge_attempts, vote
from arc.data import read_json, validate_challenges, write_json
from arc.hybrid import merge_answers
from arc.nvarc_public import load_candidates, qwen_queue, uncertainty
from arc.processes import ManagedProcess, wait_for_gpu_release
from arc.submission import score_submission, validate_submission

NVARC_DIR = ROOT/'third_party/nvarc_perfpatch'


def rerun_mode():
    return os.getenv('KAGGLE_IS_COMPETITION_RERUN', '').lower() in {'1', 'true', 'yes'}


def competition_dir(root):
    if root:
        return Path(root)
    for path in [Path('/kaggle/input/competitions/arc-prize-2026-arc-agi-2'),
                 Path('/kaggle/input/arc-prize-2026-arc-agi-2')]:
        if path.is_dir():
            return path
    raise FileNotFoundError('Attach the ARC Prize 2026 ARC-AGI-2 competition data')


MERLIN_ROOT = Path('/kaggle/tmp/merlin-engine')  # must match the path the env was built at (editable install)


def find_inputs(input_root='/kaggle/input'):
    configs = glob.glob(f'{input_root}/**/config.json', recursive=True)
    nvarc = [Path(p).parent for p in configs if 'qwen3_4b_grids15_sft139' in p]
    # The Merlin 27B checkpoint ships an MTP draft head and calibrated KV scales next to its config.
    weights = [Path(p).parent for p in configs
               if (Path(p).parent/'model-mtp.safetensors').exists() and (Path(p).parent/'kv_scales.safetensors').exists()]
    env = [Path(p) for p in glob.glob(f'{input_root}/**/merlin_env.tar.gz', recursive=True)]
    if len(nvarc) != 1 or len(weights) != 1 or len(env) != 1:
        raise ValueError(f'Expected one NVARC model, one Merlin 27B checkpoint and one Merlin env: {nvarc} {weights} {env}')
    return nvarc[0], weights[0], env[0]


def cuda_link_dir(work):
    """FlashInfer JIT links with -lcuda; Kaggle ships only libcuda.so.1."""
    link = Path(work)/'cudalink'
    link.mkdir(exist_ok=True)
    lines = subprocess.run('ldconfig -p', shell=True, capture_output=True, text=True).stdout.splitlines()
    lib = next((l.split('=>')[1].strip() for l in lines if 'libcuda.so.1 ' in l and '=>' in l), None)
    lib = lib or next(iter(glob.glob('/usr/local/nvidia/lib64/libcuda.so.1') +
                           glob.glob('/usr/lib/x86_64-linux-gnu/libcuda.so.1')), None)
    if lib and not (link/'libcuda.so').exists():
        (link/'libcuda.so').symlink_to(lib)
    return link


def merlin_instance(gpu, weights, config, work, link, extra_env=None):
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(('PYTHON', 'VIRTUAL_ENV', 'UNSLOTH')) and k not in ('CUDA_HOME', 'CUDA_PATH')}
    # Kaggle exports CUDA_HOME=/usr/local/cuda (12.5); Merlin must use its venv's locked CUDA 13 toolkit.
    env.update(GPUS=str(gpu), PORT=str(8100+gpu), KV_BYTES=str(config['kv_bytes']),
               CACHE_ROOT=str(work/f'mcache{gpu}'), PATH=f"{MERLIN_ROOT}/venv/bin:{os.environ['PATH']}",
               LIBRARY_PATH=f"{link}:{os.environ.get('LIBRARY_PATH', '')}", HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
               PYTHONNOUSERSITE='1')
    env.update(extra_env or {})
    command = [str(MERLIN_ROOT/'venv/bin/python'), str(MERLIN_ROOT/'tools/merlin/launch.py'), '--profile', config['merlin_profile'],
               '--', str(weights), '--max-num-seqs', str(config['streams_per_gpu']), '--max-model-len', str(config['max_model_len'])]
    return ManagedProcess(command, work/f'merlin{gpu}.log', env=env, cwd=MERLIN_ROOT)


def wait_ready(process, port, deadline):
    while time.time() < deadline:
        if process.process.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(f'http://127.0.0.1:{port}/v1/models', timeout=5) as response:
                if json.loads(response.read()).get('data'):
                    return True
        except (OSError, ValueError):
            pass
        time.sleep(10)
    return False


def nvarc_only(challenges, candidates):
    return {task_id: [merge_attempts([c['grid'] for c in candidates[task_id][i][:2]], [], [], test['input'])
                      for i, test in enumerate(task['test'])] for task_id, task in challenges.items()}


def second_slot(ranked, samples, picks, i):
    """Qwen's grids for the slot next to NVARC #1, best first (v2 behaviour unless the picker adds information).

    v2 used Qwen's voted answers. A picker choice (made after seeing NVARC's candidates and Qwen's answers) is put
    first when it differs from NVARC #1, unless two Qwen samples agree on a different grid.
    """
    voted = vote(samples, i)
    pick = next((p['grid'] for p in reversed(picks) if p['test_index'] == i), None)
    top = ranked[0]['grid'] if ranked else None
    if pick is None or pick == top:
        return voted
    answers = [x['test_outputs'][i] for x in samples if x['test_outputs'][i] is not None]
    if voted and voted[0] != pick and answers.count(voted[0]) >= 2:
        return voted
    return [pick] + [g for g in voted if g != pick]


def agreement_merge(challenges, candidates, direct):
    """Oct-23 design merge: agreed grid first (two Qwen answers, or Qwen = NVARC top-2), then NVARC #1 → Qwen →
    NVARC #2; always exactly 2 attempts."""
    submission = {}
    for task_id, task in challenges.items():
        samples = ((direct or {}).get(task_id) or {}).get('samples') or []
        rows = []
        for i, test in enumerate(task['test']):
            nv = [c['grid'] for c in candidates[task_id][i][:2]]
            qwen = [x['test_outputs'][i] for x in samples if x['test_outputs'][i] is not None]
            # NVARC found nothing: Qwen's answers lead and the test input is only a last-resort filler.
            rows.append(merge_answers(nv, qwen) if nv else merge_answers([], qwen + [test['input']]))
        submission[task_id] = rows
    return submission


def hybrid(challenges, candidates, agent, direct=None, config=None):
    if (config or {}).get('direct_merge') == 'agreement' and not any((agent or {}).values()):
        return agreement_merge(challenges, candidates, direct)
    submission = {}
    for task_id, task in challenges.items():
        state = agent.get(task_id) or {}
        verified = state.get('verified') or []
        partial = state.get('best_partial')
        samples = ((direct or {}).get(task_id) or {}).get('samples') or []
        # Direct-stage programs verified on every demo count like verified agent programs.
        checked = verified + [x for x in samples if x.get('verified')]
        unchecked = sorted((x for x in samples if not x.get('verified')), key=lambda x: -(x.get('closeness') or 0))
        picks = ((direct or {}).get(task_id) or {}).get('picks') or []
        submission[task_id] = [
            merge_attempts([c['grid'] for c in candidates[task_id][i][:2]], vote(checked, i),
                           [partial['test_outputs'][i]] if partial and partial['test_outputs'][i] else [],
                           test['input'], second_slot(candidates[task_id][i], unchecked, picks, i))
            for i, test in enumerate(task['test'])]
    return submission


def paired_report(challenges, solutions, agent, base, merged, direct=None):
    sol = {k: solutions[k] for k in challenges}
    report = {'nvarc_only': score_submission(challenges, sol, base), 'hybrid': score_submission(challenges, sol, merged)}
    for value in report.values():
        value.pop('per_task')
    gained, lost, verified_outputs, verified_correct = [], [], 0, 0
    for task_id in challenges:
        verified = (agent.get(task_id) or {}).get('verified') or []
        for i, expected in enumerate(sol[task_id]):
            hit_base, hit_merged = expected in base[task_id][i].values(), expected in merged[task_id][i].values()
            if hit_merged and not hit_base:
                gained.append(f'{task_id}:{i}')
            if hit_base and not hit_merged:
                lost.append(f'{task_id}:{i}')
            top = vote(verified, i)
            if top:
                verified_outputs += 1
                verified_correct += top[0] == expected
    report.update(gained=gained, lost=lost, verified_outputs=verified_outputs, verified_correct=verified_correct)
    # Direct xhigh answers on their own: any sample correct (pass@samples) and the voted top answer.
    answered = any_correct = top_correct = 0
    for task_id in challenges:
        samples = ((direct or {}).get(task_id) or {}).get('samples') or []
        for i, expected in enumerate(sol[task_id]):
            top = vote(samples, i)
            if top:
                answered += 1
                top_correct += top[0] == expected
                any_correct += expected in top
    report.update(direct_answered_outputs=answered, direct_top_correct=top_correct, direct_any_correct=any_correct)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['validate', 'competition'], required=True)
    parser.add_argument('--config', default=str(ROOT/'configs/pipeline.json'))
    parser.add_argument('--input-root')
    parser.add_argument('--output', default='/kaggle/working/submission.json')
    parser.add_argument('--work-root', default='/kaggle/tmp')
    parser.add_argument('--started-at', type=float)
    parser.add_argument('--tasks', type=int, help='validation subset size (overrides config)')
    args = parser.parse_args()
    started = args.started_at or time.time()
    config = read_json(args.config)
    if rerun_mode() and args.mode != 'competition':
        raise ValueError('A scoring rerun must use competition mode')
    data_dir = competition_dir(args.input_root)
    name = 'arc-agi_test_challenges.json' if args.mode == 'competition' else 'arc-agi_evaluation_challenges.json'
    challenges = read_json(data_dir/name)
    validate_challenges(challenges)
    output = Path(args.output).resolve()
    write_json(output, {k: [{'attempt_1': p['input'], 'attempt_2': p['input']} for p in t['test']]
                        for k, t in challenges.items()})
    selected, scale = challenges, 1.
    if args.mode == 'validate':
        n = args.tasks or config['validation_tasks']
        ids = random.Random(config['validation_seed']).sample(sorted(challenges), min(n, len(challenges)))
        if config.get('validation_task_ids'):  # a fixed, named subset overrides the seeded sample
            ids = [t for t in config['validation_task_ids'] if t in challenges]
        selected = {k: challenges[k] for k in sorted(ids)}
        scale = len(selected)/config['full_test_tasks']
    total = config['total_seconds']
    nvarc_end = started+max(1800, scale*(total-config['agent_min_seconds']))
    Path(args.work_root).mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix='arc-pipeline-', dir=args.work_root))
    report_path = output.parent/'pipeline_report.json'
    ManagedProcess.registry_path = output.parent/'pipeline_processes.json'
    report = {'mode': args.mode, 'tasks': len(selected), 'outputs': sum(len(t['test']) for t in selected.values()),
              'scale': scale, 'config': config, 'stages': {}}
    processes = []

    def stage(phase):
        report['phase'] = phase
        report['elapsed_seconds'] = time.time()-started
        write_json(report_path, report)
        print(f'ARC_STAGE {time.time()-started:8.0f}s {phase}', flush=True)

    def terminate(signum, frame):
        raise SystemExit(128+signum)

    signal.signal(signal.SIGTERM, terminate)
    run_input = work/'challenges.json'
    write_json(run_input, selected)
    candidates = {k: [[] for _ in t['test']] for k, t in selected.items()}
    try:
        stage('preflight')
        nvarc_model, weights, env_tar = find_inputs()
        # The NVARC utility script puts its own torch on PYTHONPATH: Merlin processes must not inherit it.
        isolated = {k: v for k, v in os.environ.items() if not k.startswith(('PYTHON', 'VIRTUAL_ENV', 'UNSLOTH'))}
        installer = ManagedProcess(['bash', '-c', f'rm -rf {MERLIN_ROOT} && mkdir -p {MERLIN_ROOT.parent} && '
                                    f'tar -xzf {env_tar} -C {MERLIN_ROOT.parent} && '
                                    # Merlin 3.0.0 was built on glibc 2.38; Kaggle's pinned image has 2.35 (see glibc_compat).
                                    f'{MERLIN_ROOT}/venv/bin/python -I {ROOT}/src/arc/glibc_compat.py {MERLIN_ROOT} && '
                                    f'{MERLIN_ROOT}/venv/bin/python -I -c "import torch, vllm, vllm._C_stable_libtorch, '
                                    'vllm._moe_C_stable_libtorch; print(torch.__version__, vllm.__version__)"'], work/'merlin_unpack.log',
                                   env=isolated)
        processes.append(installer)
        if config.get('preload_qwen_weights'):
            # Warm the page cache with the Qwen checkpoint while NVARC trains (it barely touches this disk): the
            # servers otherwise read 16 GB from Kaggle's network filesystem after NVARC, with the GPUs idle.
            processes.append(ManagedProcess(['bash', '-c', f'cat {weights}/*.safetensors > /dev/null; echo warmed'],
                                            work/'preload.log', env=isolated))

        stage('nvarc')
        env = dict(os.environ, UNSLOTH_DISABLE_STATISTICS='1', TRITON_PTXAS_PATH='/usr/local/cuda/bin/ptxas',
                   OMP_NUM_THREADS='12', ARC_NVARC_MODEL=str(nvarc_model),
                   ARC_NVARC_TRAIN_AUG=str(config['nvarc_train_aug']), ARC_NVARC_EVAL_AUG=str(config['nvarc_eval_aug']),
                   ARC_NVARC_ORDER='small_first')  # capped run: finish as many tasks as possible; the agent takes the rest
        nvarc_out = work/'nvarc_outputs'
        nvarc = ManagedProcess([sys.executable, NVARC_DIR/'starter.py', '--end-time', nvarc_end,
                                '--challenges', run_input, '--output', nvarc_out, '--flag-dir', work/'nvarc_flags'],
                               work/'nvarc.log', env=env, cwd=NVARC_DIR)
        processes.append(nvarc)
        nvarc_started = time.time()
        rc = nvarc.wait_until(nvarc_end+300)  # workers stop themselves at nvarc_end
        nvarc.stop()
        candidates, errors = load_candidates(selected, nvarc_out)
        report['stages']['nvarc'] = {'return_code': rc, 'seconds': time.time()-nvarc_started, 'read_errors': errors[:20],
                                     'outputs_with_candidates': sum(bool(c) for v in candidates.values() for c in v)}
        base = nvarc_only(selected, candidates)
        current = read_json(output)
        current.update(base)
        validate_submission(challenges, current)
        write_json(output, current)
        write_json(output.parent/'nvarc_candidates.json', candidates)

        stage('agent_setup')
        if installer.wait_until(time.time()+1200) != 0:
            raise RuntimeError('Merlin env unpack failed; see merlin_unpack.log')
        report['runtime'] = (work/'merlin_unpack.log').read_text().strip()[-200:]
        wait_for_gpu_release(time.time()+180)
        link = cuda_link_dir(work)
        hard_end = started+total-config['finalize_seconds']
        ready = []
        first = merlin_instance(0, weights, config, work, link)
        processes.append(first)
        if not wait_ready(first, 8100, min(hard_end-1800, time.time()+config['server_start_seconds'])):
            report['stages']['server_retry'] = (work/'merlin0.log').read_text()[-1500:]
            first.stop()
            subprocess.run('pkill -9 -f EngineCore', shell=True)
            first = merlin_instance(0, weights, config, work, link, {'VLLM_USE_FLASHINFER_SAMPLER': '0'})
            processes.append(first)
            if not wait_ready(first, 8100, min(hard_end-1800, time.time()+config['server_start_seconds'])):
                raise RuntimeError('Merlin did not start; see merlin0.log')
            config['flashinfer_sampler_off'] = True
        ready.append(8100)
        extra = {'VLLM_USE_FLASHINFER_SAMPLER': '0'} if config.get('flashinfer_sampler_off') else {}
        others = [(gpu, merlin_instance(gpu, weights, config, work, link, extra)) for gpu in (1, 2, 3)]
        processes += [p for _, p in others]
        for gpu, proc in others:
            if wait_ready(proc, 8100+gpu, min(hard_end-1500, time.time()+config['server_start_seconds'])):
                ready.append(8100+gpu)
            else:
                proc.stop()
        report['stages']['server'] = {'ready_ports': ready, 'ready_after_seconds': time.time()-started}

        stage('direct')
        agent_end = hard_end
        if args.mode == 'validate':
            # Same per-task Qwen time as a full run, but never less than one full xhigh sample needs (a sample is
            # one long request, so a short scaled window would cut every sample off; see report['config']).
            window = scale*(total-config['finalize_seconds']-900)-report['stages']['nvarc']['seconds']
            agent_end = min(hard_end, time.time()+max(config['validation_min_qwen_seconds'], window))
        report['stages']['qwen_window_seconds'] = agent_end-time.time()
        order = sorted(selected, key=lambda k: (-uncertainty(candidates[k]), k))
        write_json(work/'order.json', order)
        urls = ','.join(f'http://127.0.0.1:{port}/v1' for port in ready)
        direct_out = work/'direct_results.json'
        command = [sys.executable, ROOT/'scripts/run_direct_stage.py', '--challenges', run_input, '--order', work/'order.json',
                   '--deadline', agent_end, '--output', direct_out, '--telemetry', work/'direct_telemetry.jsonl',
                   '--base-url', urls, '--streams', config['direct_streams_per_gpu']*len(ready),
                   '--samples', config['direct_samples'], '--think-tokens', config['direct_think_tokens'],
                   '--answer-tokens', config['direct_answer_tokens'], '--effort', config['direct_effort'],
                   '--temperature', config['direct_temperature'], '--answer', config['direct_answer'],
                   '--repairs', config['direct_repairs'], '--repair-min', config['direct_repair_min'],
                   '--repair-think-tokens', config['direct_repair_think_tokens'],
                   '--min-think-tokens', config['direct_min_think_tokens']]
        command += ['--per-test'] if config.get('direct_per_test') else []
        if config.get('direct_tail_rate'):
            command += ['--tail-rate', config['direct_tail_rate'], '--tail-min-think', config['direct_tail_min_think'],
                        '--tail-margin', config['direct_tail_margin']]
        if config.get('queue_fraction') is not None:  # Oct-23 design: skip confident NVARC outputs
            queue, states = qwen_queue(candidates, config['queue_fraction'], config['confidence_loss'],
                                       config['confidence_vote'])
            write_json(work/'queue.json', [list(k) for k in queue])
            report['stages']['queue'] = {'outputs': len(states), 'queued': len(queue),
                                         'missing': sum(s['missing'] for s in states.values()),
                                         'confident_skipped': sum(s['confident'] for s in states.values())}
            command += ['--queue', work/'queue.json', '--nvarc-candidates', output.parent/'nvarc_candidates.json',
                        '--retry-until-agree', config['retry_until_agree'],
                        '--min-launch-seconds', config['first_attempt_cutoff_seconds'] if args.mode == 'competition'
                        else config['validation_min_launch_seconds']]
            command += ['--budget-formula'] if config.get('budget_formula') else []
        pick_window = config.get('pick_window') if args.mode == 'competition' else config.get('validation_pick_window')
        if pick_window:
            command += ['--nvarc-candidates', output.parent/'nvarc_candidates.json', '--pick-window', pick_window,
                        '--pick-think-tokens', config['pick_think_tokens'], '--pick-candidates', config['pick_candidates']]
        direct_proc = ManagedProcess(command, work/'direct.log', cwd=work)
        processes.append(direct_proc)
        direct_rc = direct_proc.wait_until(agent_end+120)
        direct_proc.stop()
        report['stages']['direct'] = {'return_code': direct_rc}
        try:
            report['stages']['direct'].update(json.loads((work/'direct.log').read_text().strip().splitlines()[-1]))
        except (ValueError, IndexError):
            pass
        direct = read_json(direct_out) if direct_out.is_file() else {}
        current = read_json(output)
        current.update(hybrid(selected, candidates, {}, direct, config))
        validate_submission(challenges, current)
        write_json(output, current)

        results = {}
        if agent_end-time.time() > config['agent_after_direct_min_seconds']:
            stage('agent')
            agent_out = work/'agent_results.json'
            command = [sys.executable, ROOT/'scripts/run_agent_stage.py', '--challenges', run_input, '--order', work/'order.json',
                       '--deadline', agent_end, '--output', agent_out, '--telemetry', work/'agent_telemetry.jsonl',
                       '--base-url', urls, '--streams', config['streams_per_gpu']*len(ready)]
            for key in ['attempts', 'think_tokens', 'turn_tokens', 'attempt_tokens', 'context_tokens',
                        'turn_timeout', 'effort', 'temperature', 'max_turns', 'max_turns_extended', 'give_up_submits']:
                command += ['--'+key.replace('_', '-'), config[key]]
            agent = ManagedProcess(command, work/'agent.log', cwd=work)
            processes.append(agent)
            agent_rc = agent.wait_until(agent_end+120)
            agent.stop()
            report['stages']['agent'] = {'return_code': agent_rc}
            try:
                report['stages']['agent'].update(json.loads((work/'agent.log').read_text().strip().splitlines()[-1]))
            except (ValueError, IndexError):
                pass
            results = read_json(agent_out) if agent_out.is_file() else {}

        stage('merge')
        merged = hybrid(selected, candidates, results, direct, config)
        current = read_json(output)
        current.update(merged)
        validate_submission(challenges, current)
        write_json(output, current)
        solutions_path = data_dir/'arc-agi_evaluation_solutions.json'
        if args.mode == 'validate' and solutions_path.is_file():
            report['validation'] = paired_report(selected, read_json(solutions_path), results, base, merged, direct)
        report['status'] = 'completed'
    except (Exception, SystemExit) as error:
        report['status'] = 'degraded'
        report['error'] = f'{type(error).__name__}: {error}'
        traceback.print_exc()
    finally:
        for process in reversed(processes):
            try:
                process.stop()
            except Exception as error:
                report.setdefault('cleanup_errors', []).append(str(error))
        validate_submission(challenges, read_json(output))
        report['elapsed_seconds'] = time.time()-started
        logs = output.parent/'pipeline_logs'
        logs.mkdir(exist_ok=True)
        for path in work.iterdir():
            if path.suffix in {'.log', '.jsonl'} or path.name in {'agent_results.json', 'direct_results.json'}:
                shutil.copy2(path, logs/path.name)
        write_json(report_path, report)
        print(json.dumps({k: v for k, v in report.items() if k != 'config'}), flush=True)
    return 0 if report['status'] == 'completed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
