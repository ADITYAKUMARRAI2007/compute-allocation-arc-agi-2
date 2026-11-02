"""Bounded Qwen diagnostic using saved, label-free NVARC candidates.

This deliberately cannot run as a competition rerun. It avoids repeating the
already verified NVARC stage while diagnosing model loading and grid serving.
"""
import argparse
import json
import signal
import sys
import tempfile
import time
import traceback
from dataclasses import asdict, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from arc.data import read_json, write_json
from arc.hybrid import HybridConfig, vllm_command
from arc.processes import ManagedProcess, cache_capacity_from_log, gpu_inventory, wait_for_server
from arc.runtime import clean_environment, configure_cuda_linker, make_clean_venv
from arc.submission import validate_submission
from run_hybrid import initial_submission, model_paths, rerun_mode, resolve_input


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--candidates', required=True)
    parser.add_argument('--started-at', required=True, type=float)
    parser.add_argument('--profile', choices=['serving', 'full_tokens', 'final_reserve'], default='serving',
                        help='Full tokens keeps the production completion-cap formula; both profiles refuse scoring reruns')
    args = parser.parse_args()
    if rerun_mode():
        raise ValueError('The Qwen diagnostic must never run on scoring data')
    started = args.started_at
    total_seconds = {'serving': 3300, 'full_tokens': 8100, 'final_reserve': 6600}[args.profile]
    inference_seconds = {'serving': 900, 'full_tokens': 5700, 'final_reserve': 5400}[args.profile]
    startup_seconds = 900 if args.profile == 'final_reserve' else 1800
    answer_reserve = 2048 if args.profile == 'final_reserve' else 0
    hard_deadline = started+total_seconds
    output = Path('/kaggle/working')
    logs = output/'probe_logs'
    logs.mkdir(exist_ok=True)
    report = {'status': 'running', 'diagnostic_only': True, 'accuracy_evaluated': False,
              'profile': args.profile, 'final_answer_reserve_tokens': answer_reserve}
    processes = []
    ManagedProcess.registry_path = output/'probe_processes.json'
    write_json(ManagedProcess.registry_path, {})
    Path('/kaggle/tmp').mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix='arc-qwen-probe-', dir='/kaggle/tmp'))
    def phase(name):
        report['phase'] = name
        write_json(output/'qwen_probe_report.json', report)
        print('QWEN_PROBE: '+name, flush=True)
    def terminate(signum, frame):
        raise SystemExit(128+signum)
    signal.signal(signal.SIGTERM, terminate)
    try:
        challenges = read_json(resolve_input(None, 'smoke'))
        candidates = read_json(args.candidates)
        selected = {key: challenges[key] for key in candidates}
        write_json(work/'challenges.json', selected)
        report.update(tasks=len(selected), outputs=sum(len(t['test']) for t in selected.values()),
                      gpu_inventory=gpu_inventory())
        env, report['cuda_linker'] = configure_cuda_linker(clean_environment(), work/'cuda_link')
        # Retain complete output coverage if installation or model loading fails.
        write_json(output/'submission.json', initial_submission(challenges))
        _, model, wheels, _ = model_paths(None, None, None, None)
        manifest = read_json(wheels/'manifest.json')
        phase('offline_install')
        target = work/'runtime'
        installer = ManagedProcess([sys.executable, ROOT/'scripts/install_qwen_runtime.py',
                                    '--wheel-dir', wheels, '--target', target], logs/'install.log')
        processes.append(installer)
        staged_model = work/'model'
        stager = ManagedProcess([sys.executable, ROOT/'scripts/stage_qwen_model.py',
                                 '--source', model, '--target', staged_model,
                                 '--manifest', logs/'checkpoint_manifest.json',
                                 '--deadline', min(time.time()+900, hard_deadline-60)], logs/'staging.log')
        processes.append(stager)
        if installer.wait_until(min(time.time()+600, hard_deadline-60)) != 0:
            raise RuntimeError('Offline runtime install failed or timed out')
        installer.stop()
        if stager.wait_until(min(time.time()+600, hard_deadline-60)) != 0:
            raise RuntimeError('Local checkpoint staging failed or timed out')
        stager.stop()
        report['checkpoint_staging'] = read_json(logs/'checkpoint_manifest.json')
        model = staged_model
        python, versions = make_clean_venv(target, work/'venv', manifest,
                                          deadline=min(time.time()+180, hard_deadline-60))
        report['isolated_versions'] = versions
        config = replace(HybridConfig(), mode='smoke', total_seconds=total_seconds, nvarc_seconds=1,
                         server_start_reserve_seconds=startup_seconds, finalize_reserve_seconds=60,
                         first_attempt_cutoff_seconds=0,
                         confidence_loss=0, queue_fraction=1., max_retries=0)
        if args.profile == 'serving':
            config = replace(config, min_completion_tokens=8192, max_completion_tokens=8192,
                             base_completion_tokens=8192)
        config.validate()
        write_json(work/'config.json', asdict(config))
        env.update(HF_HOME=str(work/'hf'), VLLM_CACHE_ROOT=str(work/'vllm_cache'),
                   FLASHINFER_WORKSPACE_BASE=str(work/'flashinfer_cache'))
        phase('loading_local_qwen')
        server_started = time.time()
        server_command = vllm_command(python, model, config)
        if answer_reserve:
            server_command += ['--reasoning-config', json.dumps({'reasoning_start_str': '<think>',
                                                                'reasoning_end_str': '</think>'})]
        server = ManagedProcess(server_command, logs/'vllm.log', env=env, cwd=work)
        processes.append(server)
        wait_for_server(server, min(time.time()+startup_seconds, hard_deadline-60))
        report['startup_seconds'] = time.time()-server_started
        capacity = cache_capacity_from_log(logs/'vllm.log')
        report['measured_kv_token_budget_with_margin'] = capacity
        if answer_reserve:
            phase('checking_thinking_budget')
            canary = ManagedProcess([python, '-I', ROOT/'scripts/check_qwen_budget.py',
                                     '--model-path', model, '--output', logs/'budget_canary.json',
                                     '--deadline', min(time.time()+120, hard_deadline-60)],
                                    logs/'budget_canary.log', env=env, cwd=work)
            processes.append(canary)
            if canary.wait_until(min(time.time()+120, hard_deadline-60)) != 0:
                raise RuntimeError('Thinking-budget canary failed; skip expensive ARC calls')
            canary.stop()
            report['budget_canary'] = read_json(logs/'budget_canary.json')
        phase('direct_grid_calls')
        deadline = min(time.time()+inference_seconds, hard_deadline-60)
        client_command = [python, '-I', ROOT/'scripts/run_qwen_stage.py',
                                 '--challenges', work/'challenges.json', '--nvarc', args.candidates,
                                 '--model-path', model, '--config', work/'config.json',
                                 '--deadline', deadline, '--output', output/'probe_submission.json',
                                 '--telemetry', logs/'qwen_telemetry.jsonl', '--kv-token-budget', capacity]
        if answer_reserve:
            client_command += ['--final-answer-reserve', answer_reserve]
        client = ManagedProcess(client_command, logs/'qwen.log', env=env, cwd=work)
        processes.append(client)
        rc = client.wait_until(deadline)
        report['client_return_code'] = rc
        if rc not in (0, None):
            raise RuntimeError(f'Qwen client failed: {rc}')
        predicted = read_json(output/'probe_submission.json')
        validate_submission(selected, predicted)
        all_predictions = read_json(output/'submission.json')
        all_predictions.update(predicted)
        validate_submission(challenges, all_predictions)
        write_json(output/'submission.json', all_predictions)
        events = []
        for line in (logs/'qwen_telemetry.jsonl').read_text().splitlines():
            try:
                events.append(json.loads(line))
            except ValueError:
                pass  # A deadline can interrupt the last telemetry write.
        report.update(completed_calls=len(events), valid_grid_calls=sum(e.get('grid') is not None for e in events))
        if not report['valid_grid_calls']:
            raise RuntimeError('No valid final grids; serving and ARC completion remain unverified')
        report['status'] = 'completed'
    except (Exception, SystemExit) as error:
        report.update(status='degraded', error=f'{type(error).__name__}: {error}')
        traceback.print_exc()
    finally:
        for process in reversed(processes):
            process.stop()
        report['elapsed_seconds'] = time.time()-started
        write_json(output/'qwen_probe_report.json', report)
        print(report, flush=True)
    return 0 if report['status'] == 'completed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
