"""Notebook controller for sequential NVARC and direct-grid Qwen inference.

All model processes are owned process groups. No CUDA module is imported into
the controller. Every path used for prediction accepts challenges only.
"""
import argparse
import json
import os
import shutil
import signal
import sys
import tempfile
import time
import traceback
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from arc.data import read_json, validate_challenges, write_json
from arc.hybrid import HybridConfig, vllm_command
from arc.processes import (ManagedProcess, effective_kv_tokens_from_log, full_context_slots_from_log,
                           gpu_inventory, wait_for_gpu_release, wait_for_server)
from arc.runtime import clean_environment, configure_cuda_linker, make_clean_venv, verify_manifest
from arc.submission import validate_submission


def rerun_mode():
    return os.getenv('KAGGLE_IS_COMPETITION_RERUN', '').lower() in {'1', 'true', 'yes'}


def resolve_input(root, mode):
    if root:
        directory = Path(root).resolve()
    else:
        paths = [Path('/kaggle/input/competitions/arc-prize-2026-arc-agi-2'),
                 Path('/kaggle/input/arc-prize-2026-arc-agi-2')]
        directory = next((p for p in paths if p.is_dir()), None)
        if directory is None:
            raise FileNotFoundError('Attach the official ARC Prize 2026 ARC-AGI-2 competition')
    filename = 'arc-agi_test_challenges.json' if mode == 'competition' else 'arc-agi_evaluation_challenges.json'
    return directory/filename


def run_config(base, mode, smoke_limit, rerun):
    if rerun:
        forbidden = ['ARC_COMMIT_TASKS', 'ARC_SMOKE', 'ARC_TEST_PATH', 'ARC_SMOKE_LIMIT', 'ARC_MAX_TASKS']
        leaked = [key for key in forbidden if os.getenv(key)]
        if leaked:
            raise ValueError(f'Smoke/override environment leaked into scoring: {leaked}')
        if mode != 'competition':
            raise ValueError('A scoring rerun requires competition mode')
        # A renamed smoke config must not bypass the scoring guard.
        reference = HybridConfig()
        changed = [key for key, value in asdict(reference).items()
                   if key != 'mode' and getattr(base, key) != value]
        if changed:
            raise ValueError(f'Nonstandard first-experiment settings in scoring: {changed}')
    config = replace(base, mode=mode)
    if mode == 'smoke':
        config = replace(config, total_seconds=2400, nvarc_seconds=900,
                         server_start_reserve_seconds=600, finalize_reserve_seconds=60,
                         max_completion_tokens=8192, min_completion_tokens=8192,
                         base_completion_tokens=8192, first_attempt_cutoff_seconds=0,
                         confidence_loss=0, queue_fraction=1.)
    config.validate(rerun=rerun, smoke_limit=smoke_limit)
    return config


def initial_submission(challenges):
    return {key: [{'attempt_1': pair['input'], 'attempt_2': pair['input']} for pair in task['test']]
            for key, task in challenges.items()}


def model_paths(nvarc, qwen, wheel_dir, *, input_root='/kaggle/input'):
    inputs = Path(input_root)
    if nvarc is None:
        candidates = [p.parent for p in inputs.rglob('config.json') if 'qwen3_4b_grids15_sft139' in str(p)]
        if len(candidates) != 1:
            raise ValueError(f'Attach exactly one NVARC model or specify its path: {candidates}')
        nvarc = candidates[0]
    if qwen is None:
        candidates = []
        for path in inputs.rglob('config.json'):
            if 'qwen3_4b_grids15_sft139' in str(path):
                continue
            try:
                config = read_json(path)
            except (OSError, ValueError):
                continue
            quant = config.get('quantization_config') or {}
            text = config.get('text_config', config)
            if quant.get('quant_method') == 'fp8' and text.get('hidden_size') == 5120 and text.get('num_hidden_layers') == 64:
                candidates.append(path.parent)
        if len(candidates) != 1:
            raise ValueError(f'Attach exactly one Qwen3.8-27B FP8 model or specify its path: {candidates}')
        qwen = candidates[0]
    if wheel_dir is None:
        manifests = [p for p in inputs.rglob('manifest.json') if (p.parent/'requirements.lock').is_file()]
        if len(manifests) != 1:
            raise ValueError(f'Attach exactly one prepared runtime bundle or specify its path: {manifests}')
        wheel_dir = manifests[0].parent
    for label, directory in [('NVARC', nvarc), ('Qwen', qwen)]:
        path = Path(directory)
        if not (path/'config.json').is_file() or not any(path.glob('*.safetensors')):
            raise ValueError(f'Missing {label} config or model shards: {path}')
    return Path(nvarc), Path(qwen), Path(wheel_dir)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['smoke', 'full_validation', 'competition'], required=True)
    parser.add_argument('--config', default=str(ROOT/'configs/hybrid.json'))
    parser.add_argument('--input-root')
    parser.add_argument('--nvarc-model')
    parser.add_argument('--qwen-model')
    parser.add_argument('--wheel-dir')
    parser.add_argument('--nvarc-settings', help='JSON overrides for arc.nvarc.worker (validation only)')
    parser.add_argument('--smoke-limit', type=int)
    parser.add_argument('--output', default='/kaggle/working/submission.json')
    parser.add_argument('--work-root', default='/kaggle/tmp')
    parser.add_argument('--started-at', type=float)
    args = parser.parse_args()
    started = args.started_at or time.time()
    config = run_config(HybridConfig.from_dict(read_json(args.config)), args.mode, args.smoke_limit, rerun_mode())
    challenge_path = resolve_input(args.input_root, args.mode)
    config.validate(rerun=rerun_mode(), smoke_limit=args.smoke_limit, challenge_path=challenge_path)
    challenges = read_json(challenge_path)
    validate_challenges(challenges)
    output = Path(args.output).resolve()
    write_json(output, initial_submission(challenges))
    work_root = Path(args.work_root)
    work_root.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix='arc-hybrid-', dir=work_root))
    report_path = output.parent/'hybrid_run_report.json'
    ManagedProcess.registry_path = output.parent/'hybrid_processes.json'
    write_json(ManagedProcess.registry_path, {})
    report = {'mode': args.mode, 'started_at': started, 'work_directory': str(work),
              'input_path': str(challenge_path), 'tasks': len(challenges),
              'outputs': sum(len(t['test']) for t in challenges.values()), 'stages': {}, 'status': 'running'}
    processes = []
    qwen_output = None
    def stage(phase):
        report['phase'] = phase
        write_json(report_path, report)
        print(f'ARC_STAGE: {phase}', flush=True)
    def terminate(signum, frame):
        raise SystemExit(128+signum)
    old_signal = signal.signal(signal.SIGTERM, terminate)
    try:
        stage('preflight')
        selected = challenges
        if args.mode == 'smoke':
            limit = args.smoke_limit or 2
            if limit <= 0:
                raise ValueError('Smoke task limit must be positive')
            def cells(task):
                grids = [g for pair in task['train'] for g in pair.values()]
                grids += [pair['input'] for pair in task['test']]
                return sum(len(g)*len(g[0]) for g in grids)
            selected = {key: challenges[key] for key in sorted(challenges, key=lambda k: (cells(challenges[k]), k))[:limit]}
        # Full output coverage is preserved even for a smoke subset; inference
        # receives a separate file, never a modified official input.
        run_input = work/challenge_path.name
        write_json(run_input, selected)
        config_file = work/'config.json'
        write_json(config_file, asdict(config))
        report['gpu_inventory'] = gpu_inventory()
        if rerun_mode() and args.nvarc_settings:
            raise ValueError('NVARC setting overrides are forbidden in scoring reruns')
        nvarc_model, qwen_model, wheels = model_paths(args.nvarc_model, args.qwen_model, args.wheel_dir)
        manifest = read_json(wheels/'manifest.json')
        # Fast compatibility/file checks happen here. Full SHA-256 verification
        # runs before pip inside the background installer while NVARC trains.
        verify_manifest(wheels, manifest, check_hashes=False)
        report['runtime_manifest'] = {key: manifest[key] for key in ['python', 'system', 'machine', 'requirements']}
        install_target = work/'qwen_runtime'
        installer = ManagedProcess([sys.executable, ROOT/'scripts/install_qwen_runtime.py',
                                    '--wheel-dir', wheels, '--target', install_target],
                                  work/'qwen_install.log', env=clean_environment())
        processes.append(installer)
        staged_model = work/'qwen_model'
        staging_manifest = work/'qwen_model_manifest.json'
        stager = ManagedProcess([sys.executable, ROOT/'scripts/stage_qwen_model.py',
                                 '--source', qwen_model, '--target', staged_model,
                                 '--manifest', staging_manifest,
                                 '--deadline', started+config.nvarc_seconds+config.server_start_reserve_seconds],
                                work/'qwen_stage.log', env=clean_environment())
        processes.append(stager)
        # Our NVARC stage runs on the same isolated torch/transformers runtime as
        # vLLM, so the install must finish first. Checkpoint staging continues.
        stage('install_runtime')
        install_rc = installer.wait_until(min(time.time()+config.server_start_reserve_seconds,
                                              started+config.nvarc_seconds))
        installer.stop()
        if install_rc != 0:
            raise RuntimeError(f'Offline runtime installation failed or timed out: {install_rc}')
        python, versions = make_clean_venv(install_target, work/'qwen_venv', manifest,
                                          deadline=min(time.time()+180, started+config.nvarc_seconds))
        report['isolated_versions'] = versions
        report['stages']['install'] = {'finished_after_seconds': time.time()-started}
        stage('nvarc')
        results = work/'nvarc_results'
        nvarc_deadline = min(started+config.nvarc_seconds, started+config.total_seconds-config.finalize_reserve_seconds)
        env = clean_environment()
        env.update(OMP_NUM_THREADS='12', PYTHONHASHSEED='0', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                   HF_HOME=str(work/'hf_cache'), TOKENIZERS_PARALLELISM='false')
        command = [python, ROOT/'src/arc/nvarc/worker.py', '--challenges', run_input, '--model', nvarc_model,
                   '--output', results, '--end-time', nvarc_deadline]
        if args.nvarc_settings:
            command += ['--settings', args.nvarc_settings]
        nvarc_started = time.time()
        nvarc = ManagedProcess(command, work/'nvarc.log', env=env, cwd=work)
        processes.append(nvarc)
        rc = nvarc.wait_until(nvarc_deadline)
        nvarc.stop()
        stage('collect_nvarc')
        report['stages']['nvarc'] = {'return_code': rc, 'elapsed_seconds': time.time()-nvarc_started,
                                     'deadline_enforced': rc is None}
        from arc.nvarc.views import collect
        candidates_path = work/'nvarc_candidates.json'
        nv_candidates, nvarc_errors = collect(selected, results)
        write_json(candidates_path, nv_candidates)
        report['stages']['nvarc']['result_errors'] = nvarc_errors
        report['stages']['nvarc']['tasks_finished'] = len(list(results.glob('*.json')))
        # Preserve NVARC predictions in the final file before starting Qwen.
        from arc.hybrid import merge_answers
        nv_candidates = read_json(candidates_path)
        report['stages']['nvarc']['outputs_with_candidates'] = sum(bool(value) for rows in nv_candidates.values() for value in rows)
        report['stages']['nvarc']['total_inference_outputs'] = sum(len(task['test']) for task in selected.values())
        current = read_json(output)
        for key, task in selected.items():
            current[key] = [merge_answers([c['grid'] for c in nv_candidates[key][index][:2]] or [pair['input']], [])
                            for index, pair in enumerate(task['test'])]
        validate_submission(challenges, current)
        write_json(output, current)
        write_json(output.parent/'nvarc_candidates.json', nv_candidates)
        handoff_deadline = min(time.time()+60, started+config.total_seconds-config.finalize_reserve_seconds)
        wait_for_gpu_release(handoff_deadline)
        stage('gpu_handoff_verified')
        report['gpu_release_verified'] = True
        install_deadline = min(started+config.total_seconds-config.finalize_reserve_seconds,
                               time.time()+config.server_start_reserve_seconds)
        if stager.wait_until(install_deadline) != 0:
            raise RuntimeError('Local checkpoint staging failed or timed out; see qwen_stage.log')
        stager.stop()
        staged = read_json(staging_manifest)
        if not staged.get('complete') or not staged.get('readback_verified'):
            raise RuntimeError('Local checkpoint copy did not pass readback verification')
        report['checkpoint_staging'] = staged
        qwen_model = staged_model
        qwen_env, report['cuda_linker'] = configure_cuda_linker(clean_environment(), work/'cuda_link')
        stage('starting_vllm')
        # All model/cache scratch is run-local and outside submitted artifacts.
        qwen_env.update(HF_HOME=str(work/'hf_cache'), VLLM_CACHE_ROOT=str(work/'vllm_cache'),
                        FLASHINFER_WORKSPACE_BASE=str(work/'flashinfer_cache'))
        server = ManagedProcess(vllm_command(python, qwen_model, config), work/'vllm.log', env=qwen_env, cwd=work)
        processes.append(server)
        server_deadline = min(time.time()+config.server_start_reserve_seconds,
                              started+config.total_seconds-config.finalize_reserve_seconds)
        wait_for_server(server, server_deadline)
        kv_budget = effective_kv_tokens_from_log(work/'vllm.log', config.max_context)
        full_slots = min(config.max_num_seqs, full_context_slots_from_log(work/'vllm.log', config.max_context))
        stage('qwen_direct_grid_inference')
        report['measured_kv_token_budget_with_margin'] = kv_budget
        report['measured_full_context_request_slots_with_margin'] = full_slots
        qwen_deadline = min(started+config.total_seconds-config.finalize_reserve_seconds,
                            time.time()+config.qwen_seconds)
        qwen_output = work/'qwen_submission.json'
        qwen = ManagedProcess([python, '-I', ROOT/'scripts/run_qwen_stage.py', '--challenges', run_input,
                                '--nvarc', candidates_path, '--model-path', qwen_model, '--config', config_file,
                                '--deadline', qwen_deadline, '--output', qwen_output, '--telemetry', work/'qwen_telemetry.jsonl',
                                '--kv-token-budget', kv_budget, '--full-context-slots', full_slots],
                               work/'qwen.log', env=qwen_env, cwd=work)
        processes.append(qwen)
        qwen_started = time.time()
        qwen_rc = qwen.wait_until(qwen_deadline)
        qwen.stop()
        report['stages']['qwen'] = {'return_code': qwen_rc, 'elapsed_seconds': time.time()-qwen_started,
                                   'deadline_enforced': qwen_rc is None}
        telemetry = work/'qwen_telemetry.jsonl'
        events = []
        if telemetry.is_file():
            for line in telemetry.read_text().splitlines():
                try:
                    events.append(json.loads(line))
                except ValueError:
                    pass  # A hard stop may interrupt the last telemetry write.
        generated_tokens = sum((event.get('usage') or {}).get('completion_tokens', 0) for event in events)
        report['stages']['qwen'].update(completed_calls=len(events),
            valid_grid_calls=sum(event.get('grid') is not None for event in events),
            generated_completion_tokens=generated_tokens,
            aggregate_end_to_end_tokens_per_second=generated_tokens/max(.001, time.time()-qwen_started),
            finish_reasons=dict(Counter(event.get('finish_reason') or event.get('error', 'unknown') for event in events)))
        report['accuracy_evaluated'] = False
        if qwen_output.is_file():
            predicted = read_json(qwen_output)
            validate_submission(selected, predicted)
            current.update(predicted)
            validate_submission(challenges, current)
            write_json(output, current)
        if qwen_rc not in (0, None):
            raise RuntimeError(f'Qwen client failed with code {qwen_rc}')
        if not report['stages']['nvarc']['outputs_with_candidates']:
            raise RuntimeError('NVARC generated no candidate grids; Qwen results retained, but the hybrid is not verified')
        report['status'] = 'completed'
    except (Exception, SystemExit) as error:
        report['status'] = 'degraded'
        report['error'] = f'{type(error).__name__}: {error}'
        traceback.print_exc()
    finally:
        report['phase'] = 'cleanup'
        for process in reversed(processes):
            try:
                process.stop()
            except Exception as error:
                report.setdefault('cleanup_errors', []).append(str(error))
        if qwen_output is not None and qwen_output.is_file():
            try:
                partial = read_json(qwen_output)
                validate_submission(selected, partial)
                retained = read_json(output)
                retained.update(partial)
                validate_submission(challenges, retained)
                write_json(output, retained)
                report['qwen_checkpoint_recovered'] = True
            except Exception as error:
                report['qwen_checkpoint_recovery_error'] = str(error)
        validate_submission(challenges, read_json(output))
        report['valid_submission'] = True
        report['elapsed_seconds'] = time.time()-started
        report['finished_at'] = time.time()
        write_json(report_path, report)
        # Retain small logs/metrics; do not copy multi-GB runtime or caches to
        # /kaggle/working and accidentally include them in notebook outputs.
        logs = output.parent/'hybrid_logs';logs.mkdir(exist_ok=True)
        for path in work.iterdir():
            if path.suffix in {'.log', '.jsonl'}:
                shutil.copy2(path, logs/path.name)
        print(json.dumps(report), flush=True)
        ManagedProcess.registry_path = None
        signal.signal(signal.SIGTERM, old_signal)
    return 0 if report['status'] == 'completed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
