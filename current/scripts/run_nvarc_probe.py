"""GPU validation of our own NVARC stage on a stratified public-evaluation subset.

Installs the offline runtime, runs arc.nvarc.worker with the production per-task
fair share, then scores pass@2 and confidence calibration. Solutions are read
only after inference has finished. Refuses competition reruns.
"""
import argparse
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
sys.path.insert(0, str(ROOT/'scripts'))
from arc.data import read_json, write_json
from arc.hybrid import HybridConfig
from arc.processes import ManagedProcess, gpu_inventory
from arc.runtime import clean_environment, make_clean_venv, verify_manifest
from arc.nvarc.views import collect
from arc.nvarc.worker import task_cost
from run_hybrid import model_paths, resolve_input


def stratified(challenges, count):
    order = sorted(challenges, key=lambda k: (task_cost(challenges[k]), k))
    if count >= len(order):
        return order
    step = len(order)/count
    return [order[int(i*step + step/2)] for i in range(count)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--tasks', type=int, default=32)
    parser.add_argument('--seconds-per-task', type=float, default=660, help='GPU-seconds per task (production: 4×5.5 h/120)')
    parser.add_argument('--settings', help='JSON overrides for the worker')
    parser.add_argument('--output', default='/kaggle/working/nvarc_probe')
    args = parser.parse_args()
    if os.getenv('KAGGLE_IS_COMPETITION_RERUN'):
        raise ValueError('Diagnostic probe must not run as a competition submission')
    started = time.time()
    out = Path(args.output);out.mkdir(parents=True, exist_ok=True)
    report = {'started_at': started, 'gpu_inventory': gpu_inventory()}
    challenge_path = resolve_input(None, 'full_validation')
    challenges = read_json(challenge_path)
    selected = {k: challenges[k] for k in stratified(challenges, args.tasks)}
    Path('/kaggle/tmp').mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix='arc-nvarc-probe-', dir='/kaggle/tmp'))
    run_input = work/'challenges.json'
    write_json(run_input, selected)
    nvarc_model, _, wheels = model_paths(None, None, None)
    manifest = read_json(wheels/'manifest.json')
    verify_manifest(wheels, manifest, check_hashes=False)
    installer = ManagedProcess([sys.executable, ROOT/'scripts/install_qwen_runtime.py', '--wheel-dir', wheels,
                                '--target', work/'runtime'], work/'install.log', env=clean_environment())
    if installer.wait_until(time.time()+1200) != 0:
        raise RuntimeError('Runtime install failed: ' + (work/'install.log').read_text()[-3000:])
    python, versions = make_clean_venv(work/'runtime', work/'venv', manifest, deadline=time.time()+180)
    report['install_seconds'] = time.time()-started
    report['versions'] = versions
    gpus = len(report['gpu_inventory']) or 1
    nvarc_seconds = args.seconds_per_task*len(selected)/gpus
    results = work/'results'
    env = clean_environment()
    env.update(OMP_NUM_THREADS='12', PYTHONHASHSEED='0', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
               HF_HOME=str(work/'hf_cache'), TOKENIZERS_PARALLELISM='false')
    command = [python, ROOT/'src/arc/nvarc/worker.py', '--challenges', run_input, '--model', nvarc_model,
               '--output', results, '--end-time', time.time()+nvarc_seconds, '--gpus', gpus]
    if args.settings:
        command += ['--settings', args.settings]
    t0 = time.time()
    worker = ManagedProcess(command, out/'nvarc.log', env=env, cwd=work)
    rc = worker.wait_until(t0+nvarc_seconds+300)
    worker.stop()
    report['nvarc'] = {'return_code': rc, 'elapsed_seconds': time.time()-t0, 'budget_seconds': nvarc_seconds,
                       'tasks': len(selected), 'outputs': sum(len(t['test']) for t in selected.values())}
    candidates, errors = collect(selected, results)
    report['nvarc']['result_errors'] = errors
    write_json(out/'nvarc_candidates.json', candidates)
    for path in results.glob('*'):
        if path.suffix in {'.log', '.cfg'}:
            shutil.copy2(path, out/path.name)
    records = {p.stem: read_json(p) for p in results.glob('*.json')}
    report['per_task'] = {k: {x: v.get(x) for x in ['seconds', 'budget_seconds', 'train_steps', 'error']}
                          for k, v in records.items()}
    # Labels are read only now, after inference has finished.
    solutions = read_json(challenge_path.parent/'arc-agi_evaluation_solutions.json')
    from evaluate_hybrid import evaluate
    from arc.hybrid import merge_answers
    merged = {k: [merge_answers([c['grid'] for c in candidates[k][i][:2]] or [t['test'][i]['input']], [])
                  for i in range(len(t['test']))] for k, t in selected.items()}
    report['evaluation'] = evaluate(selected, {k: solutions[k] for k in selected}, candidates, merged,
                                    HybridConfig(), bootstrap_samples=200)
    found = in_top2 = 0
    for k, t in selected.items():
        for i, answer in enumerate(solutions[k]):
            grids = [c['grid'] for c in candidates[k][i]]
            found += answer in grids
            in_top2 += answer in grids[:2]
    report['candidate_recall'] = {'any_candidate': found, 'top2': in_top2,
                                  'outputs': sum(len(solutions[k]) for k in selected)}
    report['elapsed_seconds'] = time.time()-started
    write_json(out/'report.json', report)
    print(json.dumps({k: report[k] for k in ['nvarc', 'candidate_recall', 'elapsed_seconds']}, indent=1), flush=True)


if __name__ == '__main__':
    main()
