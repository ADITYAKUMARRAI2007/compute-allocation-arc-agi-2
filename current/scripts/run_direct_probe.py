"""Diagnostic: why did xhigh direct answers fail? (validation 2026-10-29: every sample hit the 41k thinking cap.)

Same 12 public-eval tasks as the pipeline validation; no NVARC. Qwen3.8-27B on 4 Merlin servers with a 131k
context and a large thinking budget, one sample per task (or per arm), full reasoning traces saved. Reports,
per sample: tokens used, whether thinking finished on its own, the answer's correctness and cell accuracy.
"""
import argparse
import json
import os
import random
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
sys.path.insert(0, str(ROOT/'src'))
import run_pipeline as rp
from arc.data import read_json, write_json
from arc.processes import ManagedProcess


def cells(answer, expected):
    if not answer or len(answer) != len(expected) or len(answer[0]) != len(expected[0]):
        return 0.
    return sum(a == b for ra, rb in zip(answer, expected) for a, b in zip(ra, rb))/(len(expected)*len(expected[0]))


def pick_test(args, challenges, urls, deadline, out):
    """Each item: real wrong candidates (NVARC + Qwen) plus the true grid at a random position. Accuracy vs chance."""
    import types
    from concurrent.futures import ThreadPoolExecutor
    sys.path.insert(0, str(ROOT/'scripts'))
    import run_direct_stage as rds
    items = read_json(ROOT/args.pick_test)
    with urllib.request.urlopen(urls[0].rstrip('/')+'/models', timeout=30) as response:
        model = json.loads(response.read())['data'][0]['id']
    opts = types.SimpleNamespace(model=model, temperature=1.0, top_p=.95, top_k=20, effort='xhigh',
                                 pick_think_tokens=args.pick_think_tokens)
    jobs = [(item, r) for r in range(args.pick_repeats) for item in items]

    def one(job):
        item, r = job
        rec = rds.pick_sample(challenges[item['task_id']], item['test_index'], item['candidates'], opts, deadline,
                              1000*r+item['test_index']+hash(item['task_id']) % 997, urls[(len(item['task_id'])+r) % len(urls)])
        truth = item['candidates'][item['truth']]
        return {'task_id': item['task_id'], 'test_index': item['test_index'], 'repeat': r, 'n': len(item['candidates']),
                'picked': rec['pick'] is not None, 'correct': rec['pick'] == truth, 'tokens': rec['tokens'],
                'finish': rec['finish'], 'error': rec['error'], 'nvarc_rank': item['nvarc_rank']}
    with ThreadPoolExecutor(max_workers=4*len(urls)) as pool:
        rows = list(pool.map(one, jobs))
    done = [r for r in rows if not r['error']]
    summary = {'picks': len(rows), 'finished': len(done), 'correct': sum(r['correct'] for r in done),
               'accuracy': round(sum(r['correct'] for r in done)/max(1, len(done)), 3),
               'none_or_unparsed': sum(not r['picked'] for r in done),
               'chance': round(sum(1/r['n'] for r in done)/max(1, len(done)), 3),
               'mean_tokens': round(sum(r['tokens'] for r in done)/max(1, len(done))), 'rows': rows}
    write_json(out/'pick_test_report.json', summary)
    print(json.dumps({k: v for k, v in summary.items() if k != 'rows'}), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default=str(ROOT/'configs/pipeline.json'))
    parser.add_argument('--out', default='/kaggle/working')
    parser.add_argument('--minutes', type=float, default=95)
    parser.add_argument('--arms', default='xhigh:110000')
    parser.add_argument('--streams-per-gpu', type=int, default=3)
    parser.add_argument('--max-model-len', type=int, default=131072)
    parser.add_argument('--per-test', action='store_true')
    parser.add_argument('--answer', default='grid', choices=['grid', 'code'])
    parser.add_argument('--pick-test', default='', help='picker accuracy test: items with the true grid hidden among candidates')
    parser.add_argument('--pick-repeats', type=int, default=2)
    parser.add_argument('--pick-think-tokens', type=int, default=16384)
    args = parser.parse_args()
    started = time.time()
    config = read_json(args.config)
    config['max_model_len'] = args.max_model_len
    out = Path(args.out)
    work = Path('/kaggle/tmp/probe')
    work.mkdir(parents=True, exist_ok=True)
    data_dir = rp.competition_dir(None)
    challenges = read_json(data_dir/'arc-agi_evaluation_challenges.json')
    solutions = read_json(data_dir/'arc-agi_evaluation_solutions.json')
    ids = random.Random(config['validation_seed']).sample(sorted(challenges), config['validation_tasks'])
    selected = {k: challenges[k] for k in sorted(ids)}
    write_json(work/'challenges.json', selected)
    write_json(work/'order.json', sorted(selected))
    report = {'tasks': sorted(selected), 'arms': {}, 'servers': None}
    processes = []
    try:
        _, weights, env_tar = rp.find_inputs()
        isolated = {k: v for k, v in os.environ.items() if not k.startswith(('PYTHON', 'VIRTUAL_ENV', 'UNSLOTH'))}
        root = rp.MERLIN_ROOT
        subprocess.run(['bash', '-c', f'rm -rf {root} && mkdir -p {root.parent} && tar -xzf {env_tar} -C {root.parent} && '
                        f'{root}/venv/bin/python -I {ROOT}/src/arc/glibc_compat.py {root}'], check=True, env=isolated)
        link = rp.cuda_link_dir(work)
        servers = []
        # GPU 0 first: its load pulls the 16 GB checkpoint off Kaggle's network FS (GCSFUSE) into the page cache, so
        # the other three then load from memory. Four simultaneous cold loads stalled for 23 min (2026-10-29).
        first = rp.merlin_instance(0, weights, config, work, link)
        processes.append(first)
        if rp.wait_ready(first, 8100, time.time()+config['server_start_seconds']):
            servers.append(8100)
        others = [(gpu, rp.merlin_instance(gpu, weights, config, work, link)) for gpu in (1, 2, 3)]
        processes += [p for _, p in others]
        for gpu, proc in others:
            if rp.wait_ready(proc, 8100+gpu, time.time()+config['server_start_seconds']):
                servers.append(8100+gpu)
        if not servers:
            raise RuntimeError('no server started: ' + (work/'merlin0.log').read_text()[-1500:])
        report['servers'] = {'ready': servers, 'after_seconds': time.time()-started}
        urls = ','.join(f'http://127.0.0.1:{p}/v1' for p in servers)
        if args.pick_test:
            report['pick_test'] = pick_test(args, challenges, [f'http://127.0.0.1:{p}/v1' for p in servers],
                                            started+args.minutes*60, out)
            return 0
        deadline = started+args.minutes*60
        arms = [a.split(':') for a in args.arms.split(',')]
        procs = []
        for effort, budget in arms:  # arms run side by side on the same servers
            name = f'{effort}_{budget}'
            command = [sys.executable, ROOT/'scripts/run_direct_stage.py', '--challenges', work/'challenges.json',
                       '--order', work/'order.json', '--deadline', deadline, '--output', work/f'{name}.json',
                       '--telemetry', work/f'{name}.jsonl', '--base-url', urls,
                       '--streams', max(1, args.streams_per_gpu*len(servers)//len(arms)), '--samples', 1,
                       '--think-tokens', budget, '--answer-tokens', 8192, '--effort', effort, '--temperature', 1.0,
                       '--min-launch-seconds', 0, '--save-traces', out/'traces'/name, '--answer', args.answer]
            command += ['--per-test'] if args.per_test else []
            proc = ManagedProcess(command, work/f'{name}.log', cwd=work)
            processes.append(proc)
            procs.append((name, proc))
        for name, proc in procs:
            proc.wait_until(deadline+180)
            proc.stop()
        for name, _ in procs:
            rows = []
            for path in sorted((out/'traces'/name).glob('*.json')) if (out/'traces'/name).is_dir() else []:
                t = read_json(path)
                sol = solutions[t['task_id']]
                answer = t['answer'] or [None]*len(sol)
                index = t.get('test_index')
                pairs = [(answer[index] if index < len(answer) else None, sol[index])] if index is not None else list(zip(answer, sol))
                rows.append({'task_id': t['task_id'], 'test_index': index, 'tokens': t['tokens'], 'finish': t['finish'],
                             'rescued': t['rescued'], 'verified': t.get('verified'), 'repairs': t.get('repairs'),
                             'closeness': t.get('closeness'), 'correct': [a == e for a, e in pairs],
                             'cells': [round(cells(a, e), 3) for a, e in pairs],
                             'reasoning_chars': len(t.get('reasoning') or '')})
            done = {r['task_id'] for r in rows}
            report['arms'][name] = {
                'samples_finished': len(rows), 'unfinished_tasks': sorted(set(selected)-done),
                'samples_correct': sum(all(r['correct']) for r in rows),
                'samples_verified': sum(bool(r['verified']) for r in rows),
                'verified_and_correct': sum(bool(r['verified']) and all(r['correct']) for r in rows),
                'tokens_sorted': sorted(r['tokens'] for r in rows),
                'outputs_correct': sum(sum(r['correct']) for r in rows),
                'thinking_finished_naturally': sum(r['finish'] == 'stop' and not r['rescued'] for r in rows),
                'mean_tokens': sum(r['tokens'] for r in rows)/max(1, len(rows)), 'rows': rows}
            try:
                report['arms'][name]['stage'] = json.loads((work/f'{name}.log').read_text().strip().splitlines()[-1])
            except (ValueError, IndexError):
                pass
    finally:
        for proc in reversed(processes):
            try:
                proc.stop()
            except Exception:
                pass
        logs = out/'probe_logs'
        logs.mkdir(parents=True, exist_ok=True)
        for path in work.glob('*'):
            if path.suffix in {'.log', '.jsonl'}:
                (logs/path.name).write_bytes(path.read_bytes())
        report['elapsed_seconds'] = time.time()-started
        write_json(out/'probe_report.json', report)
        print(json.dumps({k: v for k, v in report.items() if k != 'arms'}), flush=True)
        for name, arm in report['arms'].items():
            print(name, json.dumps({k: v for k, v in arm.items() if k != 'rows'}), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
