"""Run the NVARC stage on every GPU: one process per GPU pulling tasks cheapest-first.

Each finished task is written atomically to <output>/<task>.json, so a hard stop
at the stage deadline loses only the tasks in flight.
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time
import traceback
from pathlib import Path

DEFAULTS = {
    'rank': 256, 'alpha': 32, 'lr': 1e-4, 'train_steps': 96, 'warmup_steps': 8,
    'max_train_tokens': 8192, 'checkpoint_above_tokens': 768, 'max_prompt_tokens': 8192,
    'max_nll': 2.0, 'max_calls': 6000, 'max_candidates': 12, 'dfs_share': .85,
    'task_seconds': 1200, 'min_task_seconds': 150, 'train_share': .45,
}


def task_cost(task):
    grids = [g for pair in task['train'] for g in pair.values()] + [p['input'] for p in task['test']]
    return sum(len(g)*len(g[0]) for g in grids)


def task_budget(settings, now, end_time, remaining, workers):
    """Fair share of what is left, bounded by the per-task cap and the stage end."""
    share = (end_time-now)*workers/max(1, remaining)
    return max(0., min(settings['task_seconds'], max(settings['min_task_seconds'], share), end_time-now))


def gpu_worker(rank, workers, queue, remaining, settings, paths, end_time):
    os.environ['CUDA_VISIBLE_DEVICES'] = str(rank)
    sys.path.insert(0, paths['src'])
    log_path = Path(paths['output'])/f'worker{rank}.log'

    def log(message):
        line = f'[gpu{rank} {time.strftime("%H:%M:%S")}] {message}'
        print(line, flush=True)
        with log_path.open('a') as f:
            f.write(line + '\n')

    try:
        import torch
        from arc.nvarc import engine
        challenges = json.loads(Path(paths['challenges']).read_text())
        started = time.time()
        model, tokens, lora = engine.load(paths['model'], settings['rank'], settings['alpha'])
        log(f'model loaded in {time.time()-started:.1f}s, {torch.cuda.memory_allocated()/2**30:.1f} GiB')
        while time.time() < end_time:
            key = queue.get()
            if key is None:
                break
            with remaining.get_lock():
                left = remaining.value
                remaining.value -= 1
            task = challenges[key]
            t0 = time.time()
            budget = task_budget(settings, t0, end_time, left, workers)
            deadline = t0 + budget
            record = {'task': key, 'outputs': [[] for _ in task['test']], 'budget_seconds': budget}
            try:
                record['train_steps'] = engine.train(model, lora, tokens, task, key, settings,
                                                     t0 + settings['train_share']*budget, log)
                for index in range(len(task['test'])):
                    share = (deadline-time.time())/(len(task['test'])-index)
                    record['outputs'][index] = engine.solve_output(model, tokens, task, key, index, settings,
                                                                   time.time()+share, log)
            except torch.cuda.OutOfMemoryError:
                record['error'] = 'cuda_oom'
                log(f'{key}: CUDA OOM; keeping completed outputs')
                torch.cuda.empty_cache()
            except Exception as error:
                record['error'] = f'{type(error).__name__}: {error}'
                log(traceback.format_exc())
            record['seconds'] = time.time()-t0
            destination = Path(paths['output'])/f'{key}.json'
            temporary = destination.with_suffix('.partial')
            temporary.write_text(json.dumps(record))
            temporary.replace(destination)
            log(f'{key}: done in {record["seconds"]:.0f}s of {budget:.0f}s')
    except BaseException:
        log(traceback.format_exc())
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--challenges', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--end-time', type=float, required=True)
    parser.add_argument('--gpus', type=int, default=4)
    parser.add_argument('--settings', help='JSON object overriding DEFAULTS')
    args = parser.parse_args()
    settings = dict(DEFAULTS)
    if args.settings:
        extra = json.loads(Path(args.settings).read_text()) if Path(args.settings).is_file() else json.loads(args.settings)
        unknown = set(extra) - set(DEFAULTS)
        if unknown:
            raise ValueError(f'Unknown NVARC settings: {sorted(unknown)}')
        settings.update(extra)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    challenges = json.loads(Path(args.challenges).read_text())
    order = sorted(challenges, key=lambda k: (task_cost(challenges[k]), k))
    context = mp.get_context('spawn')
    queue = context.Queue()
    for key in order:
        queue.put(key)
    for _ in range(args.gpus):
        queue.put(None)
    remaining = context.Value('i', len(order))
    paths = {'src': str(Path(__file__).resolve().parents[2]), 'challenges': args.challenges,
             'model': args.model, 'output': str(output)}
    (output/'settings.cfg').write_text(json.dumps(settings))
    processes = [context.Process(target=gpu_worker, args=(rank, args.gpus, queue, remaining, settings, paths, args.end_time))
                 for rank in range(args.gpus)]
    for process in processes:
        process.start()
    for process in processes:
        process.join()
    finished = len(list(output.glob('*.json')))
    print(json.dumps({'tasks': len(order), 'finished': finished,
                      'exit_codes': [p.exitcode for p in processes]}), flush=True)
    return 0 if all(p.exitcode == 0 for p in processes) else 1


if __name__ == '__main__':
    raise SystemExit(main())
