"""Four-GPU NVARC starter (replaces the public notebook's starter.py).

Same worker and per-task limits as upstream. Differences: the challenge file,
task list and output directory come from the command line, tasks are queued
largest first so the last GPU is not left with a long task, and the Unsloth
import flags live in a private directory instead of /kaggle.
"""
import argparse
import json
import os
import sys
import time

import torch.multiprocessing as mp


def local_worker(rank, queue, end_time, flag_dir):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(rank)
    import torch
    torch.set_default_device("cpu")
    # Upstream fix for Unsloth's patching race: import one rank at a time.
    if rank > 0:
        while not os.path.exists(os.path.join(flag_dir, f"worker{rank-1}")):
            time.sleep(5)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from arc_solver import worker
    with open(os.path.join(flag_dir, f"worker{rank}"), "w") as f:
        f.write("Ok")
    print(f"[Rank {rank}] start!", flush=True)
    worker(rank, queue, end_time)
    print(f"[Rank {rank}] done!", flush=True)


def task_cells(task):
    grids = [g for pair in task["train"] for g in pair.values()] + [p["input"] for p in task["test"]]
    return sum(len(g) * len(g[0]) for g in grids)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--end-time", type=float, required=True)
    parser.add_argument("--challenges", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--flag-dir", required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    with open(args.challenges) as f:
        data = json.load(f)
    os.environ["ARC_TEST_PATH"] = os.path.abspath(args.challenges)
    os.environ["ARC_NVARC_OUT"] = os.path.abspath(args.output)
    os.makedirs(args.output, exist_ok=True)
    os.makedirs(args.flag_dir, exist_ok=True)
    queue = mp.Manager().Queue()
    small_first = os.environ.get("ARC_NVARC_ORDER") == "small_first"
    for key in sorted(data, key=lambda k: ((1 if small_first else -1)*task_cells(data[k]), k)):
        queue.put(key)
    for _ in range(args.workers):
        queue.put(None)
    mp.spawn(local_worker, args=(queue, args.end_time, args.flag_dir), nprocs=args.workers)
