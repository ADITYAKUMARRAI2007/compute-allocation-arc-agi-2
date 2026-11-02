"""Child process for the python tool: stdin JSON in, stdout JSON {stdout, error} out."""
import io
import json
import signal
import sys
import traceback

HELPERS = r'''
import numpy as np
from collections import Counter, defaultdict, deque
import itertools, math, functools, copy, re

def show(g):
    return "\n".join("".join(str(int(v)) for v in row) for row in np.asarray(g))

def diff(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return f"shape mismatch {a.shape} vs {b.shape}"
    return [(int(r), int(c), int(a[r, c]), int(b[r, c])) for r, c in zip(*np.nonzero(a != b))]

def objects(g, bg=None, diagonal=False, multicolor=False):
    g = np.asarray(g)
    if bg is None:
        vals, counts = np.unique(g, return_counts=True)
        bg = int(vals[np.argmax(counts)])
    seen = np.zeros(g.shape, bool)
    steps = [(1, 0), (-1, 0), (0, 1), (0, -1)]
    if diagonal:
        steps += [(1, 1), (1, -1), (-1, 1), (-1, -1)]
    out = []
    for r in range(g.shape[0]):
        for c in range(g.shape[1]):
            if seen[r, c] or g[r, c] == bg:
                continue
            color = int(g[r, c]); cells = []; queue = deque([(r, c)]); seen[r, c] = True
            while queue:
                y, x = queue.popleft(); cells.append((y, x))
                for dy, dx in steps:
                    ny, nx = y+dy, x+dx
                    if 0 <= ny < g.shape[0] and 0 <= nx < g.shape[1] and not seen[ny, nx] \
                            and g[ny, nx] != bg and (multicolor or g[ny, nx] == color):
                        seen[ny, nx] = True; queue.append((ny, nx))
            ys = [p[0] for p in cells]; xs = [p[1] for p in cells]
            out.append({"color": color, "colors": sorted({int(g[p]) for p in cells}), "cells": cells,
                        "bbox": (min(ys), min(xs), max(ys), max(xs)), "size": len(cells)})
    return out
'''


def main():
    job = json.loads(sys.stdin.read())
    try:
        import resource
        limit = int(job['memory_mb'])*1024*1024
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    except (ImportError, ValueError, OSError):
        pass

    def timeout(signum, frame):
        raise TimeoutError('snippet exceeded its time limit')

    signal.signal(signal.SIGALRM, timeout)
    real_stdout, buffer = sys.stdout, io.StringIO()
    namespace = {'__name__': '__main__'}
    error = None
    try:
        exec(HELPERS, namespace)
        np = namespace['np']
        namespace['train_inputs'] = [np.array(g) for g in job['train_inputs']]
        namespace['train_outputs'] = [np.array(g) for g in job['train_outputs']]
        namespace['test_inputs'] = [np.array(g) for g in job['test_inputs']]
        namespace['train'] = list(zip(namespace['train_inputs'], namespace['train_outputs']))
        sys.stdout = buffer
        signal.setitimer(signal.ITIMER_REAL, float(job['seconds']))
        exec(compile(job['code'], 'snippet.py', 'exec'), namespace)
    except BaseException as exc:
        lines = traceback.format_exception(type(exc), exc, exc.__traceback__)
        error = ''.join(line for line in lines if 'repl_runner.py' not in line)[-1500:]
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        sys.stdout = real_stdout
    print(json.dumps({'stdout': buffer.getvalue()[:20000], 'error': error}), flush=True)


if __name__ == '__main__':
    main()
