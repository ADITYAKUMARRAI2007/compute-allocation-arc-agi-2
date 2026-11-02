"""Program synthesis with verification: Qwen writes transform(grid), we run it.

A program is *verified* when it reproduces every demonstration output exactly.
Verified programs supply attempt 1; NVARC's best answer always stays in the pair.
Generated code runs in a separate, resource-limited Python process.
"""
import hashlib
import json
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

from .data import validate_grid

RUNNER = Path(__file__).with_name('sandbox_runner.py')

INSTRUCTIONS = (
    "Solve this ARC-AGI puzzle by writing a Python program.\n\n"
    "Each example maps an input grid to an output grid with the same hidden rule. A grid is written "
    "one row per line; each digit 0-9 is a colour (0 is usually the background).\n\n"
    "Work out the rule and check it against every example. Then write a function "
    "`transform(grid)` that implements it. `grid` is a list of lists of ints; return a list of lists "
    "of ints. You may use numpy (as `np`) and the Python standard library. The function must "
    "reproduce every example output exactly. It must also work on the test input(s), which can "
    "differ in size or detail from the examples, so implement the general rule, not a lookup.\n\n"
    "End your answer with one ```python code block that contains the complete program."
)


def format_grid(grid):
    validate_grid(grid)
    return "\n".join("".join(map(str, row)) for row in grid)


def shape(grid):
    return f"{len(grid)}x{len(grid[0])}"


def build_prompt(task):
    parts = [INSTRUCTIONS]
    for i, pair in enumerate(task['train'], 1):
        parts.append(f"Example {i} input ({shape(pair['input'])}):\n{format_grid(pair['input'])}\n\n"
                     f"Example {i} output ({shape(pair['output'])}):\n{format_grid(pair['output'])}")
    for i, pair in enumerate(task['test'], 1):
        parts.append(f"Test input {i} ({shape(pair['input'])}):\n{format_grid(pair['input'])}")
    return "\n\n".join(parts)


def prompt_token_bound(messages):
    # Qwen tokenises each digit and newline separately; English text is denser.
    # Characters are therefore a safe upper bound on prompt tokens (+ template).
    return sum(len(m['content']) for m in messages) + 64*len(messages) + 256


def extract_code(content):
    if not isinstance(content, str):
        return None
    if "</think>" in content:
        content = content.rsplit("</think>", 1)[1]
    elif "<think>" in content:
        return None
    blocks = re.findall(r"```(?:python|py)?[ \t]*\r?\n(.*?)```", content, flags=re.DOTALL | re.IGNORECASE)
    blocks = [b for b in blocks if re.search(r"^\s*def transform\s*\(", b, flags=re.MULTILINE)]
    return blocks[-1].strip() + "\n" if blocks else None


def code_hash(code):
    return hashlib.sha256(code.encode()).hexdigest()[:16]


def run_program(code, grids, per_call_seconds=2.0, memory_mb=3072, python=None):
    """Run transform on each grid in a fresh, limited interpreter.

    Returns one entry per grid: {"grid": [[...]]} or {"error": "..."}.
    """
    payload = json.dumps({'code': code, 'inputs': grids, 'seconds': per_call_seconds,
                          'memory_mb': memory_mb})
    budget = 3 + per_call_seconds*len(grids)
    env = {'PATH': os.environ.get('PATH', '/usr/bin:/bin'), 'OMP_NUM_THREADS': '1',
           'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'PYTHONHASHSEED': '0'}
    try:
        result = subprocess.run([python or sys.executable, '-I', str(RUNNER)], input=payload,
                                capture_output=True, text=True, timeout=budget, env=env)
    except subprocess.TimeoutExpired:
        return [{'error': 'timeout'} for _ in grids]
    try:
        outputs = json.loads(result.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return [{'error': f'runner failed: {result.stderr[-300:]}'} for _ in grids]
    if not isinstance(outputs, list) or len(outputs) != len(grids):
        return [{'error': 'runner returned the wrong number of outputs'} for _ in grids]
    for row in outputs:
        if 'grid' in row:
            try:
                validate_grid(row['grid'])
            except ValueError as error:
                row.pop('grid')
                row['error'] = f'invalid output grid: {error}'
    return outputs


def evaluate_program(code, task, **kwargs):
    """Execute on demos + test inputs; never sees test outputs."""
    grids = [p['input'] for p in task['train']] + [p['input'] for p in task['test']]
    outputs = run_program(code, grids, **kwargs)
    train = outputs[:len(task['train'])]
    passed = [r.get('grid') == p['output'] for r, p in zip(train, task['train'])]
    tests = [r.get('grid') for r in outputs[len(task['train']):]]
    return {'passed': passed, 'verified': all(passed) and all(t is not None for t in tests),
            'train_outputs': train, 'test_outputs': tests}


def describe_difference(expected, result):
    if 'error' in result:
        return f"Your program raised an error: {result['error'][:600]}"
    got = result['grid']
    lines = []
    if shape(got) != shape(expected):
        lines.append(f"Wrong size: expected {shape(expected)}, got {shape(got)}.")
    else:
        wrong = sum(a != b for ra, rb in zip(expected, got) for a, b in zip(ra, rb))
        lines.append(f"{wrong} of {len(expected)*len(expected[0])} cells differ.")
    lines.append(f"Expected output:\n{format_grid(expected)}\n\nYour output:\n{format_grid(got)}")
    return "\n".join(lines)


def feedback_message(task, evaluation, max_examples=2):
    failing = [i for i, ok in enumerate(evaluation['passed']) if not ok]
    parts = [f"Your program is correct on {sum(evaluation['passed'])} of {len(evaluation['passed'])} "
             f"examples. It fails on example(s) {', '.join(str(i+1) for i in failing)}."]
    for i in failing[:max_examples]:
        parts.append(f"Example {i+1}: " + describe_difference(task['train'][i]['output'],
                                                              evaluation['train_outputs'][i]))
    bad_tests = [i for i, g in enumerate(evaluation['test_outputs']) if g is None]
    if bad_tests and not failing:
        parts.append(f"It also fails to produce a valid grid for test input(s) "
                     f"{', '.join(str(i+1) for i in bad_tests)}.")
    parts.append("Re-examine the rule, fix the program and return the complete corrected program "
                 "in one ```python code block.")
    return "\n\n".join(parts)


def vote(verified_runs, test_index):
    """Most common test output among verified programs, first-seen order on ties."""
    grids = [run['test_outputs'][test_index] for run in verified_runs
             if run['test_outputs'][test_index] is not None]
    if not grids:
        return []
    counts = Counter(json.dumps(g) for g in grids)
    order = list(dict.fromkeys(json.dumps(g) for g in grids))
    order.sort(key=lambda key: -counts[key])
    return [json.loads(key) for key in order]


def merge_attempts(nvarc_grids, verified_grids, partial_grids, test_input, direct_grids=()):
    """Two distinct attempts. NVARC's best answer is never dropped.

    A verified program answer goes first when it differs from NVARC's top two (then NVARC #1);
    otherwise NVARC #1 is paired with the direct-answer model's top grid, then NVARC #2,
    further verified/direct answers, partial programs, and finally the test input.
    """
    nvarc = [g for g in nvarc_grids if g is not None]
    direct = [g for g in direct_grids if g is not None]
    lead = []
    if verified_grids:
        top = verified_grids[0]
        if not nvarc or top not in nvarc[:2]:
            lead = [top, *nvarc[:1]]
        elif top == nvarc[0]:
            lead = [top]
        else:
            lead = nvarc[:2]
    lead += nvarc[:1] + direct[:1]
    order = lead + nvarc[:2] + list(verified_grids) + direct + list(partial_grids) + [test_input]
    chosen = []
    for grid in order:
        validate_grid(grid)
        if grid not in chosen:
            chosen.append(grid)
        if len(chosen) == 2:
            break
    if len(chosen) == 1:
        chosen.append(chosen[0])
    return {'attempt_1': chosen[0], 'attempt_2': chosen[1]}
