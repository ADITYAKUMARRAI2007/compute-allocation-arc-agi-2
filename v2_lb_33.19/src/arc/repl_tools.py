"""Python tool for the agent: run a snippet against the task's grids in a limited child process.

Each snippet starts fresh, with numpy, the grids (train_inputs, train_outputs, test_inputs,
train) and helpers show/diff/objects preloaded. Top-level functions and imports from
snippets that ran without error are kept and replayed, so the model can build a solver
step by step and `submit` code that calls them.
"""
import ast
import json
import os
import subprocess
import sys
from pathlib import Path

RUNNER = Path(__file__).with_name('repl_runner.py')

PREAMBLE_DOC = (
    "Each call starts fresh with these preloaded: `np`, `train_inputs`, `train_outputs`, `test_inputs` "
    "(lists of numpy int arrays), `train` (list of (input, output) pairs), and helpers `show(g)` "
    "(digit rows), `diff(a, b)` (cells that differ, as (row, col, a, b)), `objects(g, bg=None, "
    "diagonal=False, multicolor=False)` (connected components: dicts with color, cells, bbox, size). "
    "Top-level functions you `def` and your imports are kept for later calls and for `submit`. "
    "print() what you need; print compact summaries, never whole large grids."
)


def new_store():
    return {'defs': {}, 'imports': []}


def kept_source(store):
    return '\n'.join(store['imports'] + list(store['defs'].values()))


def remember(code, store):
    """Record top-level defs/imports of a snippet that ran cleanly."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    added = []
    for node in tree.body:
        segment = ast.get_source_segment(code, node)
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            store['defs'][node.name] = segment
            added.append(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)) and segment not in store['imports']:
            store['imports'].append(segment)
    return added


def run_snippet(code, task, store=None, timeout=20.0, max_chars=4000, memory_mb=3072, python=None):
    store = store if store is not None else new_store()
    job = {'code': kept_source(store) + '\n' + code, 'seconds': timeout, 'memory_mb': memory_mb,
           'train_inputs': [p['input'] for p in task['train']],
           'train_outputs': [p['output'] for p in task['train']],
           'test_inputs': [p['input'] for p in task['test']]}
    env = {'PATH': os.environ.get('PATH', '/usr/bin:/bin'), 'OMP_NUM_THREADS': '1',
           'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'PYTHONHASHSEED': '0'}
    try:
        result = subprocess.run([python or sys.executable, '-I', str(RUNNER)], input=json.dumps(job),
                                capture_output=True, text=True, timeout=timeout+5, env=env)
        reply = json.loads(result.stdout.strip().splitlines()[-1])
    except subprocess.TimeoutExpired:
        reply = {'stdout': '', 'error': f'TimeoutError: snippet exceeded {timeout:.0f}s'}
    except (ValueError, IndexError):
        reply = {'stdout': '', 'error': f'runner failed: {result.stderr[-500:]}'}
    text = reply.get('stdout', '')
    if reply.get('error'):
        text += ('\n' if text else '') + reply['error']
    elif code.strip():
        added = remember(code, store)
        if added:
            text += f"\n[kept: {', '.join(added)}]"
    if len(text) > max_chars:
        text = text[:max_chars] + f'\n... [output truncated at {max_chars} chars; print less]'
    return text or '(no output)'
