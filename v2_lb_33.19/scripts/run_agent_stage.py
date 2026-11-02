"""Tool-using agent stage (Duck-style): the model inspects the task with a `python` tool and
submits transform(grid) with a `submit` tool that reports exactly which demo cells are wrong.

Why: one-shot prompting made Flash-Next count grid cells in its reasoning until it hit
60k tokens with no code (Colab test, 2026-10-28). Here code does the looking, each turn's
thinking is capped (server --reasoning-config + thinking_token_budget), and the model is
nudged to submit early. Each task gets up to --attempts independent attempts; verified
programs are voted by test output. Results are saved after every finished attempt.
"""
import argparse
import json
import queue
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from arc.codegen import evaluate_program, format_grid, shape
from arc.data import read_json, write_json
from arc.repl_tools import PREAMBLE_DOC, kept_source, new_store, run_snippet

SYSTEM = ("You are an expert at ARC-AGI puzzles. Each puzzle has input->output example pairs that share "
          "one hidden transformation rule. Grids are 2D arrays of integers 0-9 (colours).")

TOOLS = [
    {'type': 'function', 'function': {
        'name': 'python', 'description': 'Run Python to inspect the task. ' + PREAMBLE_DOC,
        'parameters': {'type': 'object', 'properties': {
            'code': {'type': 'string', 'description': 'Python code; print() what you need.'}}, 'required': ['code']}}},
    {'type': 'function', 'function': {
        'name': 'submit', 'description': (
            'Submit a complete program defining transform(grid) -> grid (it may call functions you kept). It is '
            'run on every example input and you are told which examples it reproduces and which cells are wrong. '
            'When it reproduces all examples it is accepted and you are done.'),
        'parameters': {'type': 'object', 'properties': {
            'code': {'type': 'string', 'description': 'Python source defining transform(grid).'}}, 'required': ['code']}}},
]

INSTRUCTIONS = """Solve this ARC puzzle. The examples share one hidden transformation rule.

Work like a scientist: use the `python` tool to measure the examples (objects, colours, sizes, positions, what changes between input and output), form a hypothesis, and test it in code. Then call `submit` with a program defining `transform(grid)`. Use only the standard library and numpy.

Never read, count, index or transcribe grid cells in your head; do all of that with the `python` tool, where the grids are already loaded as numpy arrays. Keep your own reasoning to hypotheses and plans.

First find the OUTPUT SIZE rule: write and check output_shape(input) against every example before working on the cell contents.

Submit EARLY and often: submitting is free and returns a cell-level diff against every example. If a submission fails, study the diff and fix the rule; do not special-case examples. The program must also work on the test input(s)."""

NUDGE = ("\n\n[harness] You have made {n} python calls without submitting. Submitting is free and returns a "
         "cell-level diff against every example. Submit your current best transform now, then refine it.")
THINKCAP = ("[harness] You hit the thinking limit for this turn. Stop analysing. Call `python` to test your current "
            "best hypothesis in code, or `submit` a transform implementing it.")
NO_TOOL = "[harness] Please call `python` to investigate or `submit` your program."
TOOL_BLOCK = re.compile(r"<tool_call>\s*<function=([\w\-]+)>(.*?)</function>\s*</tool_call>", re.S)
PARAM = re.compile(r"<parameter=([\w\-]+)>\n?(.*?)\n?</parameter>", re.S)
CODE_BLOCK = re.compile(r"```(?:python|py)?[ \t]*\r?\n(.*?)```", re.S | re.I)


def background(grid):
    counts = {}
    for row in grid:
        for v in row:
            counts[v] = counts.get(v, 0)+1
    return max(counts, key=counts.get)


def find_subgrid(big, small):
    H, W, h, w = len(big), len(big[0]), len(small), len(small[0])
    for r in range(H-h+1):
        for c in range(W-w+1):
            if all(big[r+i][c:c+w] == small[i] for i in range(h)):
                return r, c
    return None


def perception_summary(task):
    """Facts computed exactly in Python, so the model need not derive them from digit strings."""
    lines = ['## Measured facts (computed exactly; verify anything you rely on with the python tool)']
    for i, p in enumerate(task['train'], 1):
        a, b = p['input'], p['output']
        fact = f"Example {i}: input {shape(a)} -> output {shape(b)}, background {background(a)}"
        if shape(a) == shape(b):
            diff = [(r, c) for r in range(len(a)) for c in range(len(a[0])) if a[r][c] != b[r][c]]
            if diff:
                rs, cs = [d[0] for d in diff], [d[1] for d in diff]
                fact += (f"; {len(diff)} cells change ({100*len(diff)/(len(a)*len(a[0])):.0f}%), within rows "
                         f"{min(rs)}-{max(rs)}, cols {min(cs)}-{max(cs)}")
            else:
                fact += "; no cells change"
        elif len(b) <= len(a) and len(b[0]) <= len(a[0]):
            at = find_subgrid(a, b)
            fact += f"; the output appears verbatim in the input at row {at[0]}, col {at[1]}" if at else \
                    "; the output does not appear verbatim in the input"
        elif len(b) % len(a) == 0 and len(b[0]) % len(a[0]) == 0:
            fact += f"; output is {len(b)//len(a)}x{len(b[0])//len(a[0])} times the input size"
        lines.append(fact)
    outs = {shape(p['output']) for p in task['train']}
    if len(outs) == 1 and len({shape(p['input']) for p in task['train']}) > 1:
        lines.append(f"Every example output has the same size {outs.pop()} although input sizes differ.")
    return '\n'.join(lines)


def task_prompt(task):
    parts = [INSTRUCTIONS, '']
    for i, p in enumerate(task['train'], 1):
        parts += [f"## Example {i}", f"Input ({shape(p['input'])}):\n{format_grid(p['input'])}",
                  f"Output ({shape(p['output'])}):\n{format_grid(p['output'])}", '']
    for j, t in enumerate(task['test'], 1):
        parts += [f"## Test input {j}", f"Input ({shape(t['input'])}):\n{format_grid(t['input'])}", '']
    parts.append(perception_summary(task))
    return '\n'.join(parts).rstrip()


def demo_progress(pair, grid):
    """Progress on one demo in [0, 1]. Same-size demos are scored on the cells that SHOULD change
    (minus cells changed by mistake), because copying the input already gets ~95% of cells on
    sparse-edit puzzles. Size-change demos use plain cell accuracy; wrong size or error scores 0."""
    want, inp = pair['output'], pair['input']
    if grid is None or shape(grid) != shape(want):
        return 0., None
    if shape(inp) == shape(want):
        should = [(r, c) for r in range(len(want)) for c in range(len(want[0])) if want[r][c] != inp[r][c]]
        if should:
            right = sum(grid[r][c] == want[r][c] for r, c in should)
            broken = sum(1 for r in range(len(want)) for c in range(len(want[0]))
                         if want[r][c] == inp[r][c] and grid[r][c] != want[r][c])
            return max(0., (right - broken)/len(should)), (right, len(should), broken)
    total = len(want)*len(want[0])
    return sum(a == b for ra, rb in zip(want, grid) for a, b in zip(ra, rb))/total, None


def cell_fraction(task, evaluation):
    """Mean honest progress over demos (see demo_progress)."""
    return sum(demo_progress(pair, got.get('grid'))[0]
               for got, pair in zip(evaluation['train_outputs'], task['train']))/len(task['train'])


def submit_feedback(task, evaluation, limit=40):
    passed = evaluation['passed']
    if evaluation['verified']:
        return f"Accepted: reproduces all {len(passed)} examples."
    sizes = sum(1 for got, pair in zip(evaluation['train_outputs'], task['train'])
                if got.get('grid') is not None and shape(got['grid']) == shape(pair['output']))
    lines = [f"Reproduced {sum(passed)} of {len(passed)} examples. Output size correct on {sizes} of {len(passed)}; "
             f"progress score {100*cell_fraction(task, evaluation):.0f}% (on same-size examples this counts only the "
             f"cells that should change)."]
    for i, (got, pair) in enumerate(zip(evaluation['train_outputs'], task['train']), 1):
        detail = demo_progress(pair, got.get('grid'))[1]
        if detail and not passed[i-1]:
            right, need, broken = detail
            lines.append(f"Example {i}: of the {need} cells that should change you got {right} right"
                         + (f", and you wrongly changed {broken} cells that should stay the same." if broken else "."))
    shown = 0
    for i, ok in enumerate(passed):
        if ok or shown == 2:
            continue
        shown += 1
        got, want = evaluation['train_outputs'][i], task['train'][i]['output']
        if 'error' in got:
            lines.append(f"## Example {i+1}: error: {got['error'][:600]}")
            continue
        grid = got['grid']
        if shape(grid) != shape(want):
            lines.append(f"## Example {i+1}: wrong size: expected {shape(want)}, got {shape(grid)}")
            continue
        cells = [(r, c, want[r][c], grid[r][c]) for r in range(len(want)) for c in range(len(want[0]))
                 if want[r][c] != grid[r][c]]
        listed = ', '.join(f'({r},{c}) expected {a} got {b}' for r, c, a, b in cells[:limit])
        lines.append(f"## Example {i+1}: {len(cells)} cells wrong: {listed}" + (' ...' if len(cells) > limit else ''))
    if all(passed):
        bad = [i+1 for i, g in enumerate(evaluation['test_outputs']) if g is None]
        lines.append(f"Reproduces all examples but fails on test input(s) {bad}; make it general and resubmit.")
    else:
        lines.append("Fix the rule and submit again.")
    return '\n'.join(lines)


def chat(base_url, payload, timeout):
    request = urllib.request.Request(base_url.rstrip('/')+'/chat/completions', data=json.dumps(payload).encode(),
                                     headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=max(1, timeout)) as response:
        return json.loads(response.read().decode())


def parse_calls(message):
    calls = []
    for call in message.get('tool_calls') or []:
        try:
            args = json.loads(call['function'].get('arguments') or '{}')
        except ValueError:
            args = {'code': call['function'].get('arguments') or ''}
        calls.append({'id': call.get('id') or f'call{len(calls)}', 'name': call['function']['name'], 'args': args})
    if not calls:  # parser missed it: recover Qwen XML tool markup from the content
        for name, body in TOOL_BLOCK.findall(message.get('content') or ''):
            calls.append({'id': f'markup{len(calls)}', 'name': name, 'args': dict(PARAM.findall(body))})
    return calls


def trim(messages, budget):
    """Drop the oldest assistant/tool groups after the task prompt until the estimate fits."""
    def size():
        return len(json.dumps(messages))//3
    dropped = False
    while size() > budget and len(messages) > 8:
        cut = 3  # keep system, task prompt; remove one assistant turn and its tool replies
        while cut < len(messages) and messages[cut]['role'] == 'tool':
            cut += 1
        del messages[2:cut]
        dropped = True
    if dropped and not (messages[2].get('content') or '').startswith('[harness] Earlier turns'):
        messages.insert(2, {'role': 'user', 'content': '[harness] Earlier turns were removed to save space.'})


def prior_note(prior):
    return ("\n\n## An earlier attempt on this puzzle did not succeed\nIts best program (score: "
            f"{prior['summary']}):\n```python\n{prior['code'][-3000:]}\n```\nLast feedback it received:\n"
            f"{prior['feedback'][-1200:]}\nDo not simply repeat it: question its assumptions, look for a different "
            "explanation of the examples, and reuse only what is clearly right.")


def attempt(task, args, deadline, seed, prior=None, server=None):
    """One agent attempt; `prior` (best program + feedback of an earlier failed attempt) seeds a refinement."""
    prompt = task_prompt(task) + (prior_note(prior) if prior else '')
    messages = [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': prompt}]
    store, record = new_store(), {'turns': 0, 'python_calls': 0, 'submits': 0, 'tokens': 0, 'verified': False,
                                  'test_outputs': None, 'code': None, 'best_passed': -1, 'best_partial': None,
                                  'finish': [], 'error': None, 'best_cells': 0., 'best_code': None,
                                  'best_feedback': '', 'stopped_early': False, 'server': server}
    since_submit = 0
    turn_limit = args.max_turns
    started = time.time()
    while record['turns'] < turn_limit and record['tokens'] < args.attempt_tokens:
        remaining = deadline-time.time()
        if remaining < 30:
            record['error'] = 'deadline'
            break
        # 22/24 failed Colab attempts never submitted: after nudge_every python calls, force a submit.
        force = since_submit >= args.nudge_every
        choice_arg = {'type': 'function', 'function': {'name': 'submit'}} if force else 'auto'
        payload = {'model': args.model, 'messages': messages, 'tools': TOOLS, 'tool_choice': choice_arg,
                   'max_tokens': args.turn_tokens, 'temperature': args.temperature, 'top_p': args.top_p,
                   'top_k': args.top_k, 'seed': seed+record['turns'],
                   'chat_template_kwargs': {'enable_thinking': True, 'reasoning_effort': args.effort}}
        if args.think_tokens:
            payload['thinking_token_budget'] = args.think_tokens
        try:
            body = chat(record.get('server') or args.base_url, payload, min(remaining, args.turn_timeout))
        except urllib.error.HTTPError as error:
            detail = error.read().decode(errors='replace')[:300]
            if error.code == 400 and 'thinking' in detail.lower() and args.think_tokens:
                args.think_tokens = 0  # server lacks --reasoning-config; fall back to the THINKCAP nudge only
                record['finish'].append('no_think_budget')
                continue
            if 'maximum context length' in detail and record['finish'].count('context_trim') < 3:
                trim(messages, args.context_tokens//2)
                record['finish'].append('context_trim')
                continue
            record['error'] = f'HTTP {error.code}: {detail}'
            break
        except Exception as error:
            record['error'] = f'{type(error).__name__}: {error}'
            break
        record['turns'] += 1
        record['tokens'] += (body.get('usage') or {}).get('completion_tokens', 0)
        choice = body['choices'][0]
        message, finish = choice['message'], choice.get('finish_reason')
        record['finish'].append(finish)
        record['forced'] = record.get('forced', 0) + int(force)
        calls = parse_calls(message)
        content = TOOL_BLOCK.sub('', message.get('content') or '').strip()
        if not calls:
            blocks = [b for b in CODE_BLOCK.findall(content) if 'def transform' in b]
            if blocks:  # a final answer written as a code block counts as a submit
                calls = [{'id': 'implicit', 'name': 'submit', 'args': {'code': blocks[-1]}, 'implicit': True}]
        assistant = {'role': 'assistant', 'content': content[-4000:]}
        real_calls = [c for c in calls if not c.get('implicit')]
        if real_calls:
            assistant['tool_calls'] = [{'id': c['id'], 'type': 'function', 'function': {
                'name': c['name'], 'arguments': json.dumps(c['args'])}} for c in real_calls]
        messages.append(assistant)
        if not calls:
            messages.append({'role': 'user', 'content': THINKCAP if finish == 'length' else NO_TOOL})
            continue
        done = False
        for call in calls:
            code = str(call['args'].get('code', ''))
            if call['name'] == 'python':
                record['python_calls'] += 1
                since_submit += 1
                output = run_snippet(code, task, store, timeout=args.snippet_seconds)
                if since_submit == args.nudge_every - 1:
                    output += NUDGE.format(n=since_submit)
            elif call['name'] == 'submit':
                record['submits'] += 1
                since_submit = 0
                full = kept_source(store) + '\n' + code
                evaluation = evaluate_program(full, task)
                output = submit_feedback(task, evaluation)
                passed = sum(evaluation['passed'])
                cells = cell_fraction(task, evaluation)
                if (passed, cells) > (max(record['best_passed'], 0), record['best_cells']) or record['best_code'] is None:
                    record.update(best_cells=max(cells, record['best_cells']), best_code=full, best_feedback=output)
                    turn_limit = max(turn_limit, min(args.max_turns_extended, record['turns'] + 20))  # progress: extend
                elif record['submits'] >= args.give_up_submits and record['best_cells'] < args.give_up_cells \
                        and max(record['best_passed'], passed) == 0:
                    record['stopped_early'] = True  # hopeless: hand the slot to another task
                if all(g is not None for g in evaluation['test_outputs']) and \
                        (passed, cells) > (record['best_passed'], (record['best_partial'] or {}).get('cells', -1.)):
                    record['best_passed'] = max(record['best_passed'], passed)
                    record['best_partial'] = {'fraction': passed/len(evaluation['passed']), 'cells': cells,
                                              'test_outputs': evaluation['test_outputs']}
                if evaluation['verified']:
                    record.update(verified=True, test_outputs=evaluation['test_outputs'], code=full)
                    done = True
            else:
                output = f"Unknown tool {call['name']}; use `python` or `submit`."
            if call.get('implicit'):
                messages.append({'role': 'user', 'content': '[submit result] ' + output})
            else:
                messages.append({'role': 'tool', 'tool_call_id': call['id'], 'content': output})
            if done:
                break
        if done or record['stopped_early']:
            break
        if finish == 'length':
            messages.append({'role': 'user', 'content': THINKCAP})
        trim(messages, args.context_tokens)
    record['elapsed'] = time.time()-started
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--challenges', required=True)
    parser.add_argument('--order', required=True)
    parser.add_argument('--deadline', required=True, type=float)
    parser.add_argument('--output', required=True)
    parser.add_argument('--telemetry', required=True)
    parser.add_argument('--base-url', default='http://127.0.0.1:8000/v1')
    parser.add_argument('--streams', type=int, default=16)
    parser.add_argument('--attempts', type=int, default=2)
    parser.add_argument('--max-turns', type=int, default=40)
    parser.add_argument('--max-turns-extended', type=int, default=80)
    parser.add_argument('--give-up-submits', type=int, default=6)
    parser.add_argument('--give-up-cells', type=float, default=0.3)
    parser.add_argument('--seed-prior', type=int, default=1)
    parser.add_argument('--only', default='', help='comma-separated task ids to run (testing)')
    parser.add_argument('--attempt-tokens', type=int, default=100000)
    parser.add_argument('--turn-tokens', type=int, default=16384)
    parser.add_argument('--think-tokens', type=int, default=12288)
    parser.add_argument('--context-tokens', type=int, default=48000)
    parser.add_argument('--turn-timeout', type=float, default=1200)
    parser.add_argument('--snippet-seconds', type=float, default=20)
    parser.add_argument('--nudge-every', type=int, default=6)
    parser.add_argument('--effort', default='medium', choices=['low', 'medium', 'xhigh'])
    parser.add_argument('--temperature', type=float, default=0.7)
    parser.add_argument('--top-p', type=float, default=.95)
    parser.add_argument('--top-k', type=int, default=20)
    parser.add_argument('--min-launch-seconds', type=float, default=300)
    parser.add_argument('--model', default='', help='served model name; default: first model the server lists')
    args = parser.parse_args()
    servers = [u.strip() for u in args.base_url.split(',') if u.strip()]
    args.base_url = servers[0]
    if not args.model:
        try:
            with urllib.request.urlopen(servers[0].rstrip('/')+'/models', timeout=30) as response:
                args.model = json.loads(response.read())['data'][0]['id']
        except Exception:
            args.model = 'arc-qwen'
    random.seed(1729)
    challenges = read_json(args.challenges)
    order = [t for t in read_json(args.order) if t in challenges]
    order += [t for t in challenges if t not in order]
    if args.only:
        order = [t for t in order if t in set(args.only.split(','))]
    rank = {t: i for i, t in enumerate(order)}
    state = {t: {'started': 0, 'finished': 0, 'tokens': 0, 'verified': [], 'best_partial': None, 'prior': None}
             for t in order}
    lock, done = threading.Lock(), queue.Queue()
    pool = ThreadPoolExecutor(max_workers=args.streams)
    inflight, started = 0, time.time()

    def finished(task_id):
        verified = state[task_id]['verified']
        outputs = [json.dumps(v['test_outputs']) for v in verified]
        return len(outputs) != len(set(outputs)) or state[task_id]['started'] >= args.attempts

    load = {url: 0 for url in servers}

    def run(task_id, seed, prior):
        with lock:
            url = min(servers, key=lambda u: load[u])
            load[url] += 1
        try:
            record = attempt(challenges[task_id], args, args.deadline, seed, prior if args.seed_prior else None, url)
        except Exception as error:
            record = {'verified': False, 'error': f'{type(error).__name__}: {error}', 'tokens': 0}
        with lock:
            load[url] -= 1
        done.put((task_id, record))

    def save():
        write_json(args.output, {t: {'requests': s['started'], 'completion_tokens': s['tokens'],
                                     'verified': s['verified'], 'best_partial': s['best_partial']}
                                 for t, s in state.items()})

    with open(args.telemetry, 'a') as log:
        while True:
            while inflight < args.streams and args.deadline-time.time() > args.min_launch_seconds:
                with lock:
                    open_tasks = [t for t in order if not finished(t)]
                    if not open_tasks:
                        break
                    task_id = min(open_tasks, key=lambda t: (state[t]['started'],
                                                             -(state[t]['prior'] or {}).get('score', (0, 0.))[1], rank[t]))
                    state[task_id]['started'] += 1
                pool.submit(run, task_id, random.randrange(2**30), state[task_id]['prior'])
                inflight += 1
            if not inflight:
                break
            try:
                task_id, record = done.get(timeout=min(5., max(.01, args.deadline+60-time.time())))
            except queue.Empty:
                if time.time() > args.deadline+60:
                    break
                continue
            inflight -= 1
            with lock:
                st = state[task_id]
                st['finished'] += 1
                st['tokens'] += record.get('tokens', 0)
                if record.get('verified'):
                    st['verified'].append({'test_outputs': record['test_outputs'], 'code': record['code']})
                if record.get('best_code') and not record.get('verified'):
                    score = (max(record.get('best_passed', 0), 0), record.get('best_cells', 0.))
                    old = st['prior']
                    if old is None or score > old['score']:
                        st['prior'] = {'score': score, 'code': record['best_code'], 'feedback': record['best_feedback'],
                                       'summary': f"{score[0]}/{len(challenges[task_id]['train'])} examples, "
                                                  f"{100*score[1]:.0f}% of cells"}
                partial = record.get('best_partial')
                if partial and (st['best_partial'] is None or (partial['fraction'], partial.get('cells', 0)) >
                                (st['best_partial']['fraction'], st['best_partial'].get('cells', 0))):
                    st['best_partial'] = partial
                save()
            log.write(json.dumps({'task_id': task_id, 'time': time.time(),
                                  **{k: v for k, v in record.items()
                                     if k not in ('code', 'test_outputs', 'best_partial', 'best_code', 'best_feedback')}})+'\n')
            log.flush()
            print(f"{time.time()-started:7.0f}s {task_id} verified={record.get('verified')} turns={record.get('turns')} "
                  f"py={record.get('python_calls')} sub={record.get('submits')} tok={record.get('tokens')} "
                  f"err={record.get('error')} | solved_tasks={sum(bool(s['verified']) for s in state.values())} "
                  f"inflight={inflight}", flush=True)
    with lock:
        save()
    summary = {'elapsed': time.time()-started, 'attempts': sum(s['started'] for s in state.values()),
               'verified_tasks': sum(bool(s['verified']) for s in state.values()),
               'completion_tokens': sum(s['tokens'] for s in state.values()), 'unfinished_at_deadline': inflight}
    summary['tokens_per_second'] = summary['completion_tokens']/max(1, summary['elapsed'])
    print(json.dumps(summary), flush=True)
    pool.shutdown(wait=False, cancel_futures=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
