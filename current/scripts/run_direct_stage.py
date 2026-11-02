"""Direct-answer stage: Qwen3.8 at reasoning_effort=xhigh reasons and writes the test output grid(s) itself.

Why: ARC Prize measured Qwen3.8-27B on the ARC-AGI-2 semi-private set at 42.4% with xhigh and 13.2% with
medium (arcprize.org/results/alibaba-qwen3-8-27b): the chat template adds a "think carefully, validate
assumptions" instruction only for xhigh/low. That number is direct answers, not tool calls. Each sample
is one long reasoning pass (thinking capped by thinking_token_budget) ending in a JSON answer.

Every task gets one sample before any task gets a second; the queue follows --order (tasks NVARC is
least sure about first). Results are saved after every finished sample.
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
from arc.codegen import evaluate_program, extract_code, feedback_message, format_grid, shape, validate_grid
from arc.data import read_json, write_json

SYSTEM = ("You are an expert at ARC-AGI puzzles. Each puzzle has input->output example pairs that share "
          "one hidden transformation rule. Grids are 2D arrays of integers 0-9 (colours); each grid row is "
          "written as one line of digits.")

INSTRUCTIONS = """Find the transformation rule shared by all examples, check that it explains every example exactly (including the output size), then apply it to the test input(s).

When you are done, end your reply with the final answer as JSON on its own, in this exact format (one grid per test input, in order; a grid is a list of rows, each row a list of integers):
{"test_outputs": [[[0, 1], [1, 0]]]}"""

RESCUE = ("Stop reasoning now. Based on your analysis so far, give your best final answer as JSON only, in the format "
          '{"test_outputs": [grid for each test input]}.')

JSON_BLOCK = re.compile(r'\{\s*"test_outputs"\s*:', re.S)


def task_prompt(task):
    parts = [INSTRUCTIONS, '']
    for i, p in enumerate(task['train'], 1):
        parts += [f"## Example {i}", f"Input ({shape(p['input'])}):\n{format_grid(p['input'])}",
                  f"Output ({shape(p['output'])}):\n{format_grid(p['output'])}", '']
    for j, t in enumerate(task['test'], 1):
        parts += [f"## Test input {j}", f"Input ({shape(t['input'])}):\n{format_grid(t['input'])}", '']
    return '\n'.join(parts).rstrip()


ARCPRIZE_TEMPLATE = (Path(__file__).resolve().parents[1]/'references/arcprize_system_prompt.txt')


def arcprize_prompt(task, test_index):
    """ARC Prize's benchmarking prompt (arcprize/arc-agi-benchmarking): one-line JSON grids, one test input."""
    examples = ''
    for i, pair in enumerate(task['train']):
        examples += f"--Example {i}-- \n\n INPUT: \n\n" + json.dumps(pair['input']) + "\n\n"
        examples += "OUTPUT: \n\n" + json.dumps(pair['output']) + "\n\n"
    return ARCPRIZE_TEMPLATE.read_text().format(training_examples=examples,
                                                test_input=json.dumps(task['test'][test_index]['input']))


PICK_PROMPT = """You are participating in a puzzle solving competition. You are an expert at solving puzzles.

Below is a list of input and output pairs with a pattern, then a test input and several candidate outputs for it. Exactly one candidate (or none) correctly applies the pattern to the test input. Identify the transformation from the training examples, check each candidate against it cell by cell where it matters, and choose.

--Training Examples--
{examples}--End of Training Examples--

--Test Input--
{test}
--End of Test Input--

--Candidate Outputs--
{candidates}--End of Candidate Outputs--

End your reply with one line of the form ANSWER: <letter>, or ANSWER: NONE if no candidate is correct."""

LETTERS = 'ABCDEFGH'


def pick_prompt(task, test_index, candidates):
    examples = ''.join(f"--Example {i}-- \n\n INPUT: \n\n{json.dumps(p['input'])}\n\nOUTPUT: \n\n{json.dumps(p['output'])}\n\n"
                       for i, p in enumerate(task['train']))
    cands = ''.join(f"--Candidate {LETTERS[k]}-- \n\n{json.dumps(g)}\n\n" for k, g in enumerate(candidates))
    return PICK_PROMPT.format(examples=examples, test=json.dumps(task['test'][test_index]['input']), candidates=cands)


def parse_pick(text, n):
    found = re.findall(r'ANSWER:\s*\**\s*([A-H]|NONE)\b', text or '', flags=re.I)
    if not found or found[-1].upper() == 'NONE':
        return None
    k = LETTERS.index(found[-1].upper())
    return k if k < n else None


def pick_sample(task, test_index, candidates, args, deadline, seed, server):
    """Qwen chooses among candidate grids (shuffled to avoid position bias); returns the chosen grid or None."""
    order = list(range(len(candidates)))
    random.Random(seed).shuffle(order)
    shown = [candidates[k] for k in order]
    record = {'tokens': 0, 'pick': None, 'finish': None, 'error': None, 'server': server, 'test_index': test_index,
              'n_candidates': len(candidates), 'kind': 'pick'}
    payload = {'model': args.model, 'messages': [{'role': 'user', 'content': pick_prompt(task, test_index, shown)}],
               'max_tokens': args.pick_think_tokens + 1024, 'temperature': args.temperature, 'top_p': args.top_p,
               'top_k': args.top_k, 'seed': seed, 'thinking_token_budget': args.pick_think_tokens,
               'chat_template_kwargs': {'enable_thinking': True, 'reasoning_effort': args.effort}}
    try:
        body = chat(server, payload, deadline-time.time())
    except Exception as error:
        record['error'] = f'{type(error).__name__}: {str(error)[:200]}'
        return record
    record['tokens'] = (body.get('usage') or {}).get('completion_tokens', 0)
    choice = body['choices'][0]
    record['finish'] = choice.get('finish_reason')
    k = parse_pick(choice['message'].get('content'), len(shown))
    if k is not None:
        record['pick'] = shown[k]
    return record


def pick_pool(nvarc_ranked, samples, test_index, limit):
    """Distinct candidate grids for one test output: NVARC's ranked list first, then Qwen's answers."""
    pool = []
    for grid in [c['grid'] for c in nvarc_ranked] + [x['test_outputs'][test_index] for x in samples
                                                       if x['test_outputs'][test_index] is not None]:
        if grid not in pool:
            pool.append(grid)
    return pool[:limit]


def _grid(value):
    if not (isinstance(value, list) and value and all(isinstance(r, list) and r for r in value)):
        return None
    try:
        grid = [[int(x) for x in row] for row in value]
        validate_grid(grid)
    except (TypeError, ValueError):
        return None
    return grid


def parse_answer(text, n_tests):
    """The last {"test_outputs": [...]} object in the reply; a bare grid is accepted for single-test tasks."""
    text = text or ''
    decoder = json.JSONDecoder()
    for match in reversed(list(JSON_BLOCK.finditer(text))):
        try:
            value, _ = decoder.raw_decode(text, match.start())
        except ValueError:
            continue
        outs = value.get('test_outputs')
        if isinstance(outs, list) and n_tests == 1 and _grid(outs) is not None:
            outs = [outs]  # a single grid given without the outer list
        if isinstance(outs, list) and len(outs) == n_tests:
            grids = [_grid(g) for g in outs]
            if all(g is not None for g in grids):
                return grids
    if n_tests == 1:  # fallback: the last JSON-looking 2D list
        for start in reversed([m.start() for m in re.finditer(r'\[\s*\[', text)]):
            try:
                value, _ = decoder.raw_decode(text, start)
            except ValueError:
                continue
            grid = _grid(value)
            if grid is not None:
                return [grid]
    return None


CODE_PROMPT = """You are participating in a puzzle solving competition. You are an expert at solving puzzles.

Below is a list of input and output pairs with a pattern. Your goal is to identify the pattern or transformation in the training examples that maps the input to the output.

--Training Examples--
{examples}--End of Training Examples--

--Test Input(s)--
{tests}--End of Test Input(s)--

Do not write out any output grid. Instead, once you have found the rule, write a Python function `transform(grid)` that implements it: it takes one input grid (a list of lists of ints) and returns the output grid (a list of lists of ints). Use only the standard library and numpy. It will be run on every training input to check it reproduces the outputs exactly, and then on the test input(s). Make it general (no hard-coded example outputs). End your reply with the complete program in one ```python code block."""

CODE_RESCUE = ("Stop reasoning now. Write the Python function `transform(grid)` implementing the rule you found, as a "
               "complete program in one ```python code block.")


def code_prompt(task):
    examples = ''.join(f"--Example {i}-- \n\n INPUT: \n\n{json.dumps(p['input'])}\n\nOUTPUT: \n\n{json.dumps(p['output'])}\n\n"
                       for i, p in enumerate(task['train']))
    tests = ''.join(f"--Test {j}-- \n\n{json.dumps(t['input'])}\n\n" for j, t in enumerate(task['test']))
    return CODE_PROMPT.format(examples=examples, tests=tests)


def closeness(task, evaluation):
    """Mean fraction of correct cells over the demos (0 for a wrong size or an error)."""
    total = 0.
    for pair, result in zip(task['train'], evaluation['train_outputs']):
        got, want = result.get('grid'), pair['output']
        if got and len(got) == len(want) and len(got[0]) == len(want[0]):
            total += sum(a == b for ra, rb in zip(got, want) for a, b in zip(ra, rb))/(len(want)*len(want[0]))
    return total/len(task['train'])


def code_sample(task, args, deadline, seed, server, think=None):
    """xhigh reasoning, answer as transform(); verified on the demos; one repair turn when close or crashing."""
    messages = [{'role': 'user', 'content': code_prompt(task)}]
    record = {'tokens': 0, 'test_outputs': None, 'finish': None, 'error': None, 'rescued': False, 'server': server,
              'verified': False, 'closeness': 0., 'repairs': 0, 'programs': 0}
    best, think = None, think or args.think_tokens
    reasoning_all, content_all = '', ''
    for round_ in range(1 + args.repairs):
        if deadline-time.time() < 60:
            record['error'] = record['error'] or 'deadline'
            break
        payload = {'model': args.model, 'messages': messages, 'max_tokens': think + args.answer_tokens,
                   'temperature': args.temperature, 'top_p': args.top_p, 'top_k': args.top_k, 'seed': seed+round_,
                   'chat_template_kwargs': {'enable_thinking': True, 'reasoning_effort': args.effort},
                   'thinking_token_budget': think}
        try:
            body = chat(server, payload, deadline-time.time())
        except Exception as error:
            record['error'] = f'{type(error).__name__}: {str(error)[:200]}'
            break
        record['tokens'] += (body.get('usage') or {}).get('completion_tokens', 0)
        choice = body['choices'][0]
        record['finish'] = choice.get('finish_reason')
        content = choice['message'].get('content') or ''
        reasoning = choice['message'].get('reasoning_content') or choice['message'].get('reasoning') or ''
        reasoning_all += reasoning
        content_all += content
        code = extract_code(content)
        if code is None and deadline-time.time() > 60:
            notes = (content or reasoning)[-args.rescue_context_chars:]
            try:
                body = chat(server, {'model': args.model, 'max_tokens': args.answer_tokens, 'temperature': 0.3,
                                     'messages': messages + [{'role': 'assistant', 'content': notes},
                                                             {'role': 'user', 'content': CODE_RESCUE}],
                                     'chat_template_kwargs': {'enable_thinking': False}}, deadline-time.time())
                record['tokens'] += (body.get('usage') or {}).get('completion_tokens', 0)
                content = body['choices'][0]['message'].get('content') or ''
                content_all += '\n[rescue]\n' + content
                code = extract_code(content)
                record['rescued'] = True
            except Exception as error:
                record['error'] = f'rescue {type(error).__name__}: {str(error)[:200]}'
        if code is None:
            break
        record['programs'] += 1
        evaluation = evaluate_program(code, task)
        score = closeness(task, evaluation)
        if best is None or (evaluation['verified'], score) > (best[0]['verified'], best[1]):
            best = (evaluation, score, code)
        if evaluation['verified']:
            break
        errored = any('error' in r for r in evaluation['train_outputs'])
        if round_ >= args.repairs or not (errored or score >= args.repair_min):
            break  # far from the rule: do not spend more tokens on this task
        record['repairs'] += 1
        messages = messages + [{'role': 'assistant', 'content': f"```python\n{code}```"},
                               {'role': 'user', 'content': feedback_message(task, evaluation)}]
        think = args.repair_think_tokens
    if best:
        evaluation, score, code = best
        record.update(verified=evaluation['verified'], closeness=round(score, 4), code=code)
        if all(g is not None for g in evaluation['test_outputs']):
            record['test_outputs'] = evaluation['test_outputs']
    if args.save_traces:
        record['trace'] = {'reasoning': reasoning_all, 'content': content_all}
    return record


def chat(base_url, payload, timeout):
    request = urllib.request.Request(base_url.rstrip('/')+'/chat/completions', data=json.dumps(payload).encode(),
                                     headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=max(1, timeout)) as response:
        return json.loads(response.read().decode())


def sample(task, args, deadline, seed, server, test_index=None, think=None):
    """One xhigh reasoning pass; a short no-thinking rescue turn if it ends without a parseable answer.

    With test_index (ARC Prize style) the call solves that one test input and returns a one-grid list."""
    if test_index is not None:
        n_tests = 1
        messages = [{'role': 'user', 'content': arcprize_prompt(task, test_index)}]
    else:
        n_tests = len(task['test'])
        messages = [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': task_prompt(task)}]
    record = {'tokens': 0, 'test_outputs': None, 'finish': None, 'error': None, 'rescued': False, 'server': server}
    think = think or args.think_tokens
    max_tokens = think + args.answer_tokens
    for _ in range(3):
        payload = {'model': args.model, 'messages': messages, 'max_tokens': max_tokens, 'temperature': args.temperature,
                   'top_p': args.top_p, 'top_k': args.top_k, 'seed': seed,
                   'chat_template_kwargs': {'enable_thinking': True, 'reasoning_effort': args.effort}}
        if args.think_tokens:
            payload['thinking_token_budget'] = min(think, max_tokens)
        try:
            body = chat(server, payload, deadline-time.time())
            break
        except urllib.error.HTTPError as error:
            detail = error.read().decode(errors='replace')[:400]
            if error.code == 400 and 'thinking' in detail.lower() and args.think_tokens:
                args.think_tokens = 0
                continue
            limit = re.search(r'maximum context length is (\d+)', detail)
            prompt = re.search(r'(\d+) (?:input|prompt) tokens', detail)
            if limit and max_tokens > 4096:  # shrink to fit this prompt in the context window
                used = int(prompt.group(1)) if prompt else max_tokens//2
                max_tokens = max(4096, int(limit.group(1))-used-64)
                continue
            record['error'] = f'HTTP {error.code}: {detail[:200]}'
            return record
        except Exception as error:
            record['error'] = f'{type(error).__name__}: {error}'
            return record
    else:
        record['error'] = 'request retries exhausted'
        return record
    record['tokens'] += (body.get('usage') or {}).get('completion_tokens', 0)
    choice = body['choices'][0]
    message = choice['message']
    record['finish'] = choice.get('finish_reason')
    content = message.get('content') or ''
    reasoning = message.get('reasoning_content') or message.get('reasoning') or ''
    record['test_outputs'] = parse_answer(content, n_tests)
    record['first_answer'] = record['test_outputs'] is not None
    if args.save_traces:
        record['trace'] = {'reasoning': reasoning, 'content': content,
                           'reasoning_tokens_est': len(reasoning)//3}
    if record['test_outputs'] is None and deadline-time.time() > 60:
        # Thinking ran out (or the answer was malformed): ask for the answer without more thinking.
        notes = (content or reasoning)[-args.rescue_context_chars:]
        rescue = messages + [{'role': 'assistant', 'content': notes}, {'role': 'user', 'content': RESCUE}]
        try:
            body = chat(server, {'model': args.model, 'messages': rescue, 'max_tokens': args.answer_tokens,
                                 'temperature': 0.3, 'top_p': args.top_p, 'top_k': args.top_k, 'seed': seed+1,
                                 'chat_template_kwargs': {'enable_thinking': False}}, deadline-time.time())
            record['tokens'] += (body.get('usage') or {}).get('completion_tokens', 0)
            record['test_outputs'] = parse_answer(body['choices'][0]['message'].get('content'), n_tests)
            record['rescued'] = True
        except Exception as error:
            record['error'] = f'rescue {type(error).__name__}: {error}'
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
    parser.add_argument('--samples', type=int, default=2)
    parser.add_argument('--think-tokens', type=int, default=40960)
    parser.add_argument('--answer-tokens', type=int, default=8192)
    parser.add_argument('--rescue-context-chars', type=int, default=12000)
    parser.add_argument('--effort', default='xhigh', choices=['low', 'medium', 'xhigh'])
    parser.add_argument('--temperature', type=float, default=1.0)
    parser.add_argument('--top-p', type=float, default=.95)
    parser.add_argument('--top-k', type=int, default=20)
    parser.add_argument('--min-launch-seconds', type=float, default=600)
    parser.add_argument('--only', default='')
    parser.add_argument('--per-test', action='store_true', help='ARC Prize style: one call per test input, their prompt')
    parser.add_argument('--answer', default='grid', choices=['grid', 'code'], help='code: answer with a verified transform()')
    parser.add_argument('--repairs', type=int, default=1)
    parser.add_argument('--repair-min', type=float, default=0.7, help='repair only programs at least this close on the demos')
    parser.add_argument('--repair-think-tokens', type=int, default=16384)
    parser.add_argument('--nvarc-candidates', default='', help='NVARC ranked candidates; enables the pick phase')
    parser.add_argument('--pick-window', type=float, default=0,
                        help='last N seconds: no new long answers; freed streams pick among candidates instead')
    parser.add_argument('--pick-think-tokens', type=int, default=16384)
    parser.add_argument('--pick-candidates', type=int, default=6)
    parser.add_argument('--pick-stop-seconds', type=float, default=900, help='no new picks in the last N seconds')
    parser.add_argument('--queue', default='', help='JSON [[task, test index], ...]: only these outputs, in this order')
    parser.add_argument('--budget-formula', action='store_true',
                        help='per call: min(96k, max(20k, 44702 + 10.75*prompt cells)) total tokens (Oct-23 design)')
    parser.add_argument('--retry-until-agree', type=int, default=0,
                        help='extra attempts per output (after the first pass) until two answers agree')
    parser.add_argument('--tail-rate', type=float, default=0,
                        help='measured tokens/s per stream; near the deadline, cap each new answer to what can finish')
    parser.add_argument('--tail-min-think', type=int, default=20000, help='do not start an answer that can think less')
    parser.add_argument('--tail-margin', type=float, default=180)
    parser.add_argument('--min-think-tokens', type=int, default=0,
                        help='time controller: shrink budgets toward this so every first-pass job still fits')
    parser.add_argument('--save-traces', default='', help='directory for one JSON per sample (reasoning + answer)')
    parser.add_argument('--model', default='')
    args = parser.parse_args()
    servers = [u.strip() for u in args.base_url.split(',') if u.strip()]
    if not args.model:
        try:
            with urllib.request.urlopen(servers[0].rstrip('/')+'/models', timeout=30) as response:
                args.model = json.loads(response.read())['data'][0]['id']
        except Exception:
            args.model = 'arc-qwen'
    random.seed(4242)
    challenges = read_json(args.challenges)
    order = [t for t in read_json(args.order) if t in challenges]
    order += [t for t in challenges if t not in order]
    if args.only:
        order = [t for t in order if t in set(args.only.split(','))]
    # Breadth first: one sample per task (or per test input), then the second.
    queue_list = [tuple(x) for x in read_json(args.queue)] if args.queue else None
    if queue_list is not None:
        queue_list = [(t, i) for t, i in queue_list if t in challenges and i < len(challenges[t]['test'])]
        jobs = [(t, i, k) for k in range(args.samples) for t, i in queue_list]
    elif args.per_test:
        jobs = [(t, i, k) for k in range(args.samples) for t in order for i in range(len(challenges[t]['test']))]
    else:
        jobs = [(t, None, k) for k in range(args.samples) for t in order]
    attempts, running = {}, set()

    def agreed(t, i):
        answers = [x['test_outputs'][i] for x in state[t]['samples'] if x['test_outputs'][i] is not None]
        lists = nvarc.get(t) or []
        top2 = [c['grid'] for c in (lists[i] if i < len(lists) else [])[:2]]
        return any(answers.count(a) >= 2 or a in top2 for a in answers)

    def next_retry():
        for t, i in (queue_list or []):
            if (t, i) not in running and attempts.get((t, i), 0) < 1+args.retry_until_agree and not agreed(t, i):
                return t, i
        return None

    def formula_think(t, i):
        task = challenges[t]
        grids = [g for p in task['train'] for g in (p['input'], p['output'])] + [task['test'][i or 0]['input']]
        cells = sum(len(g)*len(g[0]) for g in grids)
        total = min(96000, max(20000, int(44702 + 10.75*cells)))
        return max(4096, total - args.answer_tokens)
    state = {t: {'samples': [], 'tokens': 0, 'started': 0, 'picks': []} for t in order}
    nvarc = read_json(args.nvarc_candidates) if args.nvarc_candidates and Path(args.nvarc_candidates).is_file() else {}
    pick_enabled = bool(nvarc) and bool(args.pick_window)
    picked = set()

    def next_pick():
        """Most NVARC-uncertain test output (missing NVARC first) that has 2+ distinct candidates and no pick yet."""
        best = None
        for t in order:
            for i in range(len(challenges[t]['test'])):
                if (t, i) in picked:
                    continue
                lists = nvarc.get(t) or []
                ranked = lists[i] if i < len(lists) else []
                cands = pick_pool(ranked, state[t]['samples'], i, args.pick_candidates)
                if len(cands) < 2:
                    continue
                doubt = ranked[0].get('mean_aug_nll', 0.) if ranked else float('inf')
                if best is None or doubt > best[0]:
                    best = (doubt, t, i, cands)
        return best
    lock, done = threading.Lock(), queue.Queue()
    load = {url: 0 for url in servers}
    pool = ThreadPoolExecutor(max_workers=args.streams)
    inflight, started, next_job = 0, time.time(), 0

    def budget():
        """Thinking budget for the next job: full, unless the measured token rate says the remaining first-pass jobs
        will not fit before the deadline (then spread the remaining capacity, down to --min-think-tokens)."""
        if not args.min_think_tokens:
            return args.think_tokens
        elapsed = time.time()-started
        first_left = sum(1 for _, _, k in jobs[next_job:] if k == 0)
        if not first_left or elapsed < 600 or not done_tokens[0]:
            return args.think_tokens
        capacity = done_tokens[0]/elapsed*(args.deadline-time.time())
        share = capacity/(first_left+inflight) - args.answer_tokens
        return int(max(args.min_think_tokens, min(args.think_tokens, share)))

    done_tokens = [0]

    def run_pick(task_id, test_index, pool, seed):
        with lock:
            url = min(servers, key=lambda u: load[u])
            load[url] += 1
        try:
            record = pick_sample(challenges[task_id], test_index, pool, args, args.deadline, seed, url)
        except Exception as error:
            record = {'error': f'{type(error).__name__}: {error}', 'tokens': 0, 'pick': None, 'kind': 'pick',
                      'test_index': test_index}
        with lock:
            load[url] -= 1
        done.put((task_id, record))

    def run(task_id, seed, test_index, think):
        with lock:
            url = min(servers, key=lambda u: load[u])
            load[url] += 1
        try:
            if args.answer == 'code':
                record = code_sample(challenges[task_id], args, args.deadline, seed, url, think)
            else:
                record = sample(challenges[task_id], args, args.deadline, seed, url, test_index, think)
            record['think_budget'] = think
            if test_index is not None and record.get('test_outputs'):
                outs = [None]*len(challenges[task_id]['test'])
                outs[test_index] = record['test_outputs'][0]
                record['test_outputs'] = outs
            record['test_index'] = test_index
        except Exception as error:
            record = {'error': f'{type(error).__name__}: {error}', 'tokens': 0, 'test_outputs': None}
        with lock:
            load[url] -= 1
        done.put((task_id, record))

    def save():
        write_json(args.output, {t: {'samples': s['samples'], 'picks': s['picks'], 'completion_tokens': s['tokens'],
                                     'requests': s['started']} for t, s in state.items()})

    save()
    with open(args.telemetry, 'a') as log:
        while True:
            # Pick phase: the last --pick-window seconds (long answers started then could not finish), or earlier
            # once every long-answer job has been launched.
            picking = pick_enabled and (args.deadline-time.time() < args.pick_window or next_job >= len(jobs))
            while picking and inflight < args.streams and args.deadline-time.time() > args.pick_stop_seconds:
                with lock:
                    target = next_pick()
                if target is None:
                    break
                _, task_id, test_index, cands = target
                picked.add((task_id, test_index))
                pool.submit(run_pick, task_id, test_index, cands, random.randrange(2**30))
                inflight += 1
            launch_ok = lambda: args.deadline-time.time() > max(args.min_launch_seconds,
                                                                 args.pick_window if pick_enabled else 0)
            # Smart ending: an answer that cannot finish before the deadline is wasted, so near the end each new
            # answer thinks only as long as fits (measured per-stream speed), and none starts below --tail-min-think.
            tail_fit = lambda: int((args.deadline-time.time()-args.tail_margin)*args.tail_rate) - args.answer_tokens
            while not picking and inflight < args.streams and launch_ok() \
                    and not (args.tail_rate and tail_fit() < args.tail_min_think):
                if next_job < len(jobs):
                    task_id, test_index, _ = jobs[next_job]
                    next_job += 1
                elif args.retry_until_agree:
                    with lock:
                        target = next_retry()
                    if target is None:
                        break
                    task_id, test_index = target
                else:
                    break
                think = formula_think(task_id, test_index) if args.budget_formula else budget()
                if args.budget_formula and args.min_think_tokens:
                    think = min(think, max(args.min_think_tokens, budget()))
                if args.tail_rate:
                    think = min(think, tail_fit())
                attempts[(task_id, test_index)] = attempts.get((task_id, test_index), 0) + 1
                running.add((task_id, test_index))
                state[task_id]['started'] += 1
                pool.submit(run, task_id, random.randrange(2**30), test_index, think)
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
            running.discard((task_id, record.get('test_index')))
            done_tokens[0] += record.get('tokens', 0)
            trace = record.pop('trace', None)
            if args.save_traces and trace is not None:
                Path(args.save_traces).mkdir(parents=True, exist_ok=True)
                name = f"{task_id}_{state[task_id]['started']}_{int(time.time()*1000)%100000}.json"
                write_json(Path(args.save_traces)/name, {'task_id': task_id, 'answer': record.get('test_outputs'),
                                                         'tokens': record.get('tokens'), 'finish': record.get('finish'),
                                                         'rescued': record.get('rescued'),
                                                         'test_index': record.get('test_index'),
                                                         'verified': record.get('verified'), 'closeness': record.get('closeness'),
                                                         'repairs': record.get('repairs'), 'code': record.get('code'), **trace})
            with lock:
                st = state[task_id]
                st['tokens'] += record.get('tokens', 0)
                if record.get('kind') == 'pick' and record.get('pick') is not None:
                    st['picks'].append({'test_index': record['test_index'], 'grid': record['pick'],
                                        'n_candidates': record.get('n_candidates')})
                if record.get('test_outputs'):
                    entry = {'test_outputs': record['test_outputs']}
                    if args.answer == 'code':
                        entry.update(verified=record.get('verified'), closeness=record.get('closeness'))
                    st['samples'].append(entry)
                save()
            log.write(json.dumps({'task_id': task_id, 'time': time.time(), 'elapsed': time.time()-started,
                                  'answered': bool(record.get('test_outputs')),
                                  **{k: v for k, v in record.items() if k not in ('test_outputs', 'code', 'pick')},
                                  'picked': record.get('pick') is not None if record.get('kind') == 'pick' else None})+'\n')
            log.flush()
            print(f"{time.time()-started:7.0f}s {task_id} answered={bool(record.get('test_outputs'))} "
                  f"tok={record.get('tokens')} finish={record.get('finish')} rescued={record.get('rescued')} "
                  f"err={record.get('error')} | inflight={inflight} queued={len(jobs)-next_job}", flush=True)
    with lock:
        save()
    summary = {'elapsed': time.time()-started, 'samples_started': next_job, 'samples_total': len(jobs),
               'answered_samples': sum(len(s['samples']) for s in state.values()),
               'tasks_with_answer': sum(bool(s['samples']) for s in state.values()),
               'tasks_verified': sum(any(x.get('verified') for x in s['samples']) for s in state.values()),
               'picks_made': sum(len(s['picks']) for s in state.values()), 'picks_attempted': len(picked),
               'outputs_attempted': len(attempts), 'attempts': sum(attempts.values()),
               'outputs_agreed': sum(agreed(t, i) for t, i in attempts if i is not None),
               'completion_tokens': sum(s['tokens'] for s in state.values()), 'unfinished_at_deadline': inflight}
    summary['tokens_per_second'] = summary['completion_tokens']/max(1, summary['elapsed'])
    print(json.dumps(summary), flush=True)
    pool.shutdown(wait=False, cancel_futures=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
