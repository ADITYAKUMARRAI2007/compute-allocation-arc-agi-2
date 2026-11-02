"""Qwen program-synthesis stage against a running vLLM server (stdlib + numpy).

Every task gets independent "chains". A chain asks Qwen for transform(grid),
runs it on the demonstrations, and on failure sends the differences back for up
to --max-rounds fixes. A task stops once a program passes every demonstration.
Tasks are served round-robin (fewest requests first), most uncertain NVARC
first, so no task gets a second request before every task has had one.
Results are saved after every completed request.
"""
import argparse
import json
import queue
import random
import statistics
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from arc.codegen import (build_prompt, code_hash, evaluate_program, extract_code, feedback_message,
                         prompt_token_bound)
from arc.data import read_json, write_json


def stream_completion(base_url, payload, deadline):
    started = time.time()
    text, usage, finish = [], {}, None
    request = urllib.request.Request(base_url.rstrip('/')+'/chat/completions',
                                     data=json.dumps(payload).encode(),
                                     headers={'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(request, timeout=max(1, min(300, deadline-time.time()))) as response:
            for raw in response:
                if time.time() >= deadline:
                    return {'content': None, 'error': 'deadline', 'elapsed': time.time()-started}
                if not raw.startswith(b'data:'):
                    continue
                line = raw[5:].strip()
                if line == b'[DONE]':
                    break
                event = json.loads(line)
                if event.get('usage'):
                    usage = event['usage']
                for choice in event.get('choices', []):
                    delta = choice.get('delta', {})
                    # Reasoning arrives separately; code is read from content only.
                    if delta.get('content'):
                        text.append(delta['content'])
                    if choice.get('finish_reason'):
                        finish = choice['finish_reason']
        return {'content': ''.join(text), 'finish_reason': finish, 'usage': usage,
                'elapsed': time.time()-started}
    except Exception as error:
        return {'content': None, 'error': f'{type(error).__name__}: {error}', 'elapsed': time.time()-started}


class Scheduler:
    def __init__(self, challenges, order, args):
        self.challenges = challenges
        self.order = {task_id: rank for rank, task_id in enumerate(order)}
        self.args = args
        self.state = {task_id: {'requests': 0, 'inflight': 0, 'verified': [], 'best_partial': None,
                                'chains': [], 'tokens': 0} for task_id in order}
        self.lock = threading.Lock()
        self.durations = []

    def next_job(self):
        """Pick (task, chain index or None for a new chain)."""
        best = None
        for task_id, st in self.state.items():
            if st['verified'] or st.get('dead') or st['inflight'] >= self.args.max_inflight_per_task:
                continue
            if self.args.max_requests_per_task and st['requests'] >= self.args.max_requests_per_task:
                continue
            rank = (st['requests'], self.order[task_id])
            if best is None or rank < best[0]:
                best = (rank, task_id)
        if best is None:
            return None
        task_id = best[1]
        st = self.state[task_id]
        for index, chain in enumerate(st['chains']):
            if not chain['busy'] and chain['code'] and chain['round'] < self.args.max_rounds:
                return task_id, index
        return task_id, None

    def launch(self, job):
        """Mark the job running and build its request; None if the prompt cannot fit."""
        task_id, index = job
        st = self.state[task_id]
        task = self.challenges[task_id]
        if index is None:
            messages = [{'role': 'user', 'content': build_prompt(task)}]
        else:
            messages = st['chains'][index]['messages']
        cap = min(self.args.max_tokens, self.args.max_model_len-prompt_token_bound(messages))
        if cap < self.args.min_tokens:
            if index is None:
                st['dead'] = True  # even the first prompt is too long for this server
            else:
                st['chains'][index]['code'] = None  # stop refining; start fresh chains instead
            return None
        if index is None:
            chain = {'messages': messages, 'round': 0, 'code': None, 'busy': True, 'id': len(st['chains'])}
            st['chains'].append(chain)
        else:
            chain = st['chains'][index]
            chain['busy'] = True
            chain['round'] += 1
        st['requests'] += 1
        st['inflight'] += 1
        payload = {'model': 'arc-qwen', 'messages': chain['messages'], 'stream': True,
                   'stream_options': {'include_usage': True}, 'max_tokens': cap,
                   'temperature': self.args.temperature, 'top_p': self.args.top_p, 'top_k': self.args.top_k,
                   'seed': random.randrange(2**31),
                   'chat_template_kwargs': {'enable_thinking': True, 'reasoning_effort': self.args.effort}}
        return task_id, chain, payload

    def finish(self, task_id, chain, result, code, evaluation, log):
        st = self.state[task_id]
        task = self.challenges[task_id]
        with self.lock:
            st['inflight'] -= 1
            chain['busy'] = False
            st['tokens'] += (result.get('usage') or {}).get('completion_tokens', 0)
            if result.get('elapsed') and result.get('finish_reason'):
                self.durations.append(result['elapsed'])
            record = {'task_id': task_id, 'chain': chain['id'], 'round': chain['round'],
                      'finish_reason': result.get('finish_reason'), 'error': result.get('error'),
                      'elapsed': result.get('elapsed'), 'usage': result.get('usage'),
                      'has_code': bool(code), 'time': time.time()}
            if evaluation:
                record.update(passed=evaluation['passed'], verified=evaluation['verified'], code_hash=code_hash(code))
                fraction = sum(evaluation['passed'])/len(evaluation['passed'])
                if evaluation['verified']:
                    st['verified'].append({'code': code, 'test_outputs': evaluation['test_outputs'],
                                           'chain': chain['id'], 'round': chain['round']})
                elif all(g is not None for g in evaluation['test_outputs']) and fraction > 0 and \
                        (st['best_partial'] is None or fraction > st['best_partial']['fraction']):
                    st['best_partial'] = {'fraction': fraction, 'test_outputs': evaluation['test_outputs'],
                                          'code': code}
                if not evaluation['verified']:
                    # Keep only the final answer (no reasoning) in the history.
                    answer = result['content'].rsplit('</think>', 1)[-1].strip()
                    chain['messages'] = chain['messages'] + [
                        {'role': 'assistant', 'content': answer},
                        {'role': 'user', 'content': feedback_message(task, evaluation)}]
                    chain['code'] = code
            else:
                chain['code'] = None  # truncated or no program: this chain ends
            log.write(json.dumps(record)+'\n')
            log.flush()

    def launch_allowed(self, deadline):
        remaining = deadline-time.time()
        if remaining < self.args.min_launch_seconds:
            return False
        if len(self.durations) >= 8:
            # Do not start a request that is unlikely to finish before the deadline.
            return remaining > .6*statistics.median(self.durations[-64:])
        return True

    def results(self):
        out = {}
        for task_id, st in self.state.items():
            out[task_id] = {'requests': st['requests'], 'completion_tokens': st['tokens'],
                            'verified': [{k: v for k, v in run.items()} for run in st['verified']],
                            'best_partial': st['best_partial']}
        return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--challenges', required=True)
    parser.add_argument('--order', required=True, help='JSON list of task IDs, most urgent first')
    parser.add_argument('--deadline', required=True, type=float)
    parser.add_argument('--output', required=True)
    parser.add_argument('--telemetry', required=True)
    parser.add_argument('--base-url', default='http://127.0.0.1:8000/v1')
    parser.add_argument('--streams', type=int, default=48)
    parser.add_argument('--max-inflight-per-task', type=int, default=2)
    parser.add_argument('--max-requests-per-task', type=int, default=0)
    parser.add_argument('--max-rounds', type=int, default=2)
    parser.add_argument('--max-tokens', type=int, default=20480)
    parser.add_argument('--min-tokens', type=int, default=4096)
    parser.add_argument('--max-model-len', type=int, default=40960)
    parser.add_argument('--effort', default='medium', choices=['low', 'medium', 'xhigh'])
    parser.add_argument('--temperature', type=float, default=1.0)
    parser.add_argument('--top-p', type=float, default=.95)
    parser.add_argument('--top-k', type=int, default=20)
    parser.add_argument('--min-launch-seconds', type=float, default=240)
    args = parser.parse_args()
    random.seed(1729)
    challenges = read_json(args.challenges)
    order = [t for t in read_json(args.order) if t in challenges]
    order += [t for t in challenges if t not in order]
    scheduler = Scheduler(challenges, order, args)
    done = queue.Queue()
    pool = ThreadPoolExecutor(max_workers=args.streams+4)
    inflight = 0
    started = time.time()

    def work(task_id, chain, payload):
        result, code, evaluation = {'content': None, 'error': 'not run'}, None, None
        try:
            result = stream_completion(args.base_url, payload, args.deadline)
            code = extract_code(result.get('content'))
            evaluation = evaluate_program(code, challenges[task_id]) if code else None
        except Exception as error:  # never lose the completion slot
            result = dict(result, error=f'{type(error).__name__}: {error}')
        done.put((task_id, chain, result, code, evaluation))

    with open(args.telemetry, 'a') as log:
        while time.time() < args.deadline:
            while inflight < args.streams and scheduler.launch_allowed(args.deadline):
                with scheduler.lock:
                    job = scheduler.next_job()
                    launched = scheduler.launch(job) if job else None
                if job is None:
                    break
                if launched is None:
                    continue
                task_id, chain, payload = launched
                pool.submit(work, task_id, chain, payload)
                inflight += 1
            if not inflight:
                break
            try:
                task_id, chain, result, code, evaluation = done.get(
                    timeout=min(2., max(.01, args.deadline-time.time())))
            except queue.Empty:
                continue
            inflight -= 1
            scheduler.finish(task_id, chain, result, code, evaluation, log)
            with scheduler.lock:
                write_json(args.output, scheduler.results())
    with scheduler.lock:
        write_json(args.output, scheduler.results())
    summary = {'elapsed': time.time()-started, 'requests': sum(s['requests'] for s in scheduler.state.values()),
               'verified_tasks': sum(bool(s['verified']) for s in scheduler.state.values()),
               'completion_tokens': sum(s['tokens'] for s in scheduler.state.values()),
               'unfinished_at_deadline': inflight}
    summary['tokens_per_second'] = summary['completion_tokens']/max(1, summary['elapsed'])
    print(json.dumps(summary), flush=True)
    pool.shutdown(wait=False, cancel_futures=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
