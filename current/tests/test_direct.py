import importlib.util
import json
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from arc.codegen import merge_attempts

ROOT = Path(__file__).resolve().parents[1]
TASK = {'train': [{'input': [[1, 0, 0]], 'output': [[0, 0, 1]]}, {'input': [[2, 3, 0]], 'output': [[0, 3, 2]]}],
        'test': [{'input': [[4, 5, 6]]}]}


def load():
    spec = importlib.util.spec_from_file_location('rds', ROOT/'scripts/run_direct_stage.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ParseTests(unittest.TestCase):
    def test_last_json_answer_wins_and_shapes_are_checked(self):
        rds = load()
        text = 'first try {"test_outputs": [[[1]]]} ... final:\n```json\n{"test_outputs": [[[6, 5, 4]]]}\n```'
        self.assertEqual(rds.parse_answer(text, 1), [[[6, 5, 4]]])
        self.assertEqual(rds.parse_answer('{"test_outputs": [[6, 5, 4]]}', 1), [[[6, 5, 4]]])  # missing outer list
        self.assertEqual(rds.parse_answer('{"test_outputs": [[[1]], [[2, 2]]]}', 2), [[[1]], [[2, 2]]])
        self.assertIsNone(rds.parse_answer('{"test_outputs": [[[1]]]}', 2))  # wrong number of grids
        self.assertIsNone(rds.parse_answer('{"test_outputs": [[[1, 2], [3]]]}', 1))  # ragged
        self.assertIsNone(rds.parse_answer('{"test_outputs": [[[12]]]}', 1))  # not a colour
        self.assertEqual(rds.parse_answer('so the answer is [[7, 7], [7, 7]]', 1), [[[7, 7], [7, 7]]])
        self.assertIsNone(rds.parse_answer('', 1))

    def test_prompt_lists_every_grid_and_the_format(self):
        prompt = load().task_prompt(TASK)
        self.assertIn('## Example 2', prompt)
        self.assertIn('## Test input 1', prompt)
        self.assertIn('"test_outputs"', prompt)


class MergeTests(unittest.TestCase):
    def test_direct_answer_takes_second_slot_and_never_displaces_nvarc_top(self):
        a, b, d, v = [[1]], [[2]], [[3]], [[4]]
        self.assertEqual(merge_attempts([a, b], [], [], [[0]], [d]), {'attempt_1': a, 'attempt_2': d})
        self.assertEqual(merge_attempts([a, b], [], [], [[0]], [a]), {'attempt_1': a, 'attempt_2': b})
        self.assertEqual(merge_attempts([], [], [], [[0]], [d, b]), {'attempt_1': d, 'attempt_2': b})
        self.assertEqual(merge_attempts([a, b], [v], [], [[0]], [d]), {'attempt_1': v, 'attempt_2': a})
        self.assertEqual(merge_attempts([a, b], [a], [], [[0]], [d]), {'attempt_1': a, 'attempt_2': d})
        self.assertEqual(merge_attempts([a, b], [b], [], [[0]], [d]), {'attempt_1': a, 'attempt_2': b})
        self.assertEqual(merge_attempts([], [v], [], [[0]], [d]), {'attempt_1': v, 'attempt_2': d})


class FakeDirectServer(BaseHTTPRequestHandler):
    requests = []

    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        FakeDirectServer.requests.append(body)
        thinking = body['chat_template_kwargs'].get('enable_thinking')
        if thinking and len(FakeDirectServer.requests) == 1:  # first sample: thinking runs out, no answer
            message, finish = {'content': '', 'reasoning_content': 'the rule reverses each row'}, 'length'
        elif not thinking:  # rescue turn
            message, finish = {'content': '{"test_outputs": [[[6, 5, 4]]]}'}, 'stop'
        else:
            message, finish = {'content': 'Reverse rows.\n{"test_outputs": [[[6, 5, 4]]]}',
                               'reasoning_content': 'xhigh thinking'}, 'stop'
        out = {'choices': [{'message': message, 'finish_reason': finish}], 'usage': {'completion_tokens': 100}}
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class DirectStageTests(unittest.TestCase):
    def test_samples_rescue_and_xhigh_payload(self):
        server = ThreadingHTTPServer(('127.0.0.1', 0), FakeDirectServer)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d/'c.json').write_text(json.dumps({'t1': TASK}))
            (d/'o.json').write_text(json.dumps(['t1']))
            result = subprocess.run([sys.executable, ROOT/'scripts/run_direct_stage.py', '--challenges', d/'c.json',
                                     '--order', d/'o.json', '--deadline', str(time.time()+120), '--output', d/'r.json',
                                     '--telemetry', d/'t.jsonl', '--streams', '1', '--samples', '2',
                                     '--min-launch-seconds', '0', '--model', 'm',
                                     '--base-url', f'http://127.0.0.1:{server.server_port}/v1'],
                                    capture_output=True, text=True, timeout=120)
            server.shutdown()
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            out = json.loads((d/'r.json').read_text())
            self.assertEqual(out['t1']['samples'], [{'test_outputs': [[[6, 5, 4]]]}] * 2)
            logs = [json.loads(line) for line in (d/'t.jsonl').read_text().splitlines()]
            self.assertEqual([log['rescued'] for log in logs], [True, False])
            summary = json.loads(result.stdout.strip().splitlines()[-1])
            self.assertEqual((summary['answered_samples'], summary['tasks_with_answer']), (2, 1))
        first = FakeDirectServer.requests[0]
        self.assertEqual(first['chat_template_kwargs'], {'enable_thinking': True, 'reasoning_effort': 'xhigh'})
        self.assertEqual((first['thinking_token_budget'], first['max_tokens'], first['temperature']), (40960, 49152, 1.0))
        rescue = FakeDirectServer.requests[1]
        self.assertEqual(rescue['messages'][-2]['content'], 'the rule reverses each row')


class PerTestTests(unittest.TestCase):
    def test_arcprize_prompt_and_bare_grid_answer(self):
        rds = load()
        two = dict(TASK, test=[{'input': [[4, 5, 6]]}, {'input': [[7, 8, 9]]}])
        prompt = rds.arcprize_prompt(two, 1)
        self.assertIn('--Example 1--', prompt)
        self.assertIn('[[7, 8, 9]]', prompt)
        self.assertNotIn('[[4, 5, 6]]', prompt)
        self.assertEqual(rds.parse_answer('```json\n[[9, 8, 7]]\n```', 1), [[[9, 8, 7]]])


class FakeCodeServer(BaseHTTPRequestHandler):
    requests = []

    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        FakeCodeServer.requests.append(body)
        if len(body['messages']) == 1:  # first attempt: a crashing program
            content = 'Rule: reverse each row.\n```python\ndef transform(grid):\n    return grid[5]\n```'
        else:  # repair turn after the error feedback
            content = '```python\ndef transform(grid):\n    return [row[::-1] for row in grid]\n```'
        out = {'choices': [{'message': {'content': content, 'reasoning_content': 'xhigh'}, 'finish_reason': 'stop'}],
               'usage': {'completion_tokens': 50}}
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class CodeModeTests(unittest.TestCase):
    def test_crash_then_repair_then_verified(self):
        server = ThreadingHTTPServer(('127.0.0.1', 0), FakeCodeServer)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d/'c.json').write_text(json.dumps({'t1': TASK}))
            (d/'o.json').write_text(json.dumps(['t1']))
            result = subprocess.run([sys.executable, ROOT/'scripts/run_direct_stage.py', '--challenges', d/'c.json',
                                     '--order', d/'o.json', '--deadline', str(time.time()+120), '--output', d/'r.json',
                                     '--telemetry', d/'t.jsonl', '--streams', '1', '--samples', '1', '--answer', 'code',
                                     '--think-tokens', '60000', '--min-launch-seconds', '0', '--model', 'm',
                                     '--save-traces', d/'tr', '--base-url', f'http://127.0.0.1:{server.server_port}/v1'],
                                    capture_output=True, text=True, timeout=120)
            server.shutdown()
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            out = json.loads((d/'r.json').read_text())
            self.assertEqual(out['t1']['samples'], [{'test_outputs': [[[6, 5, 4]]], 'verified': True, 'closeness': 1.0}])
            log = json.loads((d/'t.jsonl').read_text().splitlines()[0])
            self.assertEqual((log['repairs'], log['programs'], log['verified']), (1, 2, True))
            trace = json.loads(next((d/'tr').glob('*.json')).read_text())
            self.assertIn('row[::-1]', trace['code'])
        first, repair = FakeCodeServer.requests
        self.assertIn('Do not write out any output grid', first['messages'][0]['content'])
        self.assertEqual((first['thinking_token_budget'], repair['thinking_token_budget']), (60000, 16384))
        self.assertIn('error', repair['messages'][-1]['content'])

    def test_far_programs_are_not_repaired(self):
        rds = load()
        evaluation = {'train_outputs': [{'grid': [[1, 0, 0]]}, {'grid': [[2, 3, 0]]}]}
        self.assertAlmostEqual(rds.closeness(TASK, evaluation), 1/3)


class PickTests(unittest.TestCase):
    def test_parse_pick_and_prompt(self):
        rds = load()
        self.assertEqual(rds.parse_pick('thinking... ANSWER: B', 3), 1)
        self.assertEqual(rds.parse_pick('ANSWER: A ... actually ANSWER: **C**', 3), 2)
        self.assertIsNone(rds.parse_pick('ANSWER: NONE', 3))
        self.assertIsNone(rds.parse_pick('ANSWER: F', 3))
        self.assertIsNone(rds.parse_pick('no answer line', 3))
        prompt = rds.pick_prompt(TASK, 0, [[[1]], [[2]]])
        self.assertIn('--Candidate B--', prompt)
        self.assertIn('[[4, 5, 6]]', prompt)

    def test_pool_merges_nvarc_and_qwen_without_duplicates(self):
        rds = load()
        ranked = [{'grid': [[1]]}, {'grid': [[2]]}]
        samples = [{'test_outputs': [[[2]]]}, {'test_outputs': [[[3]]]}, {'test_outputs': [None]}]
        self.assertEqual(rds.pick_pool(ranked, samples, 0, 6), [[[1]], [[2]], [[3]]])
        self.assertEqual(rds.pick_pool(ranked, samples, 0, 2), [[[1]], [[2]]])


class FakePickServer(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        text = body['messages'][0]['content']
        if 'Candidate Outputs' in text:  # pick the candidate that is the reversed row
            import re
            letter = next(m.group(1) for m in re.finditer(r'--Candidate ([A-H])-- \n\n(\[\[.*?\]\])', text)
                          if json.loads(m.group(2)) == [[6, 5, 4]])
            content = f'ANSWER: {letter}'
        else:  # long answer: a wrong grid
            content = '[[4, 5, 6]]'
        out = {'choices': [{'message': {'content': content}, 'finish_reason': 'stop'}], 'usage': {'completion_tokens': 10}}
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class PickPhaseTests(unittest.TestCase):
    def test_pick_phase_runs_after_long_answers_and_is_saved(self):
        server = ThreadingHTTPServer(('127.0.0.1', 0), FakePickServer)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d/'c.json').write_text(json.dumps({'t1': TASK}))
            (d/'o.json').write_text(json.dumps(['t1']))
            (d/'n.json').write_text(json.dumps({'t1': [[{'grid': [[9, 9, 9]], 'mean_aug_nll': 2.0},
                                                        {'grid': [[6, 5, 4]], 'mean_aug_nll': 3.0}]]}))
            result = subprocess.run([sys.executable, ROOT/'scripts/run_direct_stage.py', '--challenges', d/'c.json',
                                     '--order', d/'o.json', '--deadline', str(time.time()+3600), '--output', d/'r.json',
                                     '--telemetry', d/'t.jsonl', '--streams', '2', '--samples', '1', '--per-test',
                                     '--min-launch-seconds', '0', '--model', 'm', '--nvarc-candidates', d/'n.json',
                                     '--pick-window', '600', '--pick-stop-seconds', '0',
                                     '--base-url', f'http://127.0.0.1:{server.server_port}/v1'],
                                    capture_output=True, text=True, timeout=120)
            server.shutdown()
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            out = json.loads((d/'r.json').read_text())
            self.assertEqual(out['t1']['samples'], [{'test_outputs': [[[4, 5, 6]]]}])
            self.assertEqual(out['t1']['picks'], [{'test_index': 0, 'grid': [[6, 5, 4]], 'n_candidates': 3}])
            summary = json.loads(result.stdout.strip().splitlines()[-1])
            self.assertEqual((summary['picks_made'], summary['picks_attempted']), (1, 1))


if __name__ == '__main__':
    unittest.main()
