import bz2
import json
import pickle
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from arc.codegen import (build_prompt, evaluate_program, extract_code, feedback_message, merge_attempts,
                         run_program, vote)
from arc.nvarc_public import load_candidates, uncertainty

ROOT = Path(__file__).resolve().parents[1]
TASK = {'train': [{'input': [[1, 0]], 'output': [[0, 1]]}, {'input': [[2, 3, 0]], 'output': [[0, 3, 2]]}],
        'test': [{'input': [[4, 5]]}]}
FLIP = "def transform(grid):\n    return [row[::-1] for row in grid]\n"
WRONG = "def transform(grid):\n    return grid\n"


class CodegenTests(unittest.TestCase):
    def test_extract_last_transform_block(self):
        text = f"<think>```python\ndef transform(g): return 1\n```</think>Answer:\n```python\n{FLIP}```"
        self.assertEqual(extract_code(text), FLIP)
        self.assertIsNone(extract_code("<think>unfinished"))
        self.assertIsNone(extract_code("```python\nprint(1)\n```"))

    def test_verified_and_test_output(self):
        result = evaluate_program(FLIP, TASK)
        self.assertTrue(result['verified'])
        self.assertEqual(result['test_outputs'], [[[5, 4]]])

    def test_failure_feedback(self):
        result = evaluate_program(WRONG, TASK)
        self.assertFalse(result['verified'])
        message = feedback_message(TASK, result)
        self.assertIn('0 of 2', message)
        self.assertIn('Expected output', message)

    def test_errors_timeouts_and_bad_outputs(self):
        cases = ["def transform(g):\n    raise ValueError('x')\n",
                 "def transform(g):\n    while True: pass\n",
                 "def transform(g):\n    return [[11]]\n",
                 "def transform(g):\n    return [1, 2]\n",
                 "import os\nprint('noise')\ndef transform(g):\n    return np.array(g)*1.0\n"]
        outs = [run_program(code, [[[1]]], per_call_seconds=1.0)[0] for code in cases]
        self.assertIn('ValueError', outs[0]['error'])
        self.assertIn('error', outs[1])
        self.assertIn('error', outs[2])
        self.assertIn('error', outs[3])
        self.assertEqual(outs[4], {'grid': [[1]]})

    def test_merge_keeps_nvarc_best(self):
        a, b, v = [[1]], [[2]], [[3]]
        self.assertEqual(merge_attempts([a, b], [v], [], [[0]]), {'attempt_1': v, 'attempt_2': a})
        self.assertEqual(merge_attempts([a, b], [b], [], [[0]]), {'attempt_1': a, 'attempt_2': b})
        self.assertEqual(merge_attempts([], [], [], [[0]]), {'attempt_1': [[0]], 'attempt_2': [[0]]})
        self.assertEqual(merge_attempts([a], [], [v], [[0]]), {'attempt_1': a, 'attempt_2': v})

    def test_vote_majority(self):
        runs = [{'test_outputs': [[[1]]]}, {'test_outputs': [[[2]]]}, {'test_outputs': [[[2]]]}]
        self.assertEqual(vote(runs, 0), [[[2]], [[1]]])

    def test_nvarc_reader_ranks_like_upstream(self):
        challenges = {'abcd1234': TASK}
        with tempfile.TemporaryDirectory() as d:
            rows = [{'beam_score': .1, 'score_aug': [.1]*8, 'solution': np.array([[5, 4]])},
                    {'beam_score': 1.0, 'score_aug': [2.]*8, 'solution': np.array([[4, 5]])}]
            with bz2.BZ2File(Path(d)/'abcd1234_0.permute0123456789', 'w') as f:
                pickle.dump(rows, f)
            candidates, errors = load_candidates(challenges, d)
        self.assertFalse(errors)
        self.assertEqual(candidates['abcd1234'][0][0]['grid'], [[5, 4]])
        self.assertLess(uncertainty(candidates['abcd1234']), 1)
        self.assertEqual(uncertainty([[]]), float('inf'))


class FakeVLLM(BaseHTTPRequestHandler):
    calls = []

    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        FakeVLLM.calls.append(body)
        # First attempt is wrong; the feedback round returns the right program.
        code = FLIP if len(body['messages']) > 1 else WRONG
        chunks = [{'choices': [{'delta': {'reasoning_content': 'thinking'}}]},
                  {'choices': [{'delta': {'content': f"```python\n{code}```"}, 'finish_reason': 'stop'}]},
                  {'choices': [], 'usage': {'completion_tokens': 50}}]
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream')
        self.end_headers()
        for chunk in chunks:
            self.wfile.write(b'data: ' + json.dumps(chunk).encode() + b'\n\n')
        self.wfile.write(b'data: [DONE]\n\n')


class StageTests(unittest.TestCase):
    def test_refinement_loop_against_fake_server(self):
        server = ThreadingHTTPServer(('127.0.0.1', 0), FakeVLLM)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d/'c.json').write_text(json.dumps({'t1': TASK}))
            (d/'o.json').write_text(json.dumps(['t1']))
            result = subprocess.run([sys.executable, ROOT/'scripts/run_codegen_stage.py', '--challenges', d/'c.json',
                                     '--order', d/'o.json', '--deadline', str(time.time()+60),
                                     '--output', d/'r.json', '--telemetry', d/'t.jsonl', '--streams', '2',
                                     '--max-inflight-per-task', '1', '--min-launch-seconds', '0',
                                     '--base-url', f'http://127.0.0.1:{server.server_port}/v1'],
                                    capture_output=True, text=True, timeout=90)
            server.shutdown()
            self.assertEqual(result.returncode, 0, result.stderr)
            out = json.loads((d/'r.json').read_text())
            self.assertEqual(out['t1']['verified'][0]['test_outputs'], [[[5, 4]]])
            self.assertEqual(out['t1']['requests'], 2)
            self.assertIn('Your program is correct on 0 of 2', FakeVLLM.calls[1]['messages'][2]['content'])


if __name__ == '__main__':
    unittest.main()
