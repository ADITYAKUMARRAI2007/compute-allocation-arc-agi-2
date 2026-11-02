import json
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from arc.nvarc_public import output_confidence, qwen_queue

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
import run_pipeline as rp  # noqa: E402

TASK = {'train': [{'input': [[1, 0, 0]], 'output': [[0, 0, 1]]}], 'test': [{'input': [[4, 5, 6]]}]}


def cand(grid, views):
    return {'grid': grid, 'mean_aug_nll': sum(views)/len(views), 'view_nll': views, 'score': 0., 'count': 1}


class QueueTests(unittest.TestCase):
    def test_confidence_rule_and_queue(self):
        sure = [cand([[1]], [0.01]*8), cand([[2]], [3.0]*8)]
        unsure = [cand([[1]], [0.5]*8), cand([[2]], [0.4]*4 + [0.6]*4)]
        self.assertTrue(output_confidence(sure)['confident'])
        state = output_confidence(unsure)
        self.assertFalse(state['confident'])
        self.assertAlmostEqual(state['vote'], 0.5)
        self.assertTrue(output_confidence([])['missing'])
        queue, states = qwen_queue({'a': [sure], 'b': [unsure], 'c': [[]]}, fraction=0.7)
        self.assertEqual(queue, [('c', 0), ('b', 0)])  # missing first, confident never


class AgreementMergeTests(unittest.TestCase):
    def test_agreed_first_nvarc_top_kept(self):
        cands = {'t': [[{'grid': [[1]]}, {'grid': [[2]]}]]}
        run = lambda samples: rp.agreement_merge({'t': TASK}, cands, {'t': {'samples': samples}})['t'][0]
        q = lambda g: {'test_outputs': [g]}
        self.assertEqual(run([q([[3]])]), {'attempt_1': [[1]], 'attempt_2': [[3]]})
        self.assertEqual(run([q([[2]])]), {'attempt_1': [[2]], 'attempt_2': [[1]]})  # Qwen agrees with NVARC #2
        self.assertEqual(run([q([[3]]), q([[3]])]), {'attempt_1': [[3]], 'attempt_2': [[1]]})
        self.assertEqual(run([]), {'attempt_1': [[1]], 'attempt_2': [[2]]})
        none = rp.agreement_merge({'t': TASK}, {'t': [[]]}, {'t': {'samples': [q([[3]])]}})['t'][0]
        self.assertEqual(none['attempt_1'], [[3]])


class Alternating(BaseHTTPRequestHandler):
    calls = []

    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        Alternating.calls.append(body)
        grid = [[7, 7, 7]] if len(Alternating.calls) == 1 else [[6, 5, 4]]  # 1st differs, then agree
        out = {'choices': [{'message': {'content': json.dumps(grid)}, 'finish_reason': 'stop'}],
               'usage': {'completion_tokens': 5}}
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class RetryTests(unittest.TestCase):
    def test_retries_stop_when_two_answers_agree(self):
        server = ThreadingHTTPServer(('127.0.0.1', 0), Alternating)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d/'c.json').write_text(json.dumps({'t1': TASK}))
            (d/'o.json').write_text(json.dumps(['t1']))
            (d/'q.json').write_text(json.dumps([['t1', 0]]))
            (d/'n.json').write_text(json.dumps({'t1': [[{'grid': [[9, 9, 9]], 'mean_aug_nll': 1.0}]]}))
            result = subprocess.run([sys.executable, ROOT/'scripts/run_direct_stage.py', '--challenges', d/'c.json',
                                     '--order', d/'o.json', '--deadline', str(time.time()+600), '--output', d/'r.json',
                                     '--telemetry', d/'t.jsonl', '--streams', '1', '--samples', '1', '--per-test',
                                     '--queue', d/'q.json', '--nvarc-candidates', d/'n.json', '--retry-until-agree', '4',
                                     '--budget-formula', '--min-launch-seconds', '0', '--model', 'm',
                                     '--base-url', f'http://127.0.0.1:{server.server_port}/v1'],
                                    capture_output=True, text=True, timeout=120)
            server.shutdown()
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            summary = json.loads(result.stdout.strip().splitlines()[-1])
            self.assertEqual((summary['attempts'], summary['outputs_agreed']), (3, 1))  # 7s, 6s, 6s -> agreed, stop
        budget = Alternating.calls[0]['thinking_token_budget']
        self.assertEqual(budget, min(96000, max(20000, int(44702 + 10.75*9))) - 8192)


if __name__ == '__main__':
    unittest.main()
