import json
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASK = {'train': [{'input': [[1, 0, 0]], 'output': [[0, 0, 1]]}], 'test': [{'input': [[4, 5, 6]]}]}


class Echo(BaseHTTPRequestHandler):
    calls = []

    def log_message(self, *args):
        pass

    def do_POST(self):
        Echo.calls.append(json.loads(self.rfile.read(int(self.headers['Content-Length']))))
        out = {'choices': [{'message': {'content': '[[6, 5, 4]]'}, 'finish_reason': 'stop'}], 'usage': {'completion_tokens': 5}}
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def run_stage(seconds_left, tail_rate):
    Echo.calls = []
    server = ThreadingHTTPServer(('127.0.0.1', 0), Echo)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d/'c.json').write_text(json.dumps({'t1': TASK}))
        (d/'o.json').write_text(json.dumps(['t1']))
        result = subprocess.run([sys.executable, ROOT/'scripts/run_direct_stage.py', '--challenges', d/'c.json',
                                 '--order', d/'o.json', '--deadline', str(time.time()+seconds_left), '--output', d/'r.json',
                                 '--telemetry', d/'t.jsonl', '--streams', '1', '--samples', '1', '--per-test',
                                 '--think-tokens', '80000', '--answer-tokens', '8192', '--min-launch-seconds', '0',
                                 '--tail-rate', str(tail_rate), '--tail-min-think', '20000', '--tail-margin', '0',
                                 '--model', 'm', '--base-url', f'http://127.0.0.1:{server.server_port}/v1'],
                                capture_output=True, text=True, timeout=120)
    server.shutdown()
    return result, json.loads(result.stdout.strip().splitlines()[-1])


class SmartEndingTests(unittest.TestCase):
    def test_plenty_of_time_keeps_full_budget(self):
        result, summary = run_stage(3600, 1000)  # fits about 3.6M tokens: no cap
        self.assertEqual(summary['answered_samples'], 1, result.stdout)
        self.assertEqual(Echo.calls[0]['thinking_token_budget'], 80000)

    def test_short_time_caps_the_budget(self):
        result, summary = run_stage(60, 1000)  # fits about 60k - 8192 answer tokens
        self.assertEqual(summary['answered_samples'], 1, result.stdout)
        self.assertTrue(20000 <= Echo.calls[0]['thinking_token_budget'] < 52000)

    def test_no_launch_when_nothing_can_finish(self):
        result, summary = run_stage(60, 100)  # fits only 6k tokens < 20k minimum
        self.assertEqual(summary['samples_started'], 0, result.stdout)
        self.assertEqual(Echo.calls, [])


if __name__ == '__main__':
    unittest.main()
