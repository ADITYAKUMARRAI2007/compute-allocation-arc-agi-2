import json
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from arc.codegen import evaluate_program
from arc.repl_tools import kept_source, new_store, run_snippet

ROOT = Path(__file__).resolve().parents[1]
TASK = {'train': [{'input': [[1, 0, 0]], 'output': [[0, 0, 1]]}, {'input': [[2, 3, 0]], 'output': [[0, 3, 2]]}],
        'test': [{'input': [[4, 5, 6]]}]}


class ReplTests(unittest.TestCase):
    def test_preloaded_grids_helpers_and_kept_defs(self):
        store = new_store()
        out = run_snippet("print(train_inputs[0].shape, len(train), objects(train_inputs[1])[0]['color'])\n"
                          "def flip(g):\n    return np.asarray(g)[:, ::-1]", TASK, store)
        self.assertIn('(1, 3) 2', out)
        self.assertIn('[kept: flip]', out)
        out = run_snippet("print(diff(flip(train_inputs[0]), train_outputs[0]))", TASK, store)
        self.assertIn('[]', out)
        self.assertIn('def flip', kept_source(store))

    def test_errors_timeouts_and_truncation(self):
        self.assertIn('ZeroDivisionError', run_snippet('1/0', TASK))
        self.assertIn('Timeout', run_snippet('while True: pass', TASK, timeout=1))
        self.assertIn('truncated', run_snippet("print('x'*9000)", TASK))
        store = new_store()
        run_snippet("def bad(:\n  pass", TASK, store)
        self.assertEqual(store['defs'], {})


def reply(message, finish='tool_calls', tokens=100):
    return {'choices': [{'message': message, 'finish_reason': finish}], 'usage': {'completion_tokens': tokens}}


def call(name, code, cid):
    return {'id': cid, 'type': 'function', 'function': {'name': name, 'arguments': json.dumps({'code': code})}}


class FakeAgentServer(BaseHTTPRequestHandler):
    requests = []

    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        FakeAgentServer.requests.append(body)
        tool_msgs = [m for m in body['messages'] if m['role'] == 'tool']
        user_msgs = [m for m in body['messages'] if m['role'] == 'user']
        if not tool_msgs and len(user_msgs) == 1:
            out = reply({'content': '', 'reasoning_content': 'long thinking'}, finish='length')  # hits think cap
        elif not tool_msgs:
            out = reply({'content': '', 'tool_calls': [call('python', "def flip(g):\n    return [r[::-1] for r in g]\n"
                                                                       "print(flip(train_inputs[0].tolist()))", 'c1')]})
        elif len(tool_msgs) == 1:
            out = reply({'content': '', 'tool_calls': [call('submit', 'def transform(g):\n    return g', 'c2')]})
        else:  # second submit via Qwen XML markup in content (parser miss), using the kept function
            out = reply({'content': '<tool_call>\n<function=submit>\n<parameter=code>\ndef transform(g):\n'
                                    '    return flip(g)\n</parameter>\n</function>\n</tool_call>'}, finish='stop')
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class ForcedSubmitTests(unittest.TestCase):
    def test_submit_forced_after_python_streak(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location('ras', ROOT/'scripts/run_agent_stage.py')
        ras = importlib.util.module_from_spec(spec); spec.loader.exec_module(ras)
        seen = []

        def fake_chat(url, payload, timeout):
            seen.append(payload['tool_choice'])
            if payload['tool_choice'] != 'auto':
                return reply({'content': '', 'tool_calls': [call('submit', 'def transform(g):\n    return [r[::-1] for r in g]', 's')]})
            return reply({'content': '', 'tool_calls': [call('python', 'print(1)', f'p{len(seen)}')]})
        ras.chat = fake_chat
        args = type('A', (), dict(max_turns=20, attempt_tokens=10**6, turn_tokens=100, think_tokens=0, temperature=0.7,
                                  top_p=.95, top_k=20, effort='medium', base_url='x', turn_timeout=10, snippet_seconds=5,
                                  nudge_every=3, context_tokens=10**6, model='m', max_turns_extended=80, give_up_submits=6, give_up_cells=0.3))
        record = ras.attempt(TASK, args, time.time()+60, 1)
        self.assertTrue(record['verified'])
        self.assertEqual(seen[:3], ['auto', 'auto', 'auto'])
        self.assertEqual(seen[3]['function']['name'], 'submit')


class AgentStageTests(unittest.TestCase):
    def test_full_tool_loop(self):
        server = ThreadingHTTPServer(('127.0.0.1', 0), FakeAgentServer)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d/'c.json').write_text(json.dumps({'t1': TASK}))
            (d/'o.json').write_text(json.dumps(['t1']))
            result = subprocess.run([sys.executable, ROOT/'scripts/run_agent_stage.py', '--challenges', d/'c.json',
                                     '--order', d/'o.json', '--deadline', str(time.time()+120), '--output', d/'r.json',
                                     '--telemetry', d/'t.jsonl', '--streams', '1', '--attempts', '1',
                                     '--min-launch-seconds', '0',
                                     '--base-url', f'http://127.0.0.1:{server.server_port}/v1'],
                                    capture_output=True, text=True, timeout=120)
            server.shutdown()
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            out = json.loads((d/'r.json').read_text())
            self.assertEqual(out['t1']['verified'][0]['test_outputs'], [[[6, 5, 4]]])
            log = json.loads((d/'t.jsonl').read_text().splitlines()[0])
            self.assertEqual((log['python_calls'], log['submits'], log['turns']), (1, 2, 4))
        reqs = FakeAgentServer.requests
        self.assertEqual(reqs[0]['thinking_token_budget'], 12288)
        self.assertEqual(reqs[0]['tool_choice'], 'auto')
        self.assertIn('thinking limit', reqs[1]['messages'][-1]['content'])
        tool_replies = [m['content'] for m in reqs[-1]['messages'] if m['role'] == 'tool']
        self.assertIn('[kept: flip]', tool_replies[0])
        self.assertIn('Reproduced 0 of 2 examples', tool_replies[1])
        self.assertIn('expected 0 got 1', tool_replies[1])


if __name__ == '__main__':
    unittest.main()


class ImprovementTests(unittest.TestCase):
    def load(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location('ras2', ROOT/'scripts/run_agent_stage.py')
        ras = importlib.util.module_from_spec(spec); spec.loader.exec_module(ras)
        return ras

    def test_feedback_reports_size_and_cells(self):
        ras = self.load()
        from arc.codegen import evaluate_program
        ev = evaluate_program("def transform(g):\n    return g", TASK)
        text = ras.submit_feedback(TASK, ev)
        self.assertIn('Output size correct on 2 of 2', text)
        self.assertIn('of the 2 cells that should change you got 0 right', text)
        self.assertAlmostEqual(ras.cell_fraction(TASK, ev), 0.)  # copying the input earns nothing
        half = evaluate_program("def transform(g):\n    g = [list(r) for r in g]\n    g[0][0] = 0\n    return g", TASK)
        self.assertAlmostEqual(ras.cell_fraction(TASK, half), 0.5)  # one of two changing cells right per demo

    def test_perception_summary(self):
        ras = self.load()
        text = ras.perception_summary(TASK)
        self.assertIn('Example 1: input 1x3 -> output 1x3', text)
        self.assertIn('2 cells change', text)
        crop = {'train': [{'input': [[1, 2, 3], [4, 5, 6]], 'output': [[5, 6]]}], 'test': [{'input': [[1]]}]}
        self.assertIn('appears verbatim in the input at row 1, col 1', ras.perception_summary(crop))

    def test_prior_is_injected_into_prompt(self):
        ras = self.load()
        seen = []

        def fake_chat(url, payload, timeout):
            seen.append(payload['messages'][1]['content'])
            return reply({'content': '', 'tool_calls': [call('submit', 'def transform(g):\n    return [r[::-1] for r in g]', 's')]})
        ras.chat = fake_chat
        args = type('A', (), dict(max_turns=5, attempt_tokens=10**6, turn_tokens=100, think_tokens=0, temperature=0.7,
                                  top_p=.95, top_k=20, effort='medium', base_url='x', turn_timeout=10, snippet_seconds=5,
                                  nudge_every=3, context_tokens=10**6, model='m', max_turns_extended=80,
                                  give_up_submits=6, give_up_cells=0.3))
        prior = {'summary': '1/2 examples, 60% of cells', 'code': 'def transform(g):\n    return g', 'feedback': 'Reproduced 1 of 2'}
        record = ras.attempt(TASK, args, time.time()+60, 1, prior)
        self.assertTrue(record['verified'])
        self.assertIn('An earlier attempt on this puzzle did not succeed', seen[0])
        self.assertIn('1/2 examples, 60% of cells', seen[0])


class MultiServerTests(unittest.TestCase):
    def test_attempts_spread_over_servers(self):
        ports = []

        class Counting(FakeAgentServer):
            def do_POST(self):
                ports.append(self.server.server_port)
                super().do_POST()
        servers = [ThreadingHTTPServer(('127.0.0.1', 0), Counting) for _ in range(2)]
        for srv in servers:
            threading.Thread(target=srv.serve_forever, daemon=True).start()
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d/'c.json').write_text(json.dumps({'t1': TASK, 't2': TASK}))
            (d/'o.json').write_text(json.dumps(['t1', 't2']))
            urls = ','.join(f'http://127.0.0.1:{srv.server_port}/v1' for srv in servers)
            result = subprocess.run([sys.executable, ROOT/'scripts/run_agent_stage.py', '--challenges', d/'c.json',
                                     '--order', d/'o.json', '--deadline', str(time.time()+120), '--output', d/'r.json',
                                     '--telemetry', d/'t.jsonl', '--streams', '2', '--attempts', '1', '--model', 'm',
                                     '--min-launch-seconds', '0', '--base-url', urls],
                                    capture_output=True, text=True, timeout=120)
            for srv in servers:
                srv.shutdown()
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            out = json.loads((d/'r.json').read_text())
            self.assertTrue(out['t1']['verified'] and out['t2']['verified'])
        self.assertEqual(set(ports), {srv.server_port for srv in servers})
