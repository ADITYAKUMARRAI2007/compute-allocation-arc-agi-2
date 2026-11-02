import io
import json
import sys
import time
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from run_qwen_stage import make_payload, request_grid
from arc.hybrid import HybridConfig


class QwenClientTests(unittest.TestCase):
    def test_stream_only_extracts_final_content_not_reasoning(self):
        chunks = [
            {'choices': [{'delta': {'reasoning_content': '```grid\n9\n```'}}]},
            {'choices': [{'delta': {'content': '```grid\n12\n'}}]},
            {'choices': [{'delta': {'content': '34\n```'}, 'finish_reason': 'stop'}]},
            {'choices': [], 'usage': {'completion_tokens': 123}},
        ]
        stream = b''.join(('data: '+json.dumps(c)+'\n\n').encode() for c in chunks)+b'data: [DONE]\n\n'
        with patch('urllib.request.urlopen', return_value=io.BytesIO(stream)):
            result = request_grid('http://localhost:8000/v1', {}, time.time()+60)
        self.assertEqual(result['grid'], [[1, 2], [3, 4]])
        self.assertEqual(result['usage']['completion_tokens'], 123)
        self.assertEqual(result['reasoning_tail'], '```grid\n9\n```')

    def test_server_error_becomes_a_missing_attempt(self):
        with patch('urllib.request.urlopen', side_effect=ConnectionError('server failed')):
            result = request_grid('http://localhost:8000/v1', {}, time.time()+60)
        self.assertIsNone(result['grid'])
        self.assertIn('server failed', result['error'])

    def test_thinking_reserve_fits_inside_same_completion_cap(self):
        job = {'messages': [{'role': 'user', 'content': 'fixture'}], 'cap': 50109}
        baseline = make_payload(job, HybridConfig(), 0)
        experiment = make_payload(job, HybridConfig(), 0, 2048)
        self.assertNotIn('thinking_token_budget', baseline)
        self.assertEqual(experiment['thinking_token_budget'], 48061)
        self.assertEqual(experiment['max_tokens'], baseline['max_tokens'])
        self.assertEqual({k: v for k, v in experiment.items() if k != 'thinking_token_budget'}, baseline)

    def test_thinking_reserve_cannot_leak_into_scoring_baseline(self):
        job = {'messages': [], 'cap': 50000}
        with self.assertRaisesRegex(ValueError, 'scoring baseline'):
            make_payload(job, HybridConfig(), 0, 2048, rerun=True)
        for invalid in [-1, 50000, 50001]:
            with self.assertRaises(ValueError):
                make_payload(job, HybridConfig(), 0, invalid)


if __name__ == '__main__':
    unittest.main()
