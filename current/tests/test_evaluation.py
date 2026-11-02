import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from evaluate_hybrid import evaluate
from arc.hybrid import HybridConfig


class PairedEvaluationTests(unittest.TestCase):
    def test_replacing_nv_second_can_lose_a_correct_prediction(self):
        challenges = {name: {'train': [{'input': [[0]], 'output': [[1]]}], 'test': [{'input': [[0]]}]}
                      for name in ['gained', 'lost']}
        candidates = {name: [[{'grid': [[1]], 'view_nll': [.9]*8}, {'grid': [[2]], 'view_nll': [.8]*8}]]
                      for name in challenges}
        solutions = {'gained': [[[3]]], 'lost': [[[2]]]}
        final = {name: [{'attempt_1': [[1]], 'attempt_2': [[3]]}] for name in challenges}
        report = evaluate(challenges, solutions, candidates, final, HybridConfig(), bootstrap_samples=100)
        self.assertEqual(report['newly_correct_outputs'], 1)
        self.assertEqual(report['previously_correct_outputs_lost'], 1)
        self.assertEqual(report['net_correct_outputs'], 0)
        self.assertEqual(report['net_output_accuracy_delta'], 0)


if __name__ == '__main__':
    unittest.main()
