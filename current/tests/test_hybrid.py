import unittest
from dataclasses import replace

from arc.data import safe_task
from arc.hybrid import (Candidate, HybridConfig, build_prompt, cache_admits, choose_queue, confidence,
                        extract_grid, may_launch, merge_answers, token_cap)
from arc.submission import score_submission, validate_submission


class SubmissionTests(unittest.TestCase):
    def setUp(self):
        self.challenges = {"a": {"train": [{"input": [[0]], "output": [[1]]}],
                                  "test": [{"input": [[2]]}, {"input": [[3]]}]},
                           "b": {"train": [{"input": [[0]], "output": [[1]]}], "test": [{"input": [[4]]}]}}
        self.solutions = {"a": [[[1]], [[2]]], "b": [[[3]]]}
        self.submission = {"a": [{"attempt_1": [[0]], "attempt_2": [[1]]},
                                   {"attempt_1": [[0]], "attempt_2": [[0]]}],
                           "b": [{"attempt_1": [[3]], "attempt_2": [[3]]}]}

    def test_multi_output_order_and_both_metrics(self):
        score = score_submission(self.challenges, self.solutions, self.submission)
        self.assertAlmostEqual(score["output_accuracy"], 2/3)
        self.assertEqual(score["task_mean_accuracy"], .75)
        self.assertEqual(score["all_outputs_task_accuracy"], .5)
        self.submission["a"].reverse()
        self.assertAlmostEqual(score_submission(self.challenges, self.solutions, self.submission)["output_accuracy"], 1/3)

    def test_missing_ids_rejected(self):
        del self.submission["b"]
        with self.assertRaises(ValueError):
            validate_submission(self.challenges, self.submission)

    def test_invalid_cells_and_ragged_arrays_rejected(self):
        for bad in [[[True]], [[10]], [[-1]], [[1.]], [[1, 2], [3]], [], [[1]*31]]:
            self.submission["b"][0]["attempt_1"] = bad
            with self.assertRaises(ValueError):
                validate_submission(self.challenges, self.submission)


class HybridTests(unittest.TestCase):
    def setUp(self):
        self.config = HybridConfig()

    def test_grid_extraction_ignores_reasoning(self):
        text = '<think>```grid\n9\n```</think>\n```grid\n12\n34\n```'
        self.assertEqual(extract_grid(text), [[1, 2], [3, 4]])

    def test_unfinished_reasoning_rejected(self):
        self.assertIsNone(extract_grid('<think>```grid\n9\n```'))

    def test_invalid_last_grid_not_salvaged(self):
        self.assertIsNone(extract_grid('```grid\n1\n```\n```grid\n1,2\n```'))

    def test_truncated_final_grid_not_salvaged(self):
        self.assertIsNone(extract_grid('```grid\n1\n```\n```grid\n12\n34'))

    def test_malformed_answer_rejected(self):
        for text in ['[[1,2]]', '```python\nprint(1)\n```', '```grid\n12\n3\n```', '```grid\n\n```']:
            self.assertIsNone(extract_grid(text))

    def test_context_limit_counts_prompt_and_answer(self):
        cap = token_cap(100000, 20000, self.config)
        self.assertLessEqual(cap+20000+32, self.config.max_context)
        with self.assertRaises(ValueError):
            token_cap(100, self.config.max_context, self.config)

    def test_confidence_requires_loss_and_view_vote(self):
        first = Candidate([[1]], [.01]*8)
        second = Candidate([[2]], [.001]*5+[1.]*3)
        self.assertFalse(confidence([first, second], self.config)["confident"])
        second.view_nll = [.001]*4+[1.]*4
        self.assertTrue(confidence([first, second], self.config)["confident"])
        first.view_nll = [.05]*8
        self.assertFalse(confidence([first], self.config)["confident"])

    def test_duplicate_candidates_rejected_for_votes(self):
        with self.assertRaises(ValueError):
            confidence([Candidate([[1]], [.01]*8), Candidate([[1]], [.01]*8)], self.config)

    def test_eight_finite_views_required(self):
        for losses in [[.01]*7, [float('nan')]*8, [float('inf')]*8, [-.1]*8]:
            with self.assertRaises(ValueError):
                confidence([Candidate([[1]], losses)], self.config)

    def test_per_token_loss_not_silently_used(self):
        with self.assertRaises(ValueError):
            replace(self.config, confidence_loss_unit="token_nll").validate()

    def test_missing_always_queued_confident_skipped(self):
        outputs = {("a", 0): [], ("b", 0): [Candidate([[1]], [.001]*8)],
                   ("c", 0): [Candidate([[2]], [.9]*8)]}
        queue, states = choose_queue(outputs, self.config)
        self.assertIn(("a", 0), queue)
        self.assertIn(("c", 0), queue)
        self.assertNotIn(("b", 0), queue)

    def test_merge_nv_second_agreement_promoted(self):
        self.assertEqual(merge_answers([[[1]], [[2]]], [[[2]]]), {"attempt_1": [[2]], "attempt_2": [[1]]})

    def test_merge_qwen_consensus_promoted(self):
        self.assertEqual(merge_answers([[[1]], [[2]]], [[[3]], [[3]]]), {"attempt_1": [[3]], "attempt_2": [[1]]})

    def test_merge_disagreement_preserves_nv_first(self):
        self.assertEqual(merge_answers([[[1]], [[2]]], [[[3]]]), {"attempt_1": [[1]], "attempt_2": [[3]]})

    def test_merge_missing_and_invalid_qwen(self):
        self.assertEqual(merge_answers([[[1]], [[2]]], [None]), {"attempt_1": [[1]], "attempt_2": [[2]]})
        self.assertEqual(merge_answers([], [[[3]]]), {"attempt_1": [[3]], "attempt_2": [[3]]})

    def test_scoring_rerun_rejects_smoke_and_validation(self):
        for mode in ("smoke", "full_validation"):
            with self.assertRaises(ValueError):
                replace(self.config, mode=mode).validate(rerun=True)
        c = replace(self.config, mode="competition")
        with self.assertRaises(ValueError):
            c.validate(rerun=True, smoke_limit=4)
        with self.assertRaises(ValueError):
            c.validate(rerun=True, challenge_path="arc-agi_evaluation_challenges.json")
        c.validate(rerun=True, challenge_path="/hidden/arc-agi_test_challenges.json")

    def test_long_jobs_rejected_even_after_static_cutoff(self):
        self.assertFalse(may_launch(6000, 96000, 0, self.config))
        self.assertFalse(may_launch(5000, 20000, 0, self.config))
        self.assertTrue(may_launch(6000, 55000, 0, self.config))
        self.assertFalse(may_launch(1000, 20000, 1, self.config))
        self.assertFalse(may_launch(10000, 20000, 5, self.config))

    def test_admission_requires_one_complete_bound_not_added_credits(self):
        # Twelve long requests fit the measured full-context bound even though
        # the generic token-count bound is much more conservative.
        self.assertTrue(cache_admits(11*55000, 11, 55000, 342921, 12))
        self.assertFalse(cache_admits(12*55000, 12, 8192, 342921, 12))
        # Short requests may exceed twelve only when the token bound itself
        # covers every active request; TP pools and bounds are never added.
        self.assertTrue(cache_admits(23*8192, 23, 8192, 342921, 12))
        self.assertFalse(cache_admits(342000, 12, 8192, 342921, 12))

    def test_no_query_labels_in_qwen_prompt(self):
        task = {"train": [{"input": [[1]], "output": [[2]]}],
                "test": [{"input": [[3]], "output": [[9, 8, 7, 6]]}]}
        clean = safe_task(task)
        self.assertEqual(set(clean["test"][0]), {"input"})
        self.assertNotIn("9876", build_prompt(task, 0))


if __name__ == "__main__":
    unittest.main()
