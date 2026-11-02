import random
import tempfile
import unittest
import json
from pathlib import Path

from arc.nvarc.views import (EXPECTED_IDS, INITIAL_ROW_STATE, MAX_OUTPUT_TOKENS, RowValidator, TokenMap, View,
                             collect, prompt, rank_candidates, scoring_views, training_sample)

GRID = [[1, 2, 3], [4, 5, 6]]
TASK = {'train': [{'input': [[1, 0], [0, 2]], 'output': [[2, 0], [0, 1]]},
                  {'input': [[3, 3, 0]], 'output': [[0, 3, 3]]},
                  {'input': [[5]], 'output': [[6]]}],
        'test': [{'input': [[7, 0], [0, 8]]}]}


class Views(unittest.TestCase):
    def test_every_view_inverts(self):
        rng = random.Random(0)
        for tid in range(8):
            perm = list(range(10)); rng.shuffle(perm)
            view = View(tid, perm)
            self.assertEqual(view.invert(view.apply(GRID)), GRID)

    def test_scoring_views_fixed_per_task(self):
        a, b = scoring_views('abc'), scoring_views('abc')
        self.assertEqual([v.as_dict() for v in a], [v.as_dict() for v in b])
        self.assertEqual(sorted(v.tid for v in a), list(range(8)))
        self.assertEqual(a[0].perm, list(range(10)))
        self.assertTrue(all(v.perm[0] == 0 for v in a))

    def test_turn_layout_matches_nvarc_template(self):
        t = TokenMap()
        # <|im_start|>user\n12\n34<|im_end|>
        self.assertEqual(t.turn('user', [[1, 2], [3, 4]]), [14, 11, 10, 1, 2, 10, 3, 4, 15])
        self.assertEqual(t.assistant_prefix(), [14, 12, 10])
        self.assertEqual(t.decode(t.grid(GRID)), GRID)
        self.assertIsNone(t.decode([1, 10, 1, 2]))

    def test_prompt_ends_with_assistant_header_and_drops_leading_demos(self):
        t = TokenMap()
        ids, kept = prompt(t, TASK, 0, View(0, range(10)), 10_000)
        self.assertEqual(kept, 3)
        self.assertEqual(ids[-3:], [14, 12, 10])
        short, kept = prompt(t, TASK, 0, View(0, range(10)), 40)
        self.assertLess(kept, 3)
        self.assertEqual(short[-3:], [14, 12, 10])

    def test_training_mask_covers_later_replies_only(self):
        t = TokenMap()
        ids, mask = training_sample(t, TASK, random.Random(1), 10_000)
        self.assertEqual(len(ids), len(mask))
        targets = [tok for tok, m in zip(ids, mask) if m]
        # Two later replies, each grid plus <|im_end|>; never the role header.
        self.assertEqual(targets.count(15), 2)
        self.assertNotIn(14, targets)
        self.assertNotIn(12, targets)

    def test_row_validator_enforces_rectangles(self):
        t = TokenMap(); v = RowValidator(t)
        s = INITIAL_ROW_STATE
        for tok in [1, 2, 10]:
            self.assertTrue(v.allowed(s, tok)); s = v.step(s, tok)
        self.assertFalse(v.allowed(s, 10))
        self.assertFalse(v.allowed(s, 15))
        s = v.step(s, 3)
        self.assertFalse(v.allowed(s, 15))
        s = v.step(s, 4)
        self.assertFalse(v.allowed(s, 5))
        self.assertTrue(v.allowed(s, 15))
        self.assertEqual(MAX_OUTPUT_TOKENS, 930)

    def test_token_map_rejects_duplicates(self):
        ids = dict(EXPECTED_IDS); ids['user'] = ids['assistant']
        with self.assertRaises(ValueError):
            TokenMap(ids)

    def test_collect_ranks_and_reports_bad_files(self):
        challenges = {'a': TASK, 'b': TASK}
        with tempfile.TemporaryDirectory() as d:
            rows = [{'grid': [[1]], 'view_nll': [3.]*8, 'discoveries': 1},
                    {'grid': [[2]], 'view_nll': [.1]*8, 'discoveries': 3}]
            Path(d, 'a.json').write_text(json.dumps({'task': 'a', 'outputs': [rows]}))
            Path(d, 'b.json').write_text(json.dumps({'task': 'b', 'outputs': [[{'grid': [[1]], 'view_nll': [1.]*7, 'discoveries': 1}]]}))
            Path(d, 'b.partial').write_text('{')
            result, errors = collect(challenges, d)
        self.assertEqual(result['a'][0][0]['grid'], [[2]])
        self.assertEqual(result['b'], [[]])
        self.assertEqual(len(errors), 1)
        self.assertEqual(rank_candidates(rows)[0]['discoveries'], 3)


if __name__ == '__main__':
    unittest.main()
