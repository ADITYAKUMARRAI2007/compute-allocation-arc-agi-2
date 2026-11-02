"""Token layout, augmentation views and candidate collection (CPU only).

The checkpoint was trained on chat turns rendered by NVARC's 16-token template:
``<|im_start|>{role}\\n{grid}<|im_end|>`` with no separator between turns, and
grids written as digit rows joined by newlines without a trailing newline.
"""
import json
import math
import random
import zlib
from pathlib import Path

import numpy as np

from ..data import validate_grid

SYMBOLS = [str(d) for d in range(10)] + ['\n', 'user', 'assistant', '<|endoftext|>', '<|im_start|>', '<|im_end|>']
# Byte-level BPE spells "\n" as "Ċ" in the vocabulary.
VOCAB_SPELLING = {'\n': 'Ċ'}
EXPECTED_IDS = {symbol: index for index, symbol in enumerate(SYMBOLS)}


class TokenMap:
    def __init__(self, ids=None):
        ids = dict(EXPECTED_IDS if ids is None else ids)
        if sorted(ids) != sorted(SYMBOLS) or len(set(ids.values())) != len(SYMBOLS):
            raise ValueError('Token map must assign distinct ids to all 16 symbols')
        self.ids = ids
        self.digit = [ids[str(d)] for d in range(10)]
        self.newline, self.user, self.assistant = ids['\n'], ids['user'], ids['assistant']
        self.start, self.end = ids['<|im_start|>'], ids['<|im_end|>']
        self.digit_value = {token: d for d, token in enumerate(self.digit)}

    @classmethod
    def from_tokenizer(cls, tokenizer):
        ids = {}
        for symbol in SYMBOLS:
            token_id = tokenizer.convert_tokens_to_ids(VOCAB_SPELLING.get(symbol, symbol))
            if token_id is None or token_id == getattr(tokenizer, 'unk_token_id', -1):
                raise ValueError(f'Checkpoint tokenizer lacks {symbol!r}')
            ids[symbol] = int(token_id)
        return cls(ids)

    def grid(self, grid):
        tokens = []
        for r, row in enumerate(grid):
            if r:
                tokens.append(self.newline)
            tokens.extend(self.digit[int(x)] for x in row)
        return tokens

    def turn(self, role, grid):
        return [self.start, self.user if role == 'user' else self.assistant, self.newline, *self.grid(grid), self.end]

    def assistant_prefix(self):
        return [self.start, self.assistant, self.newline]

    def decode(self, tokens):
        """Grid tokens (without <|im_end|>) to a rectangular grid, or None."""
        rows, row = [], []
        for token in tokens:
            if token == self.newline:
                rows.append(row)
                row = []
            elif token in self.digit_value:
                row.append(self.digit_value[token])
            else:
                return None
        rows.append(row)
        if not 1 <= len(rows) <= 30 or not 1 <= len(rows[0]) <= 30 or any(len(r) != len(rows[0]) for r in rows):
            return None
        return rows


def dihedral(grid, tid):
    a = np.asarray(grid)
    if tid == 0:
        return a
    if tid in (1, 2, 3):
        return np.rot90(a, k=tid)
    if tid == 4:
        return np.fliplr(a)
    if tid == 5:
        return np.flipud(a)
    if tid == 6:
        return a.T
    if tid == 7:
        return np.fliplr(np.rot90(a, k=1))
    raise ValueError(f'Invalid dihedral id: {tid}')


INVERSE_DIHEDRAL = {0: 0, 1: 3, 2: 2, 3: 1, 4: 4, 5: 5, 6: 6, 7: 7}


class View:
    """A dihedral transform followed by a colour permutation (new = perm[old])."""

    def __init__(self, tid, perm):
        perm = [int(x) for x in perm]
        if sorted(perm) != list(range(10)):
            raise ValueError('Colour map must be a permutation of 0–9')
        self.tid, self.perm = int(tid), perm
        self._forward = np.array(perm)
        self._inverse = np.argsort(self._forward)

    def apply(self, grid):
        return self._forward[dihedral(grid, self.tid)].tolist()

    def invert(self, grid):
        return dihedral(self._inverse[np.asarray(grid)], INVERSE_DIHEDRAL[self.tid]).tolist()

    def as_dict(self):
        return {'tid': self.tid, 'perm': self.perm}


def task_seed(key, salt=''):
    return zlib.crc32(f'{key}:{salt}'.encode())


def random_perm(rng, keep_background=True):
    colours = list(range(1, 10)) if keep_background else list(range(10))
    rng.shuffle(colours)
    return [0] + colours if keep_background else colours


def scoring_views(key, keep_background=True):
    """Eight fixed views per task: every dihedral once, view 0 the identity."""
    rng = random.Random(task_seed(key, 'views'))
    views = [View(0, list(range(10)))]
    for tid in range(1, 8):
        views.append(View(tid, random_perm(rng, keep_background)))
    return views


def pair_tokens(tokens, pairs, view):
    out = []
    for pair in pairs:
        out += tokens.turn('user', view.apply(pair['input']))
        out += tokens.turn('assistant', view.apply(pair['output']))
    return out


def prompt(tokens, task, test_index, view, max_tokens):
    """Demonstrations + test input under a view, dropping leading demos to fit."""
    pairs = list(task['train'])
    query = tokens.turn('user', view.apply(task['test'][test_index]['input'])) + tokens.assistant_prefix()
    while True:
        ids = pair_tokens(tokens, pairs, view) + query
        if len(ids) <= max_tokens or len(pairs) <= 1:
            return ids, len(pairs)
        pairs = pairs[1:]


def training_sample(tokens, task, rng, max_tokens, keep_background=True):
    """One augmented, shuffled copy of the demonstrations with an output-token mask.

    Every assistant turn is a target except the first, which has no context.
    """
    pairs = list(task['train'])
    rng.shuffle(pairs)
    view = View(rng.randrange(8), random_perm(rng, keep_background))
    while True:
        ids, labels = [], []
        for i, pair in enumerate(pairs):
            user = tokens.turn('user', view.apply(pair['input']))
            reply = tokens.turn('assistant', view.apply(pair['output']))
            head = tokens.assistant_prefix()
            ids += user + reply
            labels += [False]*(len(user)+len(head)) + [i > 0]*(len(reply)-len(head))
        if len(ids) <= max_tokens or len(pairs) <= 2:
            return ids, labels
        pairs = pairs[:-1]


# 30 rows of 30 digits, 29 newlines and <|im_end|>.
MAX_OUTPUT_TOKENS = 30*30 + 29 + 1


class RowValidator:
    """Incremental rectangularity check used to prune DFS branches."""

    def __init__(self, tokens):
        self.t = tokens

    def allowed(self, state, token):
        width, rows, col = state
        if token in self.t.digit_value:
            limit = width if width is not None else 30
            return col < limit
        if token == self.t.newline:
            if col == 0 or (width is not None and col != width):
                return False
            return rows + 1 < 30
        if token == self.t.end:
            return col > 0 and (width is None or col == width)
        return False

    def step(self, state, token):
        width, rows, col = state
        if token == self.t.newline:
            return (col if width is None else width, rows+1, 0)
        return (width, rows, col+1)


INITIAL_ROW_STATE = (None, 0, 0)


def rank_candidates(rows):
    """NVARC aggregate: discoveries plus mean log-probability across the 8 views."""
    return sorted(rows, key=lambda c: -(c['discoveries'] - math.fsum(c['view_nll'])/len(c['view_nll'])))


def collect(challenges, directory):
    """Assemble per-task worker files into {task: [[candidate, ...] per test output]}."""
    results = {key: [[] for _ in task['test']] for key, task in challenges.items()}
    errors = []
    for path in sorted(Path(directory).glob('*.json')):
        try:
            record = json.loads(path.read_text())
            key = record['task']
            if key not in challenges or len(record['outputs']) != len(challenges[key]['test']):
                raise ValueError('Result does not match this run')
            for index, rows in enumerate(record['outputs']):
                clean = []
                for row in rows:
                    losses = [float(x) for x in row['view_nll']]
                    if len(losses) != 8 or any(not math.isfinite(x) or x < 0 for x in losses):
                        raise ValueError('Expected 8 finite nonnegative view NLLs')
                    validate_grid(row['grid'])
                    clean.append({'grid': row['grid'], 'view_nll': losses, 'discoveries': int(row['discoveries'])})
                results[key][index] = rank_candidates(clean)
        except Exception as error:
            errors.append({'file': path.name, 'error': f'{type(error).__name__}: {error}'})
    return results, errors
