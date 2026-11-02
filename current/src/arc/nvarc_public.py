"""Read the public NVARC solver's bz2 outputs without importing its ML stack.

Each file is named "<task>_<test index>.<augmentation>" and holds a list of
{"beam_score", "score_aug", "solution"} dicts. Ranking reproduces upstream
score_full_probmul_3, the selection used by the public 33.89 notebook.
"""
import bz2
import math
import pickle
from pathlib import Path


def _key(solution):
    return tuple(tuple(int(x) for x in row) for row in solution)


def probmul_3(guesses, baseline=3):
    inf_score = sum(baseline-g['beam_score'] for g in guesses)
    aug_score = sum(sum(baseline-s for s in g['score_aug']) for g in guesses)/len(guesses)
    return inf_score+aug_score


def load_candidates(challenges, directory):
    """{task: [[{grid, score, mean_aug_nll, count}, ...] per test input]} best first."""
    grouped = {}
    errors = []
    for path in sorted(Path(directory).glob('*')):
        base = path.name.split('.')[0]
        task_id, _, index = base.rpartition('_')
        if task_id not in challenges or not index.isdigit():
            continue
        try:
            with bz2.BZ2File(path) as f:
                rows = pickle.load(f)
        except Exception as error:  # A worker can die mid-write at the deadline.
            errors.append(f'{path.name}: {error}')
            continue
        bucket = grouped.setdefault((task_id, int(index)), {})
        for row in rows:
            key = _key(row['solution'])
            bucket.setdefault(key, []).append(row)
    result = {}
    for task_id, task in challenges.items():
        result[task_id] = []
        for index in range(len(task['test'])):
            bucket = grouped.get((task_id, index), {})
            ranked = []
            for key, guesses in bucket.items():
                aug = [s for g in guesses for s in g['score_aug']]
                # Per-view sequence NLL (mean over the guesses that found this grid), for view voting.
                width = min((len(g['score_aug']) for g in guesses), default=0)
                view_nll = [float(sum(g['score_aug'][v] for g in guesses)/len(guesses)) for v in range(width)]
                ranked.append({'grid': [list(row) for row in key], 'score': float(probmul_3(guesses)),
                               'mean_aug_nll': float(sum(aug)/len(aug)) if aug else math.inf,
                               'count': len(guesses), 'view_nll': view_nll})
            ranked.sort(key=lambda c: -c['score'])
            result[task_id].append(ranked)
    return result, errors


def uncertainty(candidates):
    """Higher means Qwen should look at this task sooner (missing = most urgent)."""
    worst = 0.
    for ranked in candidates:
        if not ranked:
            return math.inf
        worst = max(worst, ranked[0]['mean_aug_nll'])
    return worst


def output_confidence(ranked, loss_threshold=.05, vote_threshold=.5):
    """The Oct-23 design's rule: NVARC #1 is confident when its mean sequence NLL across views is below
    loss_threshold and it has the lowest NLL in at least vote_threshold of the views (ties split)."""
    if not ranked:
        return {'confident': False, 'missing': True, 'loss': None, 'vote': 0.}
    views = min(len(c.get('view_nll') or []) for c in ranked)
    votes = 0.
    for v in range(views):
        losses = [c['view_nll'][v] for c in ranked]
        lowest = min(losses)
        winners = [i for i, x in enumerate(losses) if abs(x-lowest) <= 1e-12]
        votes += (1/len(winners)) if 0 in winners else 0.
    vote = votes/views if views else 0.
    loss = ranked[0]['mean_aug_nll']
    return {'confident': loss < loss_threshold and vote >= vote_threshold, 'missing': False, 'loss': loss, 'vote': vote}


def qwen_queue(candidates, fraction=.7, loss_threshold=.05, vote_threshold=.5):
    """[(task, test index)]: every output NVARC missed, then the least-confident `fraction` of all outputs
    (confident ones never), worst first. Returns (queue, states)."""
    states = {(t, i): output_confidence(r, loss_threshold, vote_threshold)
              for t, lists in candidates.items() for i, r in enumerate(lists)}
    missing = sorted(k for k, s in states.items() if s['missing'])
    doubtful = [k for k, s in states.items() if not s['missing'] and not s['confident']]
    doubtful.sort(key=lambda k: (-states[k]['loss'], states[k]['vote'], k))
    return missing + doubtful[:math.ceil(fraction*len(states))], states
