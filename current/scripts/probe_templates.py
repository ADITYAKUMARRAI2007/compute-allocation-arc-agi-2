"""Measure idea 4 ("exhaustive cheap search before the model") on real data.

Tries common ARC templates (crops, separator splits, object selection, scaling, tiling,
symmetry completion, dihedral transforms, colour maps, and their compositions) and counts
how many tasks have a template that reproduces every demonstration, and how many of those
are right on the test outputs. Pure numpy, CPU only.
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def bg(g):
    v, c = np.unique(g, return_counts=True)
    return int(v[np.argmax(c)])


def components(g, background, diagonal=False, multicolor=False):
    h, w = g.shape
    seen = np.zeros_like(g, bool)
    steps = [(1, 0), (-1, 0), (0, 1), (0, -1)] + ([(1, 1), (1, -1), (-1, 1), (-1, -1)] if diagonal else [])
    out = []
    for r in range(h):
        for c in range(w):
            if seen[r, c] or g[r, c] == background:
                continue
            col, stack, cells = g[r, c], [(r, c)], []
            seen[r, c] = True
            while stack:
                y, x = stack.pop()
                cells.append((y, x))
                for dy, dx in steps:
                    ny, nx = y+dy, x+dx
                    if 0 <= ny < h and 0 <= nx < w and not seen[ny, nx] and g[ny, nx] != background \
                            and (multicolor or g[ny, nx] == col):
                        seen[ny, nx] = True
                        stack.append((ny, nx))
            ys, xs = zip(*cells)
            out.append({'cells': cells, 'box': (min(ys), min(xs), max(ys)+1, max(xs)+1), 'size': len(cells),
                        'colors': sorted({int(g[p]) for p in cells})})
    return out


def crop_box(g, box):
    y0, x0, y1, x1 = box
    return g[y0:y1, x0:x1]


def split_lines(g):
    """Split by full rows/cols of one uniform colour that differs from at least some cells."""
    h, w = g.shape
    rows = [r for r in range(h) if len(set(g[r])) == 1]
    cols = [c for c in range(w) if len(set(g[:, c])) == 1]
    def segs(idx, n):
        cuts, start = [], 0
        for i in idx + [n]:
            if i > start:
                cuts.append((start, i))
            start = i+1
        return cuts
    rs, cs = segs(rows, h), segs(cols, w)
    parts = [g[a:b, c:d] for a, b in rs for c, d in cs]
    return [p for p in parts if p.size] if len(parts) > 1 else []


def selectors(items, key_fns):
    for name, fn in key_fns:
        try:
            vals = [fn(x) for x in items]
        except Exception:
            continue
        for pick, choose in (('max', max), ('min', min)):
            best = choose(vals)
            if vals.count(best) == 1:
                yield f'{name}_{pick}', items[vals.index(best)]
        # odd one out: the unique value when all others share one value
        counts = {}
        for v in vals:
            counts[repr(v)] = counts.get(repr(v), 0)+1
        uniq = [i for i, v in enumerate(vals) if counts[repr(v)] == 1]
        if len(uniq) == 1 and len(vals) >= 3:
            yield f'{name}_odd', items[uniq[0]]


def unary_candidates(g):
    """Yield (name, output grid) for many cheap whole-grid templates."""
    b = bg(g)
    for k in range(4):
        yield f'rot{k}', np.rot90(g, k)
        yield f'rot{k}_flip', np.fliplr(np.rot90(g, k))
    for f in (2, 3, 4):
        yield f'scale{f}', np.kron(g, np.ones((f, f), int))
    for a, c in itertools.product((1, 2, 3), (1, 2, 3)):
        if a*c > 1:
            yield f'tile{a}x{c}', np.tile(g, (a, c))
    yield 'mirror_h', np.hstack([g, np.fliplr(g)])
    yield 'mirror_v', np.vstack([g, np.flipud(g)])
    yield 'mirror_4', np.vstack([np.hstack([g, np.fliplr(g)]), np.flipud(np.hstack([g, np.fliplr(g)]))])
    # symmetry completion: fill background cells from their mirror image
    for name, fn in (('symh', np.fliplr), ('symv', np.flipud), ('symt', lambda x: x.T if x.shape[0] == x.shape[1] else None)):
        m = fn(g)
        if m is not None and m.shape == g.shape:
            out = g.copy()
            out[out == b] = m[out == b]
            yield f'complete_{name}', out
    nb = np.argwhere(g != b)
    if len(nb):
        y0, x0 = nb.min(0); y1, x1 = nb.max(0)+1
        yield 'crop_nonbg', g[y0:y1, x0:x1]
    for diag, multi in itertools.product((False, True), (False, True)):
        objs = components(g, b, diag, multi)
        if not objs:
            continue
        keys = [('size', lambda o: o['size']), ('area', lambda o: (o['box'][2]-o['box'][0])*(o['box'][3]-o['box'][1])),
                ('ncolors', lambda o: len(o['colors'])), ('top', lambda o: o['box'][0]), ('left', lambda o: o['box'][1]),
                ('color', lambda o: o['colors'][0]),
                ('shape', lambda o: tuple(sorted((y-o['box'][0], x-o['box'][1]) for y, x in o['cells'])))]
        for name, o in selectors(objs, keys):
            yield f'obj{int(diag)}{int(multi)}_{name}', crop_box(g, o['box'])
    parts = split_lines(g)
    if parts:
        pk = [('ncells', lambda p: int((p != bg(p)).sum())), ('ncolors', lambda p: len(set(p.flatten()))),
              ('content', lambda p: p.tobytes() + bytes(p.shape))]
        for name, p in selectors(parts, pk):
            yield f'split_{name}', p
        same = [p for p in parts if p.shape == parts[0].shape]
        if len(same) == len(parts) and len(parts) >= 2:
            stack = np.stack(parts)
            for op in ('or', 'and', 'xor'):
                masks = stack != bg(stack)
                m = masks.any(0) if op == 'or' else masks.all(0) if op == 'and' else (masks.sum(0) == 1)
                yield f'overlay_{op}', np.where(m, 1, 0)


def colour_map(pairs):
    """A consistent cell-wise colour mapping from predicted to expected outputs, or None."""
    mapping = {}
    for p, e in pairs:
        if p.shape != e.shape:
            return None
        for a, b in zip(p.flatten(), e.flatten()):
            if mapping.setdefault(int(a), int(b)) != int(b):
                return None
    return mapping


def solve(task):
    trains = [(np.array(p['input']), np.array(p['output'])) for p in task['train']]
    tests = [np.array(p['input']) for p in task['test']]
    names = None
    per_demo = []
    for a, _ in trains:
        cands = {}
        for n, o in unary_candidates(a):
            cands.setdefault(n, o)
        per_demo.append(cands)
        names = set(cands) if names is None else names & set(cands)
    hits = []
    for n in sorted(names or []):
        pairs = [(per_demo[i][n], trains[i][1]) for i in range(len(trains))]
        if all(p.shape == e.shape and (p == e).all() for p, e in pairs):
            hits.append((n, None))
            continue
        cmap = colour_map(pairs)
        if cmap and len(cmap) > 0:
            hits.append((n, cmap))
    preds = []
    for n, cmap in hits[:2]:
        outs = []
        for t in tests:
            cand = dict(unary_candidates(t)).get(n)
            if cand is None:
                outs = None
                break
            if cmap:
                if any(int(v) not in cmap for v in cand.flatten()):
                    outs = None
                    break
                cand = np.vectorize(lambda v: cmap[int(v)])(cand)
            outs.append(cand.tolist())
        if outs is not None:
            preds.append((n, outs))
    return hits, preds


def main():
    split = sys.argv[1] if len(sys.argv) > 1 else 'evaluation'
    ch = json.loads((ROOT/f'data/raw/arc-agi_{split}_challenges.json').read_text())
    so = json.loads((ROOT/f'data/raw/arc-agi_{split}_solutions.json').read_text())
    fit = correct = outputs = correct_outputs = 0
    rows = []
    for tid, task in ch.items():
        hits, preds = solve(task)
        outputs += len(task['test'])
        if hits:
            fit += 1
        best = 0
        for name, outs in preds:
            got = sum(o == s for o, s in zip(outs, so[tid]))
            best = max(best, got)
        if best:
            correct += 1
            correct_outputs += best
            rows.append((tid, preds[0][0]))
        elif hits:
            rows.append((tid, 'FIT-BUT-WRONG ' + hits[0][0]))
    print(json.dumps({'split': split, 'tasks': len(ch), 'tasks_with_template_fitting_all_demos': fit,
                      'tasks_template_correct_on_test': correct, 'test_outputs_correct': correct_outputs,
                      'total_test_outputs': outputs, 'output_accuracy_pct': round(100*correct_outputs/outputs, 2)}, indent=1))
    for r in rows[:40]:
        print(r)


if __name__ == '__main__':
    main()
