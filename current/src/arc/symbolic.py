"""Small complementary program search; no task IDs, labels or memorized answers.

Every candidate must fit all demonstration pairs exactly. This is a diagnostic
baseline and candidate source, not a claim of competitive ARC-AGI-2 performance.
"""
from collections import Counter
from dataclasses import dataclass
from functools import partial


def immutable(grid):
    return tuple(tuple(row) for row in grid)


def transpose(grid):
    return [list(row) for row in zip(*grid)]


def transform(grid, rotation=0, mirror=False):
    g = [list(row) for row in grid]
    for _ in range(rotation):
        g = [list(row) for row in zip(*g[::-1])]
    return [row[::-1] for row in g] if mirror else g


def background(grid):
    counts = Counter(x for row in grid for x in row)
    return max(counts, key=lambda c: (counts[c], -c))


def crop(grid, color=None, exclude=True):
    color = background(grid) if color is None else color
    cells = [(r, c) for r, row in enumerate(grid) for c, x in enumerate(row)
             if (x != color if exclude else x == color)]
    if not cells:
        raise ValueError("Empty crop")
    rr, cc = zip(*cells)
    return [row[min(cc):max(cc)+1] for row in grid[min(rr):max(rr)+1]]


def components(grid, diagonal=False, monochrome=False):
    h, w = len(grid), len(grid[0])
    bg = background(grid)
    unseen = {(r, c) for r in range(h) for c in range(w) if grid[r][c] != bg}
    objects = []
    moves = [(r, c) for r in (-1, 0, 1) for c in (-1, 0, 1)
             if (r or c) and (diagonal or abs(r)+abs(c) == 1)]
    while unseen:
        start = min(unseen)
        unseen.remove(start)
        cells, queue = {start}, [start]
        while queue:
            r, c = queue.pop()
            for dr, dc in moves:
                p = (r+dr, c+dc)
                if p in unseen and (not monochrome or grid[p[0]][p[1]] == grid[r][c]):
                    unseen.remove(p)
                    cells.add(p)
                    queue.append(p)
        objects.append(cells)
    return objects


def object_crop(grid, largest=True, diagonal=False, monochrome=False):
    objects = components(grid, diagonal, monochrome)
    if not objects:
        raise ValueError("No objects")
    obj = sorted(objects, key=lambda o: (-len(o) if largest else len(o), min(o)))[0]
    rr, cc = zip(*obj)
    bg = background(grid)
    return [[grid[r][c] if (r, c) in obj else bg for c in range(min(cc), max(cc)+1)]
            for r in range(min(rr), max(rr)+1)]


def compress(grid):
    rows = [row for i, row in enumerate(grid) if i == 0 or row != grid[i-1]]
    cols = [list(col) for col in zip(*rows)]
    cols = [col for i, col in enumerate(cols) if i == 0 or col != cols[i-1]]
    return transpose(cols)


def resize(grid, factor, tiled=False):
    if len(grid)*factor > 30 or len(grid[0])*factor > 30:
        raise ValueError("Too large")
    if tiled:
        return [row * factor for row in grid] * factor
    return [[x for x in row for _ in range(factor)] for row in grid for _ in range(factor)]


def gravity(grid, rotation=0):
    g = transform(grid, rotation)
    bg = background(g)
    cols = []
    for col in zip(*g):
        non_bg = [c for c in col if c != bg]
        cols.append([bg]*(len(col)-len(non_bg)) + non_bg)
    return transform(transpose(cols), (-rotation) % 4)


def fill_holes(grid, color):
    h, w, bg = len(grid), len(grid[0]), background(grid)
    outside = {(r, c) for r in range(h) for c in range(w)
               if grid[r][c] == bg and (r in (0, h-1) or c in (0, w-1))}
    queue = list(outside)
    while queue:
        r, c = queue.pop()
        for dr, dc in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
            p = (r+dr, c+dc)
            if 0 <= p[0] < h and 0 <= p[1] < w and p not in outside and grid[p[0]][p[1]] == bg:
                outside.add(p)
                queue.append(p)
    return [[color if x == bg and (r, c) not in outside else x
             for c, x in enumerate(row)] for r, row in enumerate(grid)]


@dataclass
class Program:
    name: str
    operation: object
    complexity: float
    colors: dict

    def __call__(self, grid):
        return [[self.colors.get(x, x) for x in row] for row in self.operation(grid)]


def operations():
    yield "identity", lambda g: [row[:] for row in g], 0.0
    for r in range(4):
        for mirror in (False, True):
            if r or mirror:
                yield f"d4({r},{mirror})", partial(transform, rotation=r, mirror=mirror), 1.0
    yield "crop-background", crop, 1.5
    yield "compress", compress, 2.0
    for color in range(10):
        for exclude in (True, False):
            yield f"crop({color},{exclude})", partial(crop, color=color, exclude=exclude), 2.0
        yield f"fill-holes({color})", partial(fill_holes, color=color), 2.5
    for largest in (True, False):
        for diagonal in (True, False):
            for mono in (True, False):
                yield f"object({largest},{diagonal},{mono})", partial(object_crop, largest=largest, diagonal=diagonal, monochrome=mono), 2.5
    for n in (2, 3, 4):
        for tiled in (True, False):
            yield f"resize({n},{tiled})", partial(resize, factor=n, tiled=tiled), 2.0
    for r in range(4):
        yield f"gravity({r})", partial(gravity, rotation=r), 2.5
    # Spatial compositions add coverage without an unbounded grammar search.
    for name, op in [("crop", crop), ("compress", compress)]:
        for r in range(4):
            for mirror in (False, True):
                if r or mirror:
                    def composed(g, op=op, r=r, mirror=mirror):
                        return transform(op(g), r, mirror)
                    yield f"{name}+d4({r},{mirror})", composed, 3.0


def fit_programs(train):
    programs, seen = [], set()
    for name, op, complexity in operations():
        try:
            predictions = [op(p["input"]) for p in train]
        except (ValueError, IndexError):
            continue
        mapping, fits = {}, True
        for predicted, pair in zip(predictions, train):
            target = pair["output"]
            if len(predicted) != len(target) or len(predicted[0]) != len(target[0]):
                fits = False
                break
            for row, expected in zip(predicted, target):
                for x, y in zip(row, expected):
                    if x in mapping and mapping[x] != y:
                        fits = False
                        break
                    mapping[x] = y
                if not fits:
                    break
            if not fits:
                break
        if not fits:
            continue
        # Retain different operations that agree on demonstrations: their query
        # outputs may differ. Dedup only identical operation/mapping signatures.
        changes = {x: y for x, y in mapping.items() if x != y}
        signature = (name, tuple(sorted(changes.items())))
        if signature not in seen:
            seen.add(signature)
            programs.append(Program(name, op, complexity + 0.2*len(changes), changes))
    return sorted(programs, key=lambda p: (p.complexity, p.name))


def solve(task):
    programs = fit_programs(task["train"])
    guesses, traces = [], []
    for pair in task["test"]:
        candidates, names, seen = [], [], set()
        for p in programs:
            try:
                grid = p(pair["input"])
            except (ValueError, IndexError):
                continue
            key = immutable(grid)
            if key not in seen:
                seen.add(key)
                candidates.append(grid)
                names.append(p.name)
            if len(candidates) == 2:
                break
        fitted = len(candidates)
        if not candidates:
            candidates = [[row[:] for row in pair["input"]]]
        if len(candidates) == 1:
            candidates.append([row[:] for row in candidates[0]])
        guesses.append(dict(zip(("attempt_1", "attempt_2"), candidates)))
        traces.append({"fitted_candidates": fitted, "programs": names,
                       "fallback": fitted == 0, "fitted_program_count": len(programs)})
    return guesses, traces
