import hashlib
import json
from pathlib import Path


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(obj, separators=(",", ":")))
    temporary.replace(path)


def validate_grid(grid):
    if not isinstance(grid, list) or not 1 <= len(grid) <= 30:
        raise ValueError("Grid must have 1–30 rows")
    if not isinstance(grid[0], list) or not 1 <= len(grid[0]) <= 30:
        raise ValueError("Grid must have 1–30 columns")
    width = len(grid[0])
    for row in grid:
        if not isinstance(row, list) or len(row) != width:
            raise ValueError("Grid must be rectangular")
        if any(type(x) is not int or not 0 <= x <= 9 for x in row):
            raise ValueError("Grid cells must be integers in 0–9")


def validate_challenges(challenges):
    if not isinstance(challenges, dict) or not challenges:
        raise ValueError("Challenges must be a nonempty task dictionary")
    for task_id, task in challenges.items():
        if not isinstance(task_id, str) or set(task) != {"train", "test"}:
            raise ValueError(f"Invalid task structure: {task_id}")
        for split in ("train", "test"):
            if not isinstance(task[split], list) or not task[split]:
                raise ValueError(f"Empty {split}: {task_id}")
            for pair in task[split]:
                expected = {"input", "output"} if split == "train" else {"input"}
                if set(pair) != expected:
                    raise ValueError(f"Unexpected fields in {task_id}/{split}; query outputs are forbidden")
                for grid in pair.values():
                    validate_grid(grid)


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def safe_task(task):
    # Explicit boundary: even if a caller supplied labeled test pairs, strip them.
    return {"train": [{"input": p["input"], "output": p["output"]} for p in task["train"]],
            "test": [{"input": p["input"]} for p in task["test"]]}
