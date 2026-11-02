"""Validate all official files and record hashes, composition and split overlap."""
import hashlib
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from arc.data import fingerprint, read_json, validate_challenges, validate_grid, write_json
from arc.submission import validate_submission


def main():
    root = Path(__file__).resolve().parents[1]
    raw = root / "data/raw"
    report = {"files": {}, "splits": {}}
    datasets = {}
    for path in sorted(raw.glob("*.json")):
        obj = read_json(path)
        report["files"][path.name] = {"bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "tasks": len(obj)}
    for split in ("training", "evaluation", "test"):
        challenges = read_json(raw / f"arc-agi_{split}_challenges.json")
        validate_challenges(challenges)
        datasets[split] = challenges
        rows = {"tasks": len(challenges), "test_outputs": sum(len(t["test"]) for t in challenges.values()),
                "demonstrations": sum(len(t["train"]) for t in challenges.values()),
                "multi_test_tasks": sum(len(t["test"]) > 1 for t in challenges.values()),
                "test_count_distribution": dict(Counter(len(t["test"]) for t in challenges.values()))}
        solutions_path = raw / f"arc-agi_{split}_solutions.json"
        if solutions_path.exists():
            solutions = read_json(solutions_path)
            if set(solutions) != set(challenges):
                raise ValueError(f"Solutions IDs differ in {split}")
            for key, task in challenges.items():
                if len(solutions[key]) != len(task["test"]):
                    raise ValueError(f"Solutions length differs: {split}/{key}")
                for grid in solutions[key]:
                    validate_grid(grid)
        report["splits"][split] = rows
    report["overlap"] = {}
    for a, b in [("training", "evaluation"), ("training", "test"), ("evaluation", "test")]:
        aa, bb = datasets[a], datasets[b]
        hashes = {fingerprint(t) for t in aa.values()}
        report["overlap"][f"{a}_vs_{b}"] = {"shared_ids": len(set(aa) & set(bb)),
                "exact_challenge_duplicates": sum(fingerprint(t) in hashes for t in bb.values())}
    validate_submission(datasets["test"], read_json(raw / "sample_submission.json"))
    # Task-level split: query grids of a task cannot cross train/dev/lockbox.
    # This split is appropriate for our new training, not evidence that external
    # pretrained checkpoints have never seen these tasks.
    ids = sorted(datasets["training"], key=lambda k: hashlib.sha256(("arc-dev-v1:"+k).encode()).hexdigest())
    write_json(root / "artifacts/development_split.json", {"seed": "arc-dev-v1", "train": ids[200:],
               "development": ids[:100], "lockbox": ids[100:200],
               "external_checkpoint_contamination": "unknown; audit before reporting generalization"})
    write_json(root / "artifacts/data_audit.json", report)
    print(report["splits"])
    print("Overlap:", report["overlap"])


if __name__ == "__main__":
    main()
