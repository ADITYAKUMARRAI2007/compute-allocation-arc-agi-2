"""Run control logic against every public test output, without loading models.

This verifies hidden-rerun routing, full coverage, fallback and exact submission
shape. Fake candidate grids are explicitly synthetic; no accuracy claim follows.
"""
import argparse
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from arc.data import read_json, safe_task, validate_challenges, write_json
from arc.hybrid import Candidate, HybridConfig, choose_queue, confidence, extract_grid, merge_answers
from arc.submission import validate_submission


def fake_nvarc(task, index, ordinal):
    if ordinal % 5 == 0:
        return []  # Simulate timeout, no beam, OOM, or a missing worker artifact.
    grid = task["test"][index]["input"]
    return [Candidate(grid, [.001 if ordinal % 3 == 0 else .5]*8)]


def exercise(challenges, config):
    validate_challenges(challenges)
    outputs = {}
    ordinal = 0
    for key, task in challenges.items():
        clean = safe_task(task)
        for i in range(len(clean["test"])):
            outputs[key, i] = fake_nvarc(clean, i, ordinal)
            ordinal += 1
    queue, states = choose_queue(outputs, config)
    selected = set(queue)
    submission, merged_count = {}, 0
    for key, task in challenges.items():
        submission[key] = []
        for i, test in enumerate(task["test"]):
            candidates = outputs[key, i]
            base = [c.grid for c in candidates[:2]]
            qwen = []
            if (key, i) in selected:
                # Include valid, malformed, unfinished reasoning and no-response
                # outcomes. None of these consults a test solution.
                n = (i+len(submission)) % 4
                text = ['```grid\n12\n34\n```', '<think>```grid\n9\n```',
                        '```grid\n12\n3\n```', ''][n]
                qwen = [extract_grid(text)]
            if not base and not any(g is not None for g in qwen):
                base = [test["input"]]
            merged = merge_answers(base, qwen)
            submission[key].append(merged)
            merged_count += 1
    validate_submission(challenges, submission)
    if merged_count != ordinal:
        raise AssertionError("Some output indices were lost")
    if any(states[k]["confident"] for k in queue):
        raise AssertionError("Confident output wrongly scheduled")
    return submission, {"tasks": len(challenges), "outputs": ordinal, "queued": len(queue),
                        "missing_nvarc": sum(s["missing"] for s in states.values()),
                        "confident_skipped": sum(s["confident"] for s in states.values())}


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument('--challenges', default=str(root/'data/raw/arc-agi_test_challenges.json'))
    parser.add_argument('--output-root', default=str(root/'artifacts'))
    args = parser.parse_args()
    output_root = Path(args.output_root)
    config = replace(HybridConfig.from_dict(read_json(root / "configs/hybrid.json")), mode="competition")
    config.validate(rerun=True, challenge_path="/hidden/arc-agi_test_challenges.json")
    rejected = []
    for mode, limit, path in [("smoke", 4, "arc-agi_test_challenges.json"),
                              ("full_validation", None, "arc-agi_evaluation_challenges.json"),
                              ("competition", 4, "arc-agi_test_challenges.json")]:
        try:
            replace(config, mode=mode).validate(rerun=True, smoke_limit=limit, challenge_path=path)
        except ValueError:
            rejected.append([mode, limit, path])
        else:
            raise AssertionError("A forbidden scoring configuration passed")
    challenges = read_json(args.challenges)
    submission, primary = exercise(challenges, config)
    write_json(output_root / "preflight_submission.json", submission)
    # Change IDs and query multiplicity to simulate unseen rerun input rather
    # than trusting that the public file's 240 IDs describe the hidden set.
    mutated = {}
    for i, (_, task) in enumerate(challenges.items()):
        clean = safe_task(task)
        if i % 7 == 0:
            clean["test"] = clean["test"] * 2
        mutated[f"unseen_{i:05d}"] = clean
    _, metamorphic = exercise(mutated, config)
    report = {"status": "passed", "models_run": False, "synthetic_backends": True,
              "public_test_shape": primary, "unseen_ids_and_changed_query_counts": metamorphic,
              "rejected_scoring_configurations": rejected,
              "does_not_verify": ["GPU model loading", "environment installation", "vLLM throughput",
                                  "accuracy", "actual Kaggle rerun integration"]}
    write_json(output_root / "hybrid_preflight.json", report)
    print(report)


if __name__ == "__main__":
    main()
