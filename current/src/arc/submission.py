from .data import validate_grid


def validate_submission(challenges, submission):
    if not isinstance(submission, dict) or set(challenges) != set(submission):
        raise ValueError("Submission task IDs must match challenges exactly")
    for key, task in challenges.items():
        guesses = submission[key]
        if not isinstance(guesses, list) or len(guesses) != len(task["test"]):
            raise ValueError(f"Wrong number of test outputs: {key}")
        for index, pair in enumerate(guesses):
            if not isinstance(pair, dict) or set(pair) != {"attempt_1", "attempt_2"}:
                raise ValueError(f"Exactly two named attempts required: {key}/{index}")
            for grid in pair.values():
                validate_grid(grid)


def score_submission(challenges, solutions, submission):
    validate_submission(challenges, submission)
    if set(solutions) != set(challenges):
        raise ValueError("Solution IDs must match evaluated challenges")
    rows = []
    for key, task in challenges.items():
        answers = solutions[key]
        if len(answers) != len(task["test"]):
            raise ValueError(f"Wrong number of solutions: {key}")
        hits = []
        for expected, guesses in zip(answers, submission[key]):
            validate_grid(expected)
            hits.append(any(expected == grid for grid in guesses.values()))
        rows.append({"task_id": key, "test_outputs": len(hits), "correct": sum(hits),
                     "all_correct": all(hits), "accuracy": sum(hits) / len(hits)})
    correct = sum(r["correct"] for r in rows)
    total = sum(r["test_outputs"] for r in rows)
    return {"output_accuracy": correct / total,  # Published 2026 scoring description.
            "task_mean_accuracy": sum(r["accuracy"] for r in rows) / len(rows),
            "all_outputs_task_accuracy": sum(r["all_correct"] for r in rows) / len(rows),
            "correct_outputs": correct, "total_outputs": total, "tasks": len(rows), "per_task": rows}
