import argparse
import time

from .data import read_json, safe_task, validate_challenges, write_json
from .submission import score_submission, validate_submission
from .symbolic import solve


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    predict = commands.add_parser("predict")
    predict.add_argument("--challenges", required=True)
    predict.add_argument("--output", default="submission.json")
    predict.add_argument("--trace")
    validate = commands.add_parser("validate")
    validate.add_argument("--challenges", required=True)
    validate.add_argument("--submission", required=True)
    score = commands.add_parser("score")
    score.add_argument("--challenges", required=True)
    score.add_argument("--solutions", required=True)
    score.add_argument("--submission", required=True)
    score.add_argument("--report", required=True)
    args = parser.parse_args()
    challenges = read_json(args.challenges)
    validate_challenges(challenges)
    if args.command == "predict":
        start = time.monotonic()
        submission, traces = {}, {}
        for key, task in challenges.items():
            submission[key], traces[key] = solve(safe_task(task))
        validate_submission(challenges, submission)
        write_json(args.output, submission)
        if args.trace:
            write_json(args.trace, {"elapsed_seconds": time.monotonic()-start, "tasks": traces})
        print(f"Wrote {args.output}: {len(submission)} tasks in {time.monotonic()-start:.2f}s")
    else:
        submission = read_json(args.submission)
        validate_submission(challenges, submission)
        if args.command == "score":
            report = score_submission(challenges, read_json(args.solutions), submission)
            write_json(args.report, report)
            print({k: v for k, v in report.items() if k != "per_task"})
        else:
            print(f"Valid submission: {len(challenges)} tasks")


if __name__ == "__main__":
    main()
