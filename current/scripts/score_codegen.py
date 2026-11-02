"""Score a codegen stage run against known solutions (diagnostics only)."""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from arc.codegen import vote


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--tasks', required=True, help='JSON {"challenges":..., "solutions":...}')
    parser.add_argument('--results', required=True)
    parser.add_argument('--telemetry', required=True)
    args = parser.parse_args()
    data = json.loads(Path(args.tasks).read_text())
    results = json.loads(Path(args.results).read_text())
    events = [json.loads(line) for line in Path(args.telemetry).read_text().splitlines() if line.strip()]
    rows, score = [], 0.
    for task_id, answers in data['solutions'].items():
        state = results.get(task_id, {})
        verified = state.get('verified') or []
        hits = [bool(vote(verified, i)) and vote(verified, i)[0] == answer for i, answer in enumerate(answers)]
        score += sum(hits)/len(hits)
        rows.append({'task': task_id, 'requests': state.get('requests', 0), 'tokens': state.get('completion_tokens', 0),
                     'verified': bool(verified), 'correct': f'{sum(hits)}/{len(hits)}', 'all_correct': all(hits)})
    tokens = [e.get('usage', {}).get('completion_tokens', 0) for e in events if e.get('usage')]
    summary = {'tasks': len(rows), 'task_score': round(score, 2), 'score_pct': round(100*score/len(rows), 1),
               'verified_tasks': sum(r['verified'] for r in rows),
               'verified_but_wrong': sum(r['verified'] and not r['all_correct'] for r in rows),
               'requests': len(events), 'finish_reasons': dict(Counter(e.get('finish_reason') or e.get('error') for e in events)),
               'mean_tokens_per_request': round(sum(tokens)/max(1, len(tokens))),
               'tokens_per_task': round(sum(r['tokens'] for r in rows)/len(rows))}
    for row in rows:
        print(row)
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
