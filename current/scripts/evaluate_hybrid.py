"""Paired evaluation, confidence calibration and replacement-risk audit.

Run only after inference has finished and saved its predictions. This evaluator
loads solutions; the NVARC/Qwen inference paths do not load them.
"""
import argparse
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from arc.data import read_json, write_json
from arc.hybrid import Candidate, HybridConfig, choose_queue, merge_answers
from arc.submission import score_submission


def wilson(correct, total):
    if not total:
        return None
    p, z = correct/total, 1.959963984540054
    denominator = 1+z*z/total
    center = (p+z*z/(2*total))/denominator
    radius = z*math.sqrt(p*(1-p)/total+z*z/(4*total*total))/denominator
    return [center-radius, center+radius]


def evaluate(challenges, solutions, candidates, merged, config, bootstrap_samples=2000):
    outputs = {}
    baseline = {}
    for task_id, task in challenges.items():
        values = candidates.get(task_id, [[] for _ in task['test']])
        if len(values) != len(task['test']):
            raise ValueError(f'Wrong candidate count: {task_id}')
        baseline[task_id] = []
        for index, test in enumerate(task['test']):
            cc = [Candidate(**c) for c in values[index]]
            outputs[task_id, index] = cc
            base = [c.grid for c in cc[:2]] or [test['input']]
            baseline[task_id].append(merge_answers(base, []))
    queue, states = choose_queue(outputs, config)
    queued = set(queue)
    baseline_score = score_submission(challenges, solutions, baseline)
    merged_score = score_submission(challenges, solutions, merged)
    gains = losses = total_errors = queued_errors = confident = confident_top1 = confident_top2 = 0
    task_deltas = []
    for task_id, task in challenges.items():
        delta, task_total = 0, len(task['test'])
        for index, answer in enumerate(solutions[task_id]):
            key = task_id, index
            base = baseline[task_id][index]
            final = merged[task_id][index]
            before = answer in base.values()
            after = answer in final.values()
            gains += after and not before
            losses += before and not after
            delta += int(after)-int(before)
            total_errors += not before
            queued_errors += not before and key in queued
            if states[key]['confident']:
                confident += 1
                confident_top1 += base['attempt_1'] == answer
                confident_top2 += before
        task_deltas.append((delta, task_total))
    rng = random.Random(1701)
    bootstrap = []
    for _ in range(bootstrap_samples):
        sample = [rng.choice(task_deltas) for _ in task_deltas]
        bootstrap.append(sum(d for d, n in sample)/sum(n for d, n in sample))
    bootstrap.sort()
    confidence_interval = [bootstrap[int(.025*len(bootstrap))], bootstrap[min(len(bootstrap)-1, int(.975*len(bootstrap)))]]
    return {'nvarc': {k: v for k, v in baseline_score.items() if k != 'per_task'},
            'hybrid': {k: v for k, v in merged_score.items() if k != 'per_task'},
            'newly_correct_outputs': gains, 'previously_correct_outputs_lost': losses,
            'net_correct_outputs': gains-losses,
            'net_output_accuracy_delta': merged_score['output_accuracy']-baseline_score['output_accuracy'],
            'paired_task_cluster_bootstrap_95_percent_interval': confidence_interval,
            'confident_outputs': confident,
            'confident_top1_accuracy': confident_top1/confident if confident else None,
            'confident_top2_accuracy': confident_top2/confident if confident else None,
            'confident_top1_wilson_95_percent_interval': wilson(confident_top1, confident),
            'queued_outputs': len(queue),
            'fraction_nvarc_pass2_errors_in_queue': queued_errors/total_errors if total_errors else None,
            'limitations': ['NVARC published training recipe includes evaluation-derived synthetic puzzles and uses public evaluation for validation; this is not an unseen-task holdout.',
                           'Compare stage budgets on the same tasks and hardware; a full-budget baseline is also required.',
                           'A useful ensemble must overcome both displaced NVARC second answers and shortened NVARC runtime.']}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--challenges', required=True)
    parser.add_argument('--solutions', required=True)
    parser.add_argument('--nvarc', required=True)
    parser.add_argument('--submission', required=True)
    parser.add_argument('--config', default='configs/hybrid.json')
    parser.add_argument('--output', default='artifacts/hybrid_evaluation.json')
    args = parser.parse_args()
    report = evaluate(read_json(args.challenges), read_json(args.solutions), read_json(args.nvarc),
                      read_json(args.submission), HybridConfig.from_dict(read_json(args.config)))
    write_json(args.output, report)
    print(report)


if __name__ == '__main__':
    main()
