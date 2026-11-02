"""Capacity and memory analysis on actual task shapes, not simulated accuracy.

Assumes sustained per-stream speed with no prefill, contention, errors or retries.
Consequently the completed-job count is optimistic. Never reports a model score.
"""
import argparse
import heapq
import math
import statistics
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from arc.data import read_json, validate_challenges, write_json
from arc.hybrid import HybridConfig, may_launch, prompt_cells, token_cap


def simulate(caps, config):
    # Cheapest-puzzle order and 24 independent constant-rate streams. Token caps
    # are worst-case generation lengths, not observed completion lengths.
    available = [(0., stream) for stream in range(config.parallel_streams)]
    heapq.heapify(available)
    completed = 0
    tokens_generated = 0
    finish_times = []
    for cap in sorted(caps):
        now, stream = heapq.heappop(available)
        if not may_launch(config.qwen_seconds-now, cap, 0, config):
            heapq.heappush(available, (now, stream))
            continue
        finished = now + cap/config.tokens_per_second_per_stream
        completed += 1
        tokens_generated += cap
        finish_times.append(finished)
        heapq.heappush(available, (finished, stream))
    return {"completed_first_attempts": completed, "queue_outputs": len(caps),
            "coverage_fraction": completed/len(caps) if caps else 0.,
            "last_finish_seconds": max(finish_times, default=0),
            "generated_tokens": tokens_generated}


def analyze(challenges, config, model_config):
    outputs = [(key, i) for key, t in challenges.items() for i in range(len(t["test"]))]
    cells = [prompt_cells(challenges[key], i) for key, i in outputs]
    # Prompt token count isn't available without the exact tokenizer. Leave
    # context clipping out of this capacity estimate; runtime must use exact
    # token counts. Base formula alone caps requested generation at 96k.
    caps = [token_cap(n, 0, config) for n in cells]
    count = math.ceil(len(outputs)*config.queue_fraction)
    # Confidence labels don't exist yet. Report both small-first and large-first
    # queue membership rather than pretend the true 70% queue is known.
    sorted_caps = sorted(caps)
    t = model_config.get("text_config", model_config)
    full_layers = sum(layer == "full_attention" for layer in t["layer_types"])
    kv_per_token = 2*full_layers*t["num_key_value_heads"]*t["head_dim"]  # FP8, bytes
    rate = config.parallel_streams*config.tokens_per_second_per_stream
    report = {
        "scope": "Capacity analysis only. No model accuracy, confidence calibration or measured GPU throughput.",
        "tasks": len(challenges), "outputs": len(outputs), "nominal_70_percent_queue_outputs": count,
        "missing_outputs_can_expand_queue": True,
        "prompt_cells": {"min": min(cells), "median": statistics.median(cells), "max": max(cells)},
        "completion_cap_tokens": {"min": min(caps), "median": statistics.median(caps), "max": max(caps)},
        "qwen_window_seconds_after_reserves": config.qwen_seconds,
        "aggregate_assumed_tokens_per_second": rate,
        "optimistic_generated_token_capacity": rate*config.qwen_seconds,
        "continuous_55k_attempt_upper_bound": rate*config.qwen_seconds/55000,
        "fixed_55k_queue": simulate([55000]*count, config),
        "smallest_70_percent_queue_caps": simulate(sorted_caps[:count], config),
        "largest_70_percent_queue_caps": simulate(sorted_caps[-count:], config),
        "all_missing_queue_caps": simulate(caps, config),
        "dynamic_cutoff_smallest_queue_caps": simulate(sorted_caps[:count], replace(config, first_attempt_cutoff_seconds=0)),
        "dynamic_cutoff_largest_queue_caps": simulate(sorted_caps[-count:], replace(config, first_attempt_cutoff_seconds=0)),
        "aggregate_tokens_per_second_needed_for_70_percent_first_pass": sum(sorted_caps[:count])/config.qwen_seconds,
        "aggregate_tokens_per_second_needed_at_fixed_55k": count*55000/config.qwen_seconds,
        "memory_lower_bounds": {"full_attention_layers": full_layers,
            "fp8_full_attention_kv_bytes_per_token_all_gpus": kv_per_token,
            "24_streams_55k_tokens_kv_GiB_all_gpus": kv_per_token*24*55000/2**30,
            "24_streams_96k_tokens_kv_GiB_all_gpus": kv_per_token*24*96000/2**30,
            "24_streams_max_context_kv_GiB_all_gpus": kv_per_token*24*config.max_context/2**30,
            "excludes": ["FP8 model weights and scales", "linear attention recurrent state", "vision tower",
                         "CUDA graphs", "prefill workspace", "allocator fragmentation"]},
        "nvarc_capacity": {"total_gpu_seconds": 4*config.nvarc_seconds,
            "mean_seconds_per_task_for_complete_coverage": 4*config.nvarc_seconds/len(challenges),
            "per_task_cap_seconds": config.nvarc_task_seconds},
        "throughput_sensitivity": []}
    for streams in (8, 12, 16, 24):
        for speed in (6., 10.5, 14.):
            c = replace(config, parallel_streams=streams, tokens_per_second_per_stream=speed)
            report["throughput_sensitivity"].append({"streams": streams, "tokens_per_second_per_stream": speed,
                                                     **simulate([55000]*count, c)})
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--challenges", default="data/raw/arc-agi_test_challenges.json")
    parser.add_argument("--config", default="configs/hybrid.json")
    parser.add_argument("--model-config", default="references/qwen38_fp8_config.json")
    parser.add_argument("--output", default="artifacts/hybrid_capacity_test.json")
    args = parser.parse_args()
    challenges = read_json(args.challenges)
    validate_challenges(challenges)
    report = analyze(challenges, HybridConfig.from_dict(read_json(args.config)), read_json(args.model_config))
    write_json(args.output, report)
    for key in ["tasks", "outputs", "nominal_70_percent_queue_outputs", "completion_cap_tokens",
                "qwen_window_seconds_after_reserves", "fixed_55k_queue", "smallest_70_percent_queue_caps",
                "largest_70_percent_queue_caps", "memory_lower_bounds", "nvarc_capacity"]:
        print(key, report[key])


if __name__ == "__main__":
    main()
