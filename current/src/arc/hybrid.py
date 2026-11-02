"""Pure CPU contracts for the user's sequential NVARC → Qwen design.

No generated Python, execution tools, task-ID lookup or evaluation labels.
Confidence consumes sequence NLLs exactly as NVARC calc_scores produces them;
per-token NLL requires a separately calibrated threshold and is rejected here.
"""
import math
import re
from collections import Counter
from dataclasses import dataclass, fields

from .data import validate_grid


def grid_key(grid):
    validate_grid(grid)
    return tuple(map(tuple, grid))


@dataclass(frozen=True)
class HybridConfig:
    mode: str = "full_validation"
    total_seconds: int = 41400
    nvarc_seconds: int = 19800
    server_start_reserve_seconds: int = 900
    finalize_reserve_seconds: int = 120
    nvarc_task_seconds: int = 1200
    queue_fraction: float = .7
    confidence_loss: float = .05
    confidence_vote: float = .5
    confidence_loss_unit: str = "sequence_nll"
    parallel_streams: int = 24
    tokens_per_second_per_stream: float = 10.5
    max_context: int = 106496
    max_completion_tokens: int = 96000
    min_completion_tokens: int = 20000
    base_completion_tokens: int = 44702
    tokens_per_grid_cell: float = 10.75
    first_attempt_cutoff_seconds: int = 5298
    max_retries: int = 4
    temperature: float = 1.
    top_p: float = .95
    top_k: int = 20
    reasoning_effort: str = "xhigh"
    tensor_parallel_size: int = 4
    gpu_memory_utilization: float = .92
    max_num_seqs: int = 28
    prefix_caching: bool = False
    kv_cache_dtype: str = "fp8"

    @classmethod
    def from_dict(cls, obj):
        unknown = set(obj) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown settings: {sorted(unknown)}")
        config = cls(**obj)
        config.validate()
        return config

    def validate(self, rerun=False, smoke_limit=None, challenge_path=None):
        if self.mode not in {"smoke", "full_validation", "competition"}:
            raise ValueError("Unknown run mode")
        if rerun and (self.mode != "competition" or smoke_limit is not None):
            raise ValueError("Scoring rerun cannot use a validation/smoke mode or task limit")
        if rerun and challenge_path and not str(challenge_path).endswith("arc-agi_test_challenges.json"):
            raise ValueError("Scoring rerun must load the hidden test challenge file")
        if self.mode != "smoke" and smoke_limit is not None:
            raise ValueError("A task limit is permitted only in smoke mode")
        if self.total_seconds > 11.5*3600 or self.total_seconds <= 0:
            raise ValueError("Total runtime must leave 30 minutes below Kaggle's 12-hour limit")
        if not 0 < self.nvarc_seconds < self.total_seconds - self.server_start_reserve_seconds - self.finalize_reserve_seconds:
            raise ValueError("No usable Qwen window")
        if self.confidence_loss_unit != "sequence_nll":
            raise ValueError("NVARC threshold is calibrated for sequence NLL, not per-token loss")
        if not 0 <= self.queue_fraction <= 1 or not 0 <= self.confidence_vote <= 1:
            raise ValueError("Invalid queue or voting fraction")
        if not 0 < self.parallel_streams <= self.max_num_seqs:
            raise ValueError("Streams must fit server sequence limit")
        if self.tokens_per_second_per_stream <= 0 or self.max_retries < 0:
            raise ValueError("Invalid throughput/retry setting")
        if not 0 < self.min_completion_tokens <= self.max_completion_tokens < self.max_context:
            raise ValueError("Invalid token limits")
        if self.reasoning_effort != "xhigh" or self.kv_cache_dtype != "fp8" or self.prefix_caching:
            raise ValueError("Configuration deviates from requested first experiment")

    @property
    def qwen_seconds(self):
        return self.total_seconds - self.nvarc_seconds - self.server_start_reserve_seconds - self.finalize_reserve_seconds


def format_grid(grid):
    validate_grid(grid)
    return "\n".join("".join(map(str, row)) for row in grid)


def build_prompt(task, test_index):
    pieces = ["Solve this ARC-AGI puzzle. Work out the rule, check it against every example, "
              "then apply it to the test input. Return only the final answer inside a ```grid "
              "block, with one row per line and digits 0–9 without separators."]
    for i, pair in enumerate(task["train"], 1):
        pieces.append(f"Example {i}\nInput:\n{format_grid(pair['input'])}\nOutput:\n{format_grid(pair['output'])}")
    pieces.append(f"Test input:\n{format_grid(task['test'][test_index]['input'])}\nAnswer:")
    return "\n\n".join(pieces)


def prompt_cells(task, test_index):
    grids = [g for p in task["train"] for g in (p["input"], p["output"])]
    grids.append(task["test"][test_index]["input"])
    return sum(len(g)*len(g[0]) for g in grids)


def token_cap(cells, prompt_tokens, config):
    requested = min(config.max_completion_tokens,
                    max(config.min_completion_tokens, int(config.base_completion_tokens + config.tokens_per_grid_cell*cells)))
    # Exact token count must include the chat template, supplied by the model's
    # tokenizer. Max completion includes reasoning and the final grid together.
    available = config.max_context - prompt_tokens - 32
    if available <= 0:
        raise ValueError("Prompt fills the model context")
    return min(requested, available)


def extract_grid(content):
    if not isinstance(content, str):
        return None
    # Ignore grid blocks that occur in raw reasoning when parser is absent.
    if "</think>" in content:
        content = content.rsplit("</think>", 1)[1]
    elif "<think>" in content:
        return None  # No final answer from an unfinished reasoning stream.
    blocks = list(re.finditer(r"```grid[ \t]*\r?\n(.*?)```", content, flags=re.DOTALL | re.IGNORECASE))
    if not blocks:
        return None
    openers = list(re.finditer(r"```grid\b", content, flags=re.IGNORECASE))
    if not openers or openers[-1].start() != blocks[-1].start():
        return None  # Truncated final block must not fall back to an earlier grid.
    text = blocks[-1].group(1).strip()
    # Do not salvage an earlier block if the final answer is malformed.
    lines = text.splitlines()
    if any(not re.fullmatch(r"[0-9]+", row.strip()) for row in lines):
        return None
    grid = [[int(c) for c in row.strip()] for row in lines]
    try:
        validate_grid(grid)
    except ValueError:
        return None
    return grid


@dataclass
class Candidate:
    grid: list
    view_nll: list
    discoveries: int = 1

    def validate(self):
        validate_grid(self.grid)
        if len(self.view_nll) != 8 or any(not math.isfinite(x) or x < 0 for x in self.view_nll):
            raise ValueError("Candidate needs 8 finite nonnegative sequence NLLs")


def confidence(candidates, config):
    if not candidates:
        return {"confident": False, "loss": None, "vote": 0., "missing": True}
    for c in candidates:
        c.validate()
    if len({grid_key(c.grid) for c in candidates}) != len(candidates):
        raise ValueError("Deduplicate candidate grids before computing votes")
    votes = 0.
    for view in range(8):
        losses = [c.view_nll[view] for c in candidates]
        lowest = min(losses)
        winners = [i for i, loss in enumerate(losses) if abs(loss-lowest) <= 1e-12]
        if 0 in winners:
            votes += 1 / len(winners)
    mean_loss = math.fsum(candidates[0].view_nll) / 8
    vote = votes / 8
    return {"confident": mean_loss < config.confidence_loss and vote >= config.confidence_vote,
            "loss": mean_loss, "vote": vote, "missing": False}


def choose_queue(outputs, config):
    """outputs: {(task_id, test_index): ranked, unique NVARC Candidate list}.

    Preserve confident outputs, select worst ceil(.7*N) nonempty outputs, and add
    all missing outputs. Confidence ordering is loss then view vote; calibrate
    this ordering on development data before claiming error concentration.
    """
    states = {key: confidence(value, config) for key, value in outputs.items()}
    missing = [k for k, s in states.items() if s["missing"]]
    uncertain = [k for k, s in states.items() if not s["missing"] and not s["confident"]]
    uncertain.sort(key=lambda k: (-states[k]["loss"], states[k]["vote"], k))
    return missing + uncertain[:math.ceil(config.queue_fraction*len(outputs))], states


def merge_answers(nvarc_grids, qwen_grids):
    """Agreement first, then NVARC #1 → Qwen → NVARC #2; exactly 2."""
    nvarc_grids = nvarc_grids[:2]
    qwen = [g for g in qwen_grids if g is not None]
    for g in nvarc_grids + qwen:
        validate_grid(g)
    counts = Counter(grid_key(g) for g in qwen)
    nv_keys = [grid_key(g) for g in nvarc_grids]
    agreed = [g for g in qwen if counts[grid_key(g)] >= 2 or grid_key(g) in nv_keys]
    agreed.sort(key=lambda g: (-counts[grid_key(g)], nv_keys.index(grid_key(g)) if grid_key(g) in nv_keys else 2))
    # Qwen first-seen order breaks ties; never use ground truth for ranking.
    ordering = agreed + nvarc_grids[:1] + qwen + nvarc_grids[1:]
    selected, seen = [], set()
    for g in ordering:
        key = grid_key(g)
        if key not in seen:
            selected.append(g)
            seen.add(key)
        if len(selected) == 2:
            break
    if not selected:
        raise ValueError("At least one fallback prediction is required")
    if len(selected) == 1:
        selected.append(selected[0])
    return {"attempt_1": selected[0], "attempt_2": selected[1]}


def priority(expected_gain, expected_tokens):
    # expected_gain must eventually come from out-of-fold calibration, not labels
    # attached to a live test query. Initial experiments may use a stated prior.
    if expected_tokens <= 0 or not 0 <= expected_gain <= 1:
        raise ValueError("Invalid expected marginal gain or token cost")
    return expected_gain / expected_tokens


def cache_admits(used_tokens, active_requests, new_tokens, token_budget, full_context_slots=0):
    # Either complete bound must hold for the entire proposed active set.
    # Mixing fractional credits from the two bounds would not be sound.
    return (used_tokens+new_tokens <= token_budget
            or active_requests+1 <= full_context_slots)


def may_launch(remaining_seconds, expected_tokens, attempts, config):
    if attempts >= 1+config.max_retries:
        return False
    if attempts == 0 and remaining_seconds < config.first_attempt_cutoff_seconds:
        return False
    # Applies to retries too: never launch a job whose estimated completion misses
    # the inference deadline. Actual runner still enforces a hard cancellation.
    return remaining_seconds >= expected_tokens/config.tokens_per_second_per_stream + 30


def vllm_command(python, model_path, config):
    return [str(python), "-I", "-m", "vllm.entrypoints.openai.api_server", "--model", str(model_path),
            "--served-model-name", "arc-qwen", "--host", "127.0.0.1", "--port", "8000",
            "--tensor-parallel-size", str(config.tensor_parallel_size),
            "--kv-cache-dtype", config.kv_cache_dtype,
            "--gpu-memory-utilization", str(config.gpu_memory_utilization),
            "--max-model-len", str(config.max_context), "--max-num-seqs", str(config.max_num_seqs),
            # The controller first stages and checksums weights on local disk.
            # mmap avoids reading each complete shard into all four TP workers.
            "--safetensors-load-strategy", "lazy",
            "--no-enable-prefix-caching", "--reasoning-parser", "qwen3"]
