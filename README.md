# Splitting a fixed compute budget between test-time training and a reasoning model

**ARC-AGI-2 · offline · 12 hours · 4 × NVIDIA L4** · public leaderboard **33.19** (test-time-training baseline: 29.72)

<p align="center"><img src="assets/pipeline.svg" width="100%"></p>

**Question.** ARC-AGI-2 puzzles give 2–5 input→output examples and ask for the output of a new input. Two kinds of systems do reasonably well:
* **small models adapted per puzzle** (test-time training, the 2025 winning recipe, *NVARC*);
* **large reasoning models** that think for tens of thousands of tokens.

With one fixed hardware budget, how should the time be split, and how should the reasoning model be run?

**System.**
* *NVARC* (Qwen3-4B, per-task LoRA, DFS decoding) runs first on the cheapest puzzles.
* **Qwen3.8-27B** (W4A16, one Merlin server per GPU) then answers the grids NVARC is least sure of, at `reasoning_effort = xhigh`, writing the output grid directly.
* A merge rule always keeps NVARC's top answer, so the reasoning model can only add.

## Findings

<table><tr>
<td width="50%"><img src="assets/compute_split.svg"></td>
<td width="50%"><img src="assets/reasoning_effort.svg"></td>
</tr><tr>
<td><sub><b>Allocation dominates.</b> Same machine, same 12 h: moving time from the 4B model to the 27B reasoner raised the hidden-set score from 29.72 to 33.19. A middle split with smarter scheduling (confidence gating, retries until agreement) scored only 30.56; it cut the reasoner's time.</sub></td>
<td><sub><b>Effort is not monotonic.</b> <code>medium</code> underperforms <code>low</code> because Qwen3.8's chat template only adds an instruction for <code>low</code> and <code>xhigh</code> (ARC Prize verified results). Our first pipeline used <code>medium</code>.</sub></td>
</tr><tr>
<td><img src="assets/thinking_budget.svg"></td>
<td><img src="assets/failure_modes.svg"><br><sub><b>A wrong rule is not a slip.</b> Of 72 answers on hard public grids, 31 applied the wrong rule and 15 the wrong output size; only 6 were near misses. So better answer selection, or reconstructing answers from partial candidates, can recover little.</sub></td>
</tr><tr>
<td><sub><b>xhigh needs room to think.</b> Capped at 41k tokens, no answer finished reasoning and none was right; at 100k, 15/17 finished and 2/17 were exactly right.</sub></td>
<td></td>
</tr></table>

## What did not help (and why)
| Idea | Result | Why |
|---|---|---|
| Answer as code, verified on the examples | 1/17 vs 2/17 typed | Thinking still ran 60–97k tokens; 8/12 hit the cap before the code was written |
| Qwen as a judge among candidate answers | 15% vs 19% chance | Judging 5–6 grids needs as much reasoning as solving |
| Row/column majority reconstruction of candidates | 0 new correct grids | Candidates disagree on the rule, not on cells |
| Small public-set validations | Mispredicted the leaderboard | Public tasks are about 7× harder for these models than the hidden set |

## Engineering notes
* **Serving 27B on 24 GB, offline.** The Merlin 3.0.0 wheel needs glibc 2.38; the competition image has 2.35. The only newer symbols are the C23 `__isoc23_strtol{,l}`. [`glibc_compat.py`](current/src/arc/glibc_compat.py) rebinds them to `strtol{,l}@GLIBC_2.2.5` in place (5 bytes) and refreshes the engine's integrity hashes.
* **Deadline-aware budgets.** Measured speed is about 28 tok/s per stream. Near the deadline each new answer gets only as much thinking as can finish (v5); in v2, about 12% of reasoning compute was spent on answers cut off at the end.

## Code
```
v2_lb_33.19/             exact code of the 33.19 submission
notebook_lb_33.19.ipynb  the same, as a readable Kaggle notebook
current/                 latest pipeline (v5) and tests
```

## Credits
NVARC by Ivan Sorokin and Jean-François Puget, via mikelou1's public notebook · Qwen3.8-27B by the Qwen team (Apache-2.0) · Merlin engine and checkpoint by halt95 (Apache-2.0, a modified vLLM) · ARC Prize's benchmarking prompt and verified results. Our code: Apache-2.0.
