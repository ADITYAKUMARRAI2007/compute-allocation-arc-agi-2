# ARC Prize 2026 (ARC-AGI-2): NVARC + Qwen3.8-27B "xhigh" hybrid

An offline, 12-hour, 4×L4 solver for **ARC-AGI-2** abstract-reasoning puzzles that combines a **test-time-trained small model** with a **large reasoning model**.

**Public leaderboard: 33.19** (vs 29.72 for the public NVARC baseline) · rank ~185 of 3,500+ teams at submission time

## Pipeline (one 11.5-hour run)
```
NVARC (Qwen3-4B, per-task LoRA + DFS, smallest puzzles first) ──────── 2.5 h
4 × Merlin servers (Qwen3.8-27B W4A16, one per L4) ─────────────────── ~15 min
Qwen3.8-27B, reasoning_effort = xhigh, direct answer grids ─────────── ~8.5 h
    · ARC Prize benchmarking prompt, one call per test grid
    · NVARC's least-confident and missing outputs first
    · up to 80k thinking tokens, 2 samples, time-aware budgets
Safe merge: NVARC #1 always kept; Qwen's most-voted answer second
```

## Results and what moved the score
| Variant | NVARC / Qwen time | Public LB |
|---|---|---|
| Public NVARC only | 11.5 h / 0 | 29.72 |
| NVARC + Qwen with confidence gating and retries | 5.5 h / 5.5 h | 30.56 |
| **This pipeline (v2)** | **2.5 h / 8.5 h** | **33.19** |

* **Reasoning effort is decisive.** Qwen3.8's chat template adds an instruction only for `xhigh`/`low`; `medium` is the weakest setting (ARC Prize: 42.4% vs 13.2%).
* **Long thinking is required.** Capped at 41k tokens, Qwen solved 0 of 17 hard public grids; with 100k it solved 2.
* **More Qwen time scored higher** on our hardware than more NVARC time.
* **Negative results:** code-writing answers, a Qwen "picker" among candidates (15% vs 19% chance) and row/column candidate reconstruction did not help.
* **Engineering:** Merlin 3.0.0 needs glibc 2.38 and Kaggle's pinned image has 2.35. [`glibc_compat.py`](current/src/arc/glibc_compat.py) rebinds the only two C23 symbols (`__isoc23_strtol{,l}`) in place.

## Layout
```
v2_lb_33.19/            exact code of the 33.19 submission
notebook_lb_33.19.ipynb readable Kaggle notebook of that submission
current/                latest code (v5: 16 NVARC generation views, smart deadline-aware Qwen budgets) + tests
```

## Credits
**NVARC** (Ivan Sorokin, Jean-François Puget) and **mikelou1**'s public perfpatch notebook · **Qwen3.8-27B** (Qwen team, Apache-2.0) · **Merlin engine and checkpoint** by **halt95** (Apache-2.0, a modified vLLM) · ARC Prize's [benchmarking prompt](https://github.com/arcprize/arc-agi-benchmarking). Our code is released under the Apache-2.0 licence.
