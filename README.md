<div align="center">

# Where Should the Compute Go?
### Test-Time Training vs. Long Reasoning on ARC-AGI-2 under a Fixed Budget

**Aditya Kumar Rai**

<a href="https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-2"><img src="https://img.shields.io/badge/Kaggle-ARC_Prize_2026-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white"></a>
<img src="https://img.shields.io/badge/Score-33.19-7B2FF7?style=for-the-badge">
<img src="https://img.shields.io/badge/Hardware-4×L4_·_12h_·_offline-555?style=for-the-badge">
<img src="https://img.shields.io/badge/Tests-98_passing-2EA043?style=for-the-badge">
<img src="https://img.shields.io/badge/License-Apache_2.0-blue?style=for-the-badge">

[📄 Technical report](docs/REPORT.md) · [💻 Code](current/) · [📓 Reproducible notebook](notebook_lb_33.19.ipynb) · [📚 Citation](#citation)

</div>

<p align="center"><img src="assets/pipeline.svg" width="100%"></p>

> **TL;DR.** On a fixed offline budget (12 h, 4 × 24 GB GPUs), giving a 27B reasoning model more of the time than a test-time-trained 4B model raised ARC-AGI-2 hidden-set accuracy from **29.72% → 33.19%**. Effort settings, thinking budget and scheduling mattered more than harness tricks, and most remaining errors are wrong hypotheses that no answer-selection method can recover.

## Abstract
ARC-AGI-2 asks a system to infer a grid transformation from 2–5 examples. Two strong but very different approaches exist:
* small models **fine-tuned per task at test time**;
* large models that **reason for tens of thousands of tokens**.

We combine both on one modest machine and study how to divide a fixed budget between them, and how to run the reasoning model within its share. We report a compute-allocation study on the hidden test set, controlled diagnostics (effort, thinking budget, answer format, error taxonomy), three negative results on answer selection, and a binary-patching technique that serves a glibc-2.38 inference engine on a glibc-2.35 system.

## Key results

<table><tr>
<td width="50%"><img src="assets/compute_split.svg"></td>
<td width="50%"><img src="assets/reasoning_effort.svg"></td>
</tr><tr>
<td><sub><b>Allocation dominates.</b> Same hardware and hours; more reasoning-model time gives higher accuracy.</sub></td>
<td><sub><b>Effort is non-monotonic.</b> <code>medium</code> &lt; <code>low</code>: only <code>low</code>/<code>xhigh</code> inject an instruction via the chat template.</sub></td>
</tr><tr>
<td width="50%"><img src="assets/thinking_budget.svg"></td>
<td width="50%"><img src="assets/failure_modes.svg"></td>
</tr><tr>
<td><sub><b>Long reasoning needs room.</b> 41k-token caps cut off every answer; at 100k, 15/17 finish.</sub></td>
<td><sub><b>Errors are hypotheses, not slips.</b> 46/72 answers apply a wrong rule or wrong output size.</sub></td>
</tr></table>

### Ablations
| Question | Comparison | Outcome |
|---|---|---|
| Compute split (hidden set) | 11.5 h / 0 · 5.5 h / 5.5 h · **2.5 h / 8.5 h** (TTT / reasoning) | 29.72 · 30.56 · **33.19** |
| Thinking cap | 41k vs. 100k tokens | 0/17 vs. **2/17** exact |
| Answer format | program + verification vs. **direct grid** | 1/17 vs. **2/17** |
| LLM-as-judge selection | Qwen3.8-27B picks among candidates (truth injected) | 15% vs. 19% chance ✗ |
| Candidate reconstruction | row/column majority over candidates | 0 / 9 new grids correct ✗ |
| Ranking rule | probmul vs. mean-view NLL vs. frequency | 6/11 · 6/11 · 5/11 top-2 recall ✗ |

See the [technical report](docs/REPORT.md) for the setup, caveats (single hidden-set runs, ±2–3 points of variance) and the analysis of why small public validation sets mispredicted hidden-set outcomes.

## Method in one paragraph
**Stage 1:** a Qwen3-4B (NVARC) is LoRA-fine-tuned per task and decoded with depth-first search over augmented views, smallest tasks first, for 2.5 h. **Stage 2:** four quantised Qwen3.8-27B engines (one per GPU) answer each test grid directly at `reasoning_effort=xhigh`, with up to 80k thinking tokens, prioritising grids where stage 1 found nothing or was least confident; a budget controller fits answers to the remaining time. **Merge:** stage 1's top candidate is always attempt 1; stage 2's most-voted answer is attempt 2.

## Engineering highlight: running a glibc-2.38 engine on glibc 2.35
The serving engine's compiled extension needed `GLIBC_2.38` for exactly two C23 symbols (`__isoc23_strtol{,l}`). [`glibc_compat.py`](current/src/arc/glibc_compat.py) rebinds them to `strtol{,l}@GLIBC_2.2.5` **in place**: the plain names are suffixes in `.dynstr`, so only symbol offsets and version indices change (5 bytes). It also marks the stale requirement weak and refreshes the engine's integrity hashes. No rebuild, no container change.

## Repository
```
current/                  pipeline (latest) + tests
  src/arc/                glibc patch, candidate I/O, merge, sandbox, utilities
  scripts/run_pipeline.py controller: stages, budgets, always-valid output
  scripts/run_direct_stage.py  reasoning-model stage (prompting, parsing, budget control)
  third_party/            NVARC solver (credited)
v2_lb_33.19/              frozen code of the 33.19 run
notebook_lb_33.19.ipynb   the same run as a readable notebook
docs/REPORT.md            technical report
assets/                   figures (generated from logged results)
```

## Reproducing
Hardware: 4 × 24 GB GPUs (we used NVIDIA L4), about 200 GB RAM, offline. Inputs: the ARC-AGI-2 task file, NVARC's `qwen3_4b_grids15_sft139`, and halt95's Qwen3.8-27B W4A16 Merlin checkpoint with the Merlin 3.0.0 environment.
```bash
python current/scripts/run_pipeline.py --mode competition --output submission.json
PYTHONPATH=current/src python -m unittest discover -s current/tests   # 98 unit tests, no GPU needed
```

## Citation
```bibtex
@techreport{rai2026computealloc,
  title  = {Where Should the Compute Go? Test-Time Training vs. Long Reasoning on ARC-AGI-2 under a Fixed Budget},
  author = {Rai, Aditya Kumar},
  year   = {2026},
  url    = {https://github.com/ADITYAKUMARRAI2007/compute-allocation-arc-agi-2}
}
```

## Acknowledgements
NVARC by Ivan Sorokin and Jean-François Puget (via mikelou1's public implementation) · Qwen3.8-27B by the Qwen team · the Merlin engine and checkpoint by halt95 · ARC Prize for the benchmark, prompt and verified model results. Evaluated in the ARC Prize 2026 Kaggle competition. Code under Apache-2.0.
