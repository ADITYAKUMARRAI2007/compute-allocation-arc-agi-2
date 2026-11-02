# Where Should the Compute Go? Test-Time Training vs. Long Reasoning on ARC-AGI-2

**Aditya Kumar Rai** · Technical report · November 2026

---

## Abstract
We study how to spend a **fixed, small inference budget** (12 hours on four 24 GB NVIDIA L4 GPUs, offline) on **ARC-AGI-2**, a benchmark of few-shot abstract grid transformations. We combine two complementary solvers:
* a 4B model that is **fine-tuned per task at test time** and decoded with depth-first search (NVARC, the 2025 winning recipe);
* a 27B **reasoning model** (Qwen3.8-27B) that writes answers directly after long chains of thought.

Under the same budget, **reallocating time from the test-time-trained model to the reasoning model raises hidden-set accuracy from 29.72% to 33.19%**. We find that:
1. the reasoning model's accuracy depends non-monotonically on its *effort* setting, an artefact of its chat template;
2. it needs 60–100k thinking tokens per answer, so token budget and scheduling dominate harness design;
3. most remaining errors are **wrong hypotheses**, not transcription slips, which bounds what answer-selection methods can recover.

We report three negative results (program-writing answers, LLM-as-judge selection, candidate reconstruction), the engineering needed to serve a 27B model on 24 GB cards offline, and lessons on why small public validation sets mispredict hidden-set results.

## 1. Introduction
ARC-AGI-2 tasks give 2–5 input→output grid pairs (up to 30×30, 10 colours) and ask for the output on 1–2 new inputs. Scoring is exact match with two attempts per test grid. Two families of systems are competitive:
* **Test-time training (TTT) of small models:** a 4B model pretrained on about 100k synthetic tasks is LoRA-fine-tuned on each task's examples, then decodes candidates under many augmented "views" and ranks them by product-of-experts likelihood. It is cheap per task and strong on tasks resembling its synthetic training data.
* **Large reasoning models:** Qwen3.8-27B reaches 42.4% on the ARC-AGI-2 semi-private set at maximum effort when compute is unconstrained (ARC Prize verified results), at roughly 175k output tokens per task.

Under a hard budget neither can run at full strength on every task. **Our question: how should a fixed budget be divided, and how should the reasoning model be run within its share?**

**Contributions.**
1. An offline hybrid that runs both solvers sequentially on one 4×L4 machine, with a merge rule that never displaces the TTT solver's top answer.
2. A compute-allocation study on the hidden test set (3 allocations), showing reasoning-model time is the most valuable resource in our setting.
3. Controlled diagnostics on the reasoning model: effort setting, thinking budget, answer format (grid vs. program), and an error taxonomy.
4. Negative results on selection: LLM-as-judge and row/column candidate reconstruction.
5. A binary-compatibility technique to run a glibc-2.38 inference engine on a glibc-2.35 system without rebuilding.

## 2. System
<p align="center"><img src="../assets/pipeline.svg" width="100%"></p>

**Stage 1: TTT solver (2.5 h).**
* NVARC's Qwen3-4B, a per-task LoRA (64 training sequences, 8 generation views), and turbo DFS with probability cutoff 0.2.
* Tasks are processed **smallest first**. Measured cost per task is about `59 s + 0.124 s × (grid cells)` per GPU, so 2.5 h covers the ~120 cheapest of 240 tasks.

**Stage 2: reasoning model (about 8.5 h).**
* Qwen3.8-27B, W4A16, served by four independent Merlin (vLLM-based) engines, one per GPU.
* Each call solves **one test grid** with ARC Prize's benchmarking prompt (grids as JSON) at `reasoning_effort = xhigh`, temperature 1.0, up to 80k thinking tokens.
* Grids where the TTT solver found no candidate are queued first, then by TTT uncertainty (mean augmented NLL).
* A budget controller shrinks thinking budgets toward 40k if the measured token rate says the queue won't finish. Two samples per grid.

**Merge.** Attempt 1 is always the TTT solver's top candidate; attempt 2 is the reasoning model's most-voted answer. The TTT top answer is never displaced; the TTT second candidate can be, which cost one solution in our diagnostics.

## 3. Experiments

### 3.1 Compute allocation (hidden test set, 240 tasks)
| Allocation (TTT / reasoning) | Reasoning-model scheduling | Hidden-set accuracy |
|---|---|---|
| 11.5 h / 0 | – | 29.72 |
| 5.5 h / 5.5 h | confidence gating (skip confident TTT outputs), size-based budgets (~55k), retries until two answers agree | 30.56 |
| **2.5 h / 8.5 h** | all outputs, 80k budgets, 2 samples | **33.19** |

<p align="center"><img src="../assets/compute_split.svg" width="55%"></p>

The 5.5/5.5 configuration copied scheduling rules tuned for a slower serving setup (10.5 tok/s per stream). In ours (about 28 tok/s per stream), its 88-minute end-of-run launch cut-off left roughly 50 minutes of reasoning capacity unused, compounding its shorter reasoning window. *Caveat:* each number is a single run; identical TTT-only code ranged 26.9–32.2 across runs by other users, so differences of 1–2 points are within noise. The ordering is consistent with every diagnostic below.

### 3.2 Reasoning effort
| `reasoning_effort` | none | low | medium | xhigh |
|---|---|---|---|---|
| ARC-AGI-2 semi-private (ARC Prize) | 1.5 | 22.8 | **13.2** | 42.4 |

`medium` underperforms `low`. Qwen3.8's chat template injects an explicit instruction only for `low` ("keep thinking brief") and `xhigh` ("think carefully, validate key assumptions, consider alternatives"). Our first pipeline used `medium`, the default in many serving stacks.

### 3.3 Thinking budget (17 hard public-evaluation grids)
| Thinking cap | Answers that finished reasoning | Exactly correct | Mean tokens |
|---|---|---|---|
| 41k | 0 / 24 | 0 / 17 | ~46k (capped) |
| 100k | 15 / 17 | 2 / 17 | 90k |

At xhigh, the model routinely needs 60–100k tokens. A hard cap forces an answer mid-reasoning, which is almost always wrong.

### 3.4 Answer format: grid vs. program
Asking the model to emit `transform(grid)` (executed and checked on the examples, with one repair round) instead of the output grid scored **1/17 vs. 2/17**:
* Thinking length did not shrink (mean 74k), and **8 of 12 calls hit the 60k cap** before writing code.
* One program reproduced every example but was wrong on the test input.

At this budget, typed grids win. Programs would need budgets closer to frontier-API runs.

### 3.5 Error taxonomy
<p align="center"><img src="../assets/failure_modes.svg" width="100%"></p>

Of 72 answers on hard public grids:
* 31 apply a **wrong rule** and 15 have the **wrong output size**;
* 15 are close (≤ 10% of cells wrong) and only 6 are near misses (≤ 2%).

Inspecting traces, near misses come from manual cell bookkeeping in very long reasoning ("row 17: columns 2–15 are fourteen 7s …").

### 3.6 Selection: can a better chooser recover lost solutions?
* **Oracle gap.** Across 22 unique test grids, the correct answer appeared in the candidate pool (TTT candidates plus reasoning answers) for 6 grids, versus 5 that were ever submitted. The TTT ranker placed correct answers at rank 4 and 6, and our merge displaced one rank-2 correct answer.
* **LLM-as-judge.** Qwen3.8-27B shown the examples plus 3–6 shuffled candidates (real wrong answers with the truth injected) picked correctly **15%** of the time vs. **19%** chance. It exhausted a 16k thinking budget in half the cases.
* **Row/column reconstruction.** Building majority-vote grids from same-shape candidates produced **0 correct new grids** out of 9 built: candidates disagree on the rule, not on individual cells.
* **Ranking rules.** probmul, mean-view NLL and frequency gave 6/11, 6/11 and 5/11 top-2 recall: no rule was better.

**Conclusion:** at this capability level, selection can recover little; most failures are never generated.

## 4. Engineering for small-GPU, offline inference
* **Binary compatibility without rebuilding.** The Merlin 3.0.0 wheel links `vllm/_C_stable_libtorch.abi3.so` against glibc 2.38, but the target image has 2.35. An ELF audit shows the only newer-glibc references are the C23 symbols `__isoc23_strtol` and `__isoc23_strtoll` (GCC ≥ 13 emits them for `strtol`; they differ only in accepting a `0b` prefix). We rebind them in place to `strtol`/`strtoll@GLIBC_2.2.5`: the plain names are suffixes of the C23 names in `.dynstr`, so only `st_name` offsets and version indices change (5 bytes). We then mark the unused `GLIBC_2.38` requirement weak and refresh the engine's build-product hashes. A full-environment scan confirmed no other newer-glibc symbol. ([`glibc_compat.py`](../current/src/arc/glibc_compat.py))
* **The KV cache is the binding constraint.** Per L4: 12.7 GiB for 4-bit weights, about 220k KV tokens. With 80k-token answers, about 3 requests run concurrently at ~90–110 tok/s per GPU. Startup (FlashInfer JIT plus loading a 16 GB checkpoint from network storage) costs about 15 minutes; pre-reading the checkpoint during Stage 1 cut it to about 11.
* **Deadline-aware budgets.** In the 33.19 run, answers started in the last ~50 minutes could not finish, about 12% of reasoning compute. The current version caps each new answer at `(time left × measured rate)` and stops launching below 20k tokens. In comparable validation runs, 9/10 answers finished vs. 5/18 before.

## 5. Why small validations misled us
On public evaluation tasks, the TTT solver solves about 4–7% vs. about 30% on the hidden set: the public tasks are much harder for these models. With 6–12 tasks, every configuration solved 0–2 tasks, so a +3-point effect was undetectable. Validations also used short reasoning windows (50 min), cutting off most answers. **Validation is only informative if it matches the test distribution and the deployed time budget.** We used small runs only to verify that the pipeline works.

## 6. Limitations
* Hidden-set results are single runs with ±2–3 points of run-to-run variance.
* Diagnostics use 12–22 public tasks.
* No method here changes what the models *know*. 93% of failed grids never had a correct candidate, which points to training (synthetic data, preference optimisation on near misses) rather than inference-time engineering.

## 7. Conclusion
Under a tight budget, **how much time the reasoning model gets, and with what effort and thinking budget, mattered more than harness sophistication**. Selection-side methods are bounded by generation, and the remaining headroom lies in stronger learned priors.

## References
* ARC Prize. *ARC-AGI-2* and *ARC Prize 2025 Technical Report*, 2025–2026.
* Sorokin, I.; Puget, J.-F. *NVARC*, ARC Prize 2025 winning solution.
* Franzen, D.; Disselhoff, J.; Hartmann, D. *Product of Experts with LLMs: Boosting Performance on ARC Is a Matter of Perspective*, ICML 2025.
* Akyürek, E. et al. *The Surprising Effectiveness of Test-Time Training for Few-Shot Learning*, ICML 2025.
* ARC Prize. Qwen3.8-27B verified results, 2026.
* halt95. *Merlin engine* (vLLM 0.32 derivative), 2026.
