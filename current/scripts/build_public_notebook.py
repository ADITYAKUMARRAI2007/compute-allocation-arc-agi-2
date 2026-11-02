"""Build the readable public edition of the 33.19 submission (arc-nvarc-qwen-xhigh-hybrid v2).

The code is the exact payload of that submission (public/v2_code, sha256 prefix c9c8f86302e7), written out with
%%writefile cells instead of an encoded zip, with explanations and credits around it.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT/'public/v2_code'
OUT = ROOT/'notebooks/public_v2'
IMAGE = 'gcr.io/kaggle-private-byod/python@sha256:320043e14c68293f1c946585b9257123385205a58af4b94b17d31868cae4e868'

INTRO = """# ARC-AGI-2 · NVARC + Qwen3.8-27B (xhigh) hybrid · public LB 33.19

A fully offline 12-hour pipeline on 4×L4 that combines two very different solvers:

1. **NVARC** (Qwen3-4B fine-tuned on ~100k synthetic ARC puzzles, per-task test-time training, DFS decoding) for **2.5 hours** on the smallest puzzles first.
2. **Qwen3.8-27B** at **`reasoning_effort = xhigh`**, served by the **Merlin** engine (4-bit, one server per GPU), which reads each puzzle and **writes the answer grid directly** for **~8.5 hours**.
3. A **safe merge**: NVARC's best answer is always attempt 1; Qwen's most-voted answer is attempt 2.

| Submission | NVARC time | Qwen time | Public LB |
|---|---|---|---|
| Public NVARC notebook only | ~11.5 h | 0 | 29.72 |
| NVARC 5.5 h + Qwen with confidence gating & retries | 5.5 h | ~5.5 h | 30.56 |
| **This notebook** | **2.5 h** | **~8.5 h** | **33.19** |

For our hardware, the more of the 12 hours went to Qwen at xhigh, the higher the score.
"""

CREDITS = """## Credits and licences

This notebook stands on other people's work. Please credit them if you build on it.

* **NVARC** by Ivan Sorokin and Jean-François Puget (ARC Prize 2025 winners): model `sorokin/qwen3_4b_grids15_sft139` and solver code. The solver here is the public **perfpatch** notebook by **mikelou1** ([ARC AGI2 LB33.89 Minimal Perfpatch](https://www.kaggle.com/code/mikelou1/arc-agi2-lb33-89-minimal-perfpatch)), with input/output paths read from environment variables, smallest-first ordering and a 4-GPU starter.
* **Qwen3.8-27B** by the Qwen team (Alibaba), Apache-2.0.
* **Merlin engine and the Qwen3.8-27B W4A16 Merlin checkpoint** by **halt95** ([github.com/halt95/merlin-engine](https://github.com/halt95/merlin-engine)), Apache-2.0, a modified vLLM 0.32 (vLLM project contributors). Its NOTICE file is shipped inside the environment archive.
* The direct-answer prompt is **ARC Prize's benchmarking prompt** ([arcprize/arc-agi-benchmarking](https://github.com/arcprize/arc-agi-benchmarking)).
* The xhigh choice follows **ARC Prize's verified results** for Qwen3.8-27B (xhigh 42.4% vs medium 13.2% on ARC-AGI-2 semi-private).

Everything else (controller, Qwen stage, glibc compatibility patch, merge) is ours and is shared here under Apache-2.0.
"""

HOW = """## How it works (one 11.5-hour run)

```
0:00  ┌ NVARC: test-time LoRA + DFS per puzzle, smallest puzzles first ─────────── 2.5 h
      │   (meanwhile, on CPU: unpack the Merlin environment)
2:30  ├ start 4 Merlin servers (one Qwen3.8-27B W4A16 per L4) ──────────────────── ~15 min
2:45  ├ Qwen xhigh direct answers, one call per test grid, ARC Prize prompt ──────── ~8.5 h
      │   · order: grids NVARC found nothing for first, then by NVARC uncertainty
      │   · up to 80k thinking tokens, shrinking toward 40k if behind schedule
      │   · 2 samples per grid, 4 requests per GPU, temperature 1.0
11:15 └ merge + write submission.json (a valid file exists at every stage) ─────── ~5 min
```

**Inputs to attach:** the competition data; `sorokin/qwen3_4b_grids15_sft139` (Transformers, bfloat16); the utility script `sorokin/pip-install-unsloth-flash-patch`; and two of our notebooks' outputs: `arc-merlin-env` (Merlin 3.0.0 + Python 3.13 + CUDA 13 venv, 4.2 GB) and `arc-merlin-q27-weights` (halt95's Qwen3.8-27B W4A16 Merlin checkpoint, 16 GB). **Accelerator: GPU L4 ×4, internet off, pinned original environment.**

**One trick worth knowing:** Merlin 3.0.0's wheel needs glibc 2.38, but the pinned Kaggle image has 2.35. Its only newer-glibc symbols are the C23 `__isoc23_strtol`/`__isoc23_strtoll`; `src/arc/glibc_compat.py` rebinds them to `strtol`/`strtoll` in place (5 bytes) and refreshes Merlin's build-product hashes.
"""

LESSONS = """## What we learned (so you don't have to)

* **Reasoning effort matters enormously.** Qwen3.8's chat template adds an instruction only for `xhigh` and `low`; `medium` is the worst setting.
* **Give xhigh room to think.** Capped at 41k tokens, Qwen solved 0 of 17 hard public grids; with 100k it solved 2, and it usually needs 60–90k.
* **Typed grids beat code on this budget.** Asking Qwen to write and verify `transform()` programs ran out of thinking budget before finishing.
* **A Qwen "picker" among candidates did not work** (15% vs 19% chance on an injected-truth test).
* **Small public-evaluation validations did not predict the leaderboard.** The public tasks are much harder than the hidden ones, so use them only to check that the pipeline runs.
* **Scores swing ±2–3 between identical runs**, because sampling, `hash()`-seeded augmentations and GPU arithmetic make each run different.
"""

DESCRIPTIONS = {
    'src/arc/__init__.py': 'Package marker.',
    'src/arc/data.py': 'JSON helpers and validation of ARC grids and challenge files.',
    'src/arc/codegen.py': 'Grid formatting, sandboxed program evaluation (used by the optional agent stage), voting and the **safe merge** (`merge_attempts`): NVARC #1 is never dropped.',
    'src/arc/sandbox_runner.py': 'Child-process runner used to execute generated programs safely (agent stage only).',
    'src/arc/repl_tools.py': 'Python tool helpers for the optional agent stage.',
    'src/arc/repl_runner.py': 'Sandboxed REPL used by the optional agent stage.',
    'src/arc/nvarc_public.py': "Reads NVARC's bz2 candidate files and ranks them with the upstream `probmul_3` score; `uncertainty()` orders Qwen's work.",
    'src/arc/processes.py': 'Process-group management so every stage can be stopped cleanly at its deadline.',
    'src/arc/submission.py': 'Submission validation and scoring (scoring is used only in validation runs on public evaluation data).',
    'src/arc/glibc_compat.py': 'Makes Merlin 3.0.0 load on the pinned image (glibc 2.35) by rebinding the two C23 `strtol` symbols in place.',
    'scripts/run_pipeline.py': 'The controller: NVARC → Merlin servers → Qwen direct stage → merge, with time budgets and a valid submission at every stage.',
    'scripts/run_agent_stage.py': 'Optional tool-agent stage (runs only if time is left after the direct stage; normally it is not).',
    'scripts/run_direct_stage.py': 'Qwen xhigh direct answers: ARC Prize prompt, one call per test grid, answer parsing, rescue turn, budget controller.',
    'scripts/run_direct_probe.py': 'Diagnostic harness used during development (not used by the submission run).',
    'configs/pipeline.json': 'All settings in one place (time split, budgets, streams, effort).',
    'references/arcprize_system_prompt.txt': "ARC Prize's benchmarking prompt template (arcprize/arc-agi-benchmarking).",
    'third_party/nvarc_perfpatch/arc_loader.py': 'NVARC (public perfpatch) dataset and augmentation code.',
    'third_party/nvarc_perfpatch/arc_decoder.py': 'NVARC (public perfpatch) candidate decoding and selection code.',
    'third_party/nvarc_perfpatch/arc_solver.py': 'NVARC (public perfpatch) solver: test-time LoRA training, turbo DFS, augmented scoring.',
    'third_party/nvarc_perfpatch/starter.py': 'Our 4-GPU starter for NVARC: smallest-first queue, private flag directory.',
}

RUN = '''import json, os, subprocess, sys
from pathlib import Path
PROJECT = Path("/kaggle/working/arc_project")
RERUN = os.getenv("KAGGLE_IS_COMPETITION_RERUN", "").lower() in {"1", "true", "yes"}
# Normal save run: a short validation on public evaluation tasks. Competition rerun: all hidden tasks, 11.5 hours.
command = [sys.executable, str(PROJECT/"scripts/run_pipeline.py"), "--mode", "competition" if RERUN else "validate",
           "--output", "/kaggle/working/submission.json", "--started-at", str(STARTED_AT)]
if not RERUN:
    command += ["--tasks", "6"]
rc = subprocess.run(command).returncode
print("controller return code", rc)
report = json.load(open("/kaggle/working/pipeline_report.json"))
print(json.dumps({k: v for k, v in report.items() if k != "config"}, indent=1)[:6000])
assert os.path.getsize("/kaggle/working/submission.json") > 0
'''


def md(text):
    return {'cell_type': 'markdown', 'metadata': {}, 'source': text.splitlines(keepends=True)}


def code(text):
    return {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [], 'source': text.splitlines(keepends=True)}


def main(slug='arc-agi-2-nvarc-qwen38-xhigh-hybrid'):
    files = sorted(str(p.relative_to(CODE)) for p in CODE.rglob('*') if p.is_file())
    missing = set(DESCRIPTIONS) - set(files)
    unknown = set(files) - set(DESCRIPTIONS)
    if missing or unknown:
        raise SystemExit(f'description mismatch: missing={missing} unknown={unknown}')
    cells = [md(INTRO), md(CREDITS), md(HOW), md(LESSONS),
             md('## Setup'),
             code('import time\nSTARTED_AT = time.time()  # the controller budgets 11.5 h from here\n'),
             code('!pip uninstall -y tensorflow  # same environment workaround as the public NVARC notebook\n'),
             code('import os\nfor d in sorted({os.path.dirname(f) for f in %r}):\n    os.makedirs(os.path.join("/kaggle/working/arc_project", d), exist_ok=True)\n' % files),
             md('## Source code\n\nEach file below is written to `/kaggle/working/arc_project/`. They are exactly the files of the 33.19 submission.')]
    groups = [('### Settings', ['configs/pipeline.json', 'references/arcprize_system_prompt.txt']),
              ('### Controller and Qwen stages', ['scripts/run_pipeline.py', 'scripts/run_direct_stage.py',
                                                  'scripts/run_agent_stage.py', 'scripts/run_direct_probe.py']),
              ('### Library', [f for f in files if f.startswith('src/')]),
              ('### NVARC (public perfpatch solver, credited above)', [f for f in files if f.startswith('third_party/')])]
    for title, group in groups:
        cells.append(md(title))
        for name in group:
            cells.append(md(f'**`{name}`**: {DESCRIPTIONS[name]}'))
            cells.append(code(f'%%writefile /kaggle/working/arc_project/{name}\n' + (CODE/name).read_text()))
    cells += [md('## Run\n\nOne cell runs the whole pipeline. In the competition rerun it solves all hidden tasks; in a normal save run it does a short validation on public evaluation tasks.'),
              code(RUN)]
    nb = {'nbformat': 4, 'nbformat_minor': 5,
          'metadata': {'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}}, 'cells': cells}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/'notebook.ipynb').write_text(json.dumps(nb, indent=1))
    meta = {'id': f'adityakumarrai0401/{slug}', 'title': 'ARC-AGI-2 NVARC Qwen38 Xhigh Hybrid', 'code_file': 'notebook.ipynb',
            'language': 'python', 'kernel_type': 'notebook', 'is_private': True, 'enable_gpu': True, 'enable_tpu': False,
            'enable_internet': False, 'machine_shape': 'NvidiaL4', 'docker_image': IMAGE, 'docker_image_pinning_type': 'original',
            'dataset_sources': [], 'competition_sources': ['arc-prize-2026-arc-agi-2'],
            'kernel_sources': ['sorokin/pip-install-unsloth-flash-patch', 'adityakumarrai0401/arc-merlin-env',
                               'adityakumarrai0401/arc-merlin-q27-weights'],
            'model_sources': ['sorokin/qwen3_4b_grids15_sft139/Transformers/bfloat16/1']}
    (OUT/'kernel-metadata.json').write_text(json.dumps(meta, indent=1))
    print({'cells': len(cells), 'files': len(files), 'out': str(OUT)})


if __name__ == '__main__':
    main()
