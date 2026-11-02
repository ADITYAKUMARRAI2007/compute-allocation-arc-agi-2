"""Build the competition notebook: public NVARC → Flash-Next tool agent → safe merge.

Commit run (no rerun flag): a small public-eval validation of the full pipeline.
Scoring rerun: all hidden tasks with the 11.5-hour budget. Offline; vLLM 0.32 comes from
the Python 3.11 wheelhouse notebook, NVARC's Unsloth from Sorokin's utility script.
"""
import argparse
import base64
import hashlib
import io
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = ['src/arc/__init__.py', 'src/arc/data.py', 'src/arc/codegen.py', 'src/arc/sandbox_runner.py',
         'src/arc/repl_tools.py', 'src/arc/repl_runner.py', 'src/arc/nvarc_public.py', 'src/arc/hybrid.py', 'src/arc/processes.py',
         'src/arc/submission.py', 'src/arc/glibc_compat.py', 'scripts/run_pipeline.py', 'scripts/run_agent_stage.py', 'scripts/run_direct_stage.py', 'scripts/run_direct_probe.py', 'configs/pipeline.json', 'references/arcprize_system_prompt.txt', 'references/pick_test_set.json',
         'third_party/nvarc_perfpatch/arc_loader.py', 'third_party/nvarc_perfpatch/arc_decoder.py',
         'third_party/nvarc_perfpatch/arc_solver.py', 'third_party/nvarc_perfpatch/starter.py']
IMAGE = 'gcr.io/kaggle-private-byod/python@sha256:320043e14c68293f1c946585b9257123385205a58af4b94b17d31868cae4e868'


def cell(source, kind='code'):
    lines = source.splitlines(keepends=True)
    if kind == 'markdown':
        return {'cell_type': 'markdown', 'metadata': {}, 'source': lines}
    return {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [], 'source': lines}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--owner', default='adityakumarrai0401')
    parser.add_argument('--slug', default='arc-nvarc-flashnext-hybrid')
    parser.add_argument('--output', default=str(ROOT/'notebooks/hybrid_flashnext'))
    parser.add_argument('--validation-tasks', type=int, default=12)
    parser.add_argument('--title', default='ARC NVARC FlashNext Hybrid')
    parser.add_argument('--probe', default='', help='run scripts/run_direct_probe.py with these extra args instead of the pipeline')
    args = parser.parse_args()
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as archive:
        for name in FILES:
            archive.write(ROOT/name, name)
    payload = buffer.getvalue()
    digest = hashlib.sha256(payload).hexdigest()
    start = 'import time\nSTARTED_AT = time.time()\n'
    env = '!pip uninstall -y tensorflow\n'  # same environment workaround as the public NVARC notebook
    unpack = f'''import base64, hashlib, io, os, sys, zipfile
from pathlib import Path
payload = base64.b64decode({base64.b64encode(payload).decode()!r})
assert hashlib.sha256(payload).hexdigest() == {digest!r}
PROJECT = Path("/kaggle/working/arc_project")
zipfile.ZipFile(io.BytesIO(payload)).extractall(PROJECT)
print(sorted(str(p.relative_to(PROJECT)) for p in PROJECT.rglob("*.py")))
'''
    run = f'''import json, os, subprocess, sys
RERUN = os.getenv("KAGGLE_IS_COMPETITION_RERUN", "").lower() in {{"1", "true", "yes"}}
command = [sys.executable, str(PROJECT/"scripts/run_pipeline.py"), "--mode", "competition" if RERUN else "validate",
           "--output", "/kaggle/working/submission.json", "--started-at", str(STARTED_AT)]
if not RERUN:
    command += ["--tasks", "{args.validation_tasks}"]
rc = subprocess.run(command).returncode
print("controller return code", rc)
report = json.load(open("/kaggle/working/pipeline_report.json"))
print(json.dumps({{k: v for k, v in report.items() if k != "config"}}, indent=1)[:6000])
assert os.path.getsize("/kaggle/working/submission.json") > 0
'''
    if args.probe:
        run = f'''import subprocess, sys
rc = subprocess.run([sys.executable, str(PROJECT/"scripts/run_direct_probe.py")] + {args.probe.split()!r}).returncode
print("probe return code", rc)
'''
    nb = {'nbformat': 4, 'nbformat_minor': 5,
          'metadata': {'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}},
          'cells': [cell('# ARC-AGI-2: public NVARC (half cost) → Qwen3.8-27B on Merlin (4×L4): xhigh direct answers, then tool agent → safe merge\n\n'
                         'NVARC (public perfpatch code, Sorokin & Puget) runs first and writes a full submission. '
                         'The Qwen3.8-27B agent (Merlin engine, one instance per L4) then inspects tasks with a python tool and submits programs that are '
                         'verified on the demonstrations; NVARC\'s best answer is never dropped.', 'markdown'),
                    cell(start), cell(env), cell(unpack), cell(run)]}
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    (out/'hybrid.ipynb').write_text(json.dumps(nb, indent=1))
    meta = {'id': f'{args.owner}/{args.slug}', 'title': args.title, 'code_file': 'hybrid.ipynb',
            'language': 'python', 'kernel_type': 'notebook', 'is_private': True, 'enable_gpu': True,
            'enable_tpu': False, 'enable_internet': False, 'machine_shape': 'NvidiaL4', 'docker_image': IMAGE,
            'dataset_sources': [],
            'kernel_sources': ['sorokin/pip-install-unsloth-flash-patch', f'{args.owner}/arc-merlin-env',
                               f'{args.owner}/arc-merlin-q27-weights'],
            'competition_sources': ['arc-prize-2026-arc-agi-2'],
            'model_sources': ['sorokin/qwen3_4b_grids15_sft139/Transformers/bfloat16/1']}
    (out/'kernel-metadata.json').write_text(json.dumps(meta, indent=1))
    print({'notebook': str(out/'hybrid.ipynb'), 'payload_bytes': len(payload), 'sha256': digest[:12]})


if __name__ == '__main__':
    main()
