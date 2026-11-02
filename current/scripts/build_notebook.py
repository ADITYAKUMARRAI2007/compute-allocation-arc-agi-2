"""Create a self-contained offline Kaggle notebook from the reviewed source.

Only an explicit list of our own source directories is embedded. Competition solutions, credentials, models and local job payloads are
excluded. The generated notebook still needs a real GPU smoke run.
"""
import argparse
import base64
import hashlib
import io
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def cell(source, cell_id, kind='code'):
    value = {'cell_type': kind, 'id': cell_id, 'metadata': {}, 'source': source}
    if kind == 'code':
        value.update(execution_count=None, outputs=[])
    return value


def bundle_source():
    buffer = io.BytesIO()
    manifest = {}
    paths = []
    for directory in ['src/arc', 'scripts', 'tests', 'configs']:
        for path in sorted((ROOT/directory).rglob('*')):
            if path.is_file() and '__pycache__' not in path.parts and path.suffix in {'.py', '.json'}:
                paths.append((path, str(path.relative_to(ROOT))))
    paths.append((ROOT/'README.md', 'README.md'))
    with zipfile.ZipFile(buffer, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for path, relative in paths:
            data = path.read_bytes()
            archive.writestr(relative, data)
            manifest[relative] = hashlib.sha256(data).hexdigest()
    return buffer.getvalue(), manifest


def build(owner, output_dir, nonrerun_mode='smoke', accelerator=True):
    if nonrerun_mode not in {'smoke', 'full_validation', 'commit_preflight'}:
        raise ValueError('Unknown ordinary-commit mode')
    archive, files = bundle_source()
    encoded = base64.b64encode(archive).decode()
    digest = hashlib.sha256(archive).hexdigest()
    runtime = json.loads((ROOT/'configs/kaggle_runtime.json').read_text())
    setup = '''import base64, hashlib, io, json, os, sys, tempfile, time, zipfile
from pathlib import Path
NOTEBOOK_STARTED_AT = time.time()
RERUN = os.getenv("KAGGLE_IS_COMPETITION_RERUN", "").lower() in {"1", "true", "yes"}
'''
    setup += f'MODE = os.getenv("ARC_MODE", "competition" if RERUN else {nonrerun_mode!r})\n'
    setup += '''PREFLIGHT_ONLY = MODE == "commit_preflight"
if RERUN and PREFLIGHT_ONLY:
    raise ValueError("Commit preflight cannot replace competition scoring")
EFFECTIVE_MODE = "competition" if PREFLIGHT_ONLY else MODE
'''
    setup += f'payload = base64.b64decode({encoded!r})\nassert hashlib.sha256(payload).hexdigest() == {digest!r}\n'
    setup += '''PROJECT = Path(tempfile.mkdtemp(prefix="arc-project-", dir="/kaggle/working"))
with zipfile.ZipFile(io.BytesIO(payload)) as archive:
    for name in archive.namelist():
        assert not Path(name).is_absolute() and ".." not in Path(name).parts
    archive.extractall(PROJECT)
sys.path.insert(0, str(PROJECT/"src"))
from arc.hybrid import HybridConfig
from arc.data import read_json, write_json
from arc.submission import validate_submission
sys.path.insert(0, str(PROJECT/"scripts"))
from run_hybrid import run_config, resolve_input, initial_submission
SMOKE_LIMIT = 4 if EFFECTIVE_MODE == "smoke" else None
config = run_config(HybridConfig.from_dict(read_json(PROJECT/"configs/hybrid.json")), EFFECTIVE_MODE, SMOKE_LIMIT, RERUN)
challenge_path = resolve_input(None, EFFECTIVE_MODE)
config.validate(rerun=RERUN, smoke_limit=SMOKE_LIMIT, challenge_path=challenge_path)
challenges = read_json(challenge_path)
write_json("/kaggle/working/submission.json", initial_submission(challenges))
print({"mode": MODE, "python": sys.version, "tasks":len(challenges), "outputs":sum(len(t["test"]) for t in challenges.values())}, flush=True)
'''
    preflight = '''import subprocess
test_env = dict(os.environ, PYTHONPATH=str(PROJECT/"src"))
subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-q"],
               cwd=PROJECT, env=test_env, check=True, timeout=90)
'''
    run = '''from arc.processes import ManagedProcess, stop_registered_groups
command = [sys.executable, PROJECT/"scripts/run_hybrid.py", "--mode", MODE,
           "--output", "/kaggle/working/submission.json",
           "--started-at", str(NOTEBOOK_STARTED_AT)]
if SMOKE_LIMIT is not None:
    command += ["--smoke-limit", str(SMOKE_LIMIT)]
driver_log = Path("/kaggle/working/hybrid_controller.log")
driver = ManagedProcess(command, driver_log, cwd=PROJECT)
read_bytes = 0
hard_deadline = NOTEBOOK_STARTED_AT + config.total_seconds
try:
    while driver.process.poll() is None and time.time() < hard_deadline:
        if driver_log.is_file():
            with driver_log.open() as f:
                f.seek(read_bytes)
                chunk = f.read()
                read_bytes = f.tell()
            if chunk:
                print(chunk, end="", flush=True)
        time.sleep(min(5, max(.01, hard_deadline-time.time())))
finally:
    driver.stop()
    stop_registered_groups("/kaggle/working/hybrid_processes.json")
if driver_log.is_file():
    with driver_log.open() as f:
        f.seek(read_bytes)
        print(f.read(), end="", flush=True)
validate_submission(challenges, read_json("/kaggle/working/submission.json"))
print({"valid_submission":True,"controller_return_code":driver.process.returncode,"elapsed_seconds":time.time()-NOTEBOOK_STARTED_AT},flush=True)
if MODE == "smoke" and driver.process.returncode != 0:
    raise RuntimeError("GPU smoke failed; valid fallback and logs retained. Do not treat this as a verified solver.")
'''
    run = '''if PREFLIGHT_ONLY:
    subprocess.run([sys.executable, PROJECT/"scripts/preflight_hybrid.py", "--challenges", challenge_path,
                    "--output-root", "/kaggle/working/commit_preflight"], cwd=PROJECT, env=test_env,
                   check=True, timeout=90)
    validate_submission(challenges, read_json("/kaggle/working/submission.json"))
    print({"commit_preflight_only": True, "gpu_inference": False,
           "scoring_rerun_mode": "competition", "scoring_total_seconds": config.total_seconds}, flush=True)
else:
''' + ''.join('    '+line+'\n' for line in run.splitlines())
    description = ('The ordinary commit runs CPU validation and writes a format-only placeholder. '
                   'Scoring reruns execute the full 11.5-hour hybrid on the supplied test challenges.'
                   if nonrerun_mode == 'commit_preflight' else
                   'The ordinary run is a bounded GPU smoke test; scoring reruns require the full competition configuration.')
    nb = {'nbformat': 4, 'nbformat_minor': 5,
          'metadata': {'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}},
          'cells': [cell('# Sequential NVARC → direct-grid Qwen3.8 FP8\n\nOffline inference. '
                         + description+' '
                         'All code is our own; the NVARC checkpoint and Qwen weights are attached models. GPU correctness and accuracy require execution.',
                         'description', 'markdown'), cell(setup, 'load-reviewed-source'),
                    cell(preflight, 'cpu-preflight'), cell(run, 'sequential-model-stages')]}
    slug = 'arc-nvarc-qwen38-hybrid-smoke' if nonrerun_mode == 'smoke' else 'arc-nvarc-qwen38-hybrid-validation'
    title = 'ARC NVARC Qwen38 Hybrid Smoke' if nonrerun_mode == 'smoke' else 'ARC NVARC Qwen38 Hybrid Validation'
    if nonrerun_mode == 'commit_preflight':
        slug, title = 'arc-nvarc-qwen38-hybrid', 'ARC NVARC Qwen38 Hybrid'
    metadata = {'id': owner+'/'+slug, 'title': title, 'code_file': 'hybrid.ipynb', 'language': 'python',
                'kernel_type': 'notebook', 'is_private': True, 'enable_gpu': bool(accelerator),
                'enable_tpu': False, 'enable_internet': False, 'machine_shape': 'NvidiaL4' if accelerator else '',
                'docker_image': runtime['docker_image'], 'docker_image_pinning_type': 'original',
                'dataset_sources': [runtime['qwen_dataset']],
                'kernel_sources': [runtime['wheel_source']],
                'competition_sources': ['arc-prize-2026-arc-agi-2'], 'model_sources': [runtime['nvarc_model']]}
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output/'hybrid.ipynb').write_text(json.dumps(nb, indent=2))
    (output/'kernel-metadata.json').write_text(json.dumps(metadata, indent=2))
    (output/'source-manifest.json').write_text(json.dumps({'archive_sha256': digest, 'files': files}, indent=2))
    print({'notebook': str(output/'hybrid.ipynb'), 'source_files': len(files), 'archive_bytes': len(archive),
           'internet': False, 'gpu_smoke_executed': False})
    return nb, metadata


def build_probe(owner, output_dir, probe_args):
    """GPU diagnostic notebook for our NVARC stage alone (never a competition submission)."""
    archive, files = bundle_source()
    encoded = base64.b64encode(archive).decode()
    digest = hashlib.sha256(archive).hexdigest()
    runtime = json.loads((ROOT/'configs/kaggle_runtime.json').read_text())
    source = f'''import base64, hashlib, io, os, subprocess, sys, tempfile, zipfile
from pathlib import Path
assert not os.getenv("KAGGLE_IS_COMPETITION_RERUN"), "diagnostic notebook"
payload = base64.b64decode({encoded!r})
assert hashlib.sha256(payload).hexdigest() == {digest!r}
PROJECT = Path(tempfile.mkdtemp(prefix="arc-project-", dir="/kaggle/working"))
with zipfile.ZipFile(io.BytesIO(payload)) as archive:
    archive.extractall(PROJECT)
subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-q"], cwd=PROJECT,
               env=dict(os.environ, PYTHONPATH=str(PROJECT/"src")), check=True, timeout=120)
subprocess.run([sys.executable, PROJECT/"scripts/run_nvarc_probe.py", *{[str(a) for a in probe_args]!r}],
               cwd=PROJECT, check=True)
'''
    nb = {'nbformat': 4, 'nbformat_minor': 5,
          'metadata': {'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}},
          'cells': [cell('# NVARC stage probe\n\nOur own LoRA/DFS/rescoring implementation on public evaluation tasks.',
                         'description', 'markdown'), cell(source, 'probe')]}
    metadata = {'id': owner+'/arc-own-nvarc-probe', 'title': 'ARC Own NVARC Probe', 'code_file': 'probe.ipynb',
                'language': 'python', 'kernel_type': 'notebook', 'is_private': True, 'enable_gpu': True,
                'enable_tpu': False, 'enable_internet': False, 'machine_shape': 'NvidiaL4',
                'docker_image': runtime['docker_image'], 'docker_image_pinning_type': 'original',
                'dataset_sources': [runtime['qwen_dataset']], 'kernel_sources': [runtime['wheel_source']],
                'competition_sources': ['arc-prize-2026-arc-agi-2'], 'model_sources': [runtime['nvarc_model']]}
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output/'probe.ipynb').write_text(json.dumps(nb, indent=2))
    (output/'kernel-metadata.json').write_text(json.dumps(metadata, indent=2))
    (output/'source-manifest.json').write_text(json.dumps({'archive_sha256': digest, 'files': files}, indent=2))
    print({'notebook': str(output/'probe.ipynb'), 'source_files': len(files), 'archive_bytes': len(archive)})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--owner', default='adityakumarrai0401')
    parser.add_argument('--output', default='notebooks/hybrid_smoke')
    parser.add_argument('--mode', choices=['smoke', 'full_validation', 'commit_preflight', 'nvarc_probe'], default='smoke')
    args, extra = parser.parse_known_args()
    extra = [a for a in extra if a != '--']
    if args.mode == 'nvarc_probe':
        build_probe(args.owner, args.output, extra)
    elif extra:
        parser.error(f'unrecognized arguments: {extra}')
    else:
        build(args.owner, args.output, args.mode)


if __name__ == '__main__':
    main()
