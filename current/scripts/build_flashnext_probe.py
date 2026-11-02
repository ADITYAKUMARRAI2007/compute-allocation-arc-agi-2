"""Build the Kaggle 4xL4 Flash-Next probe notebook (Test 2: fit, speed, accuracy at L4 speed).

Diagnostic only, never a competition submission: internet on, pip installs vLLM.
The harness files are copied verbatim from src/ and scripts/.
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IDS = ['269e22fb', '5545f144', '80a900e0', '8698868d', 'a32d8b75', 'e3721c99', '221dfab4', '3a25b0d8', '97d7923e',
       '9bbf930d', '8b9c3697', '71e489b6', 'd59b0160', '8f215267', '8b7bacbf', 'b9e38dc0', 'd35bdbdc', 'cbebaa4b',
       '7ed72f31', 'c7f57c3e']
FILES = ['src/arc/__init__.py', 'src/arc/data.py', 'src/arc/codegen.py', 'src/arc/sandbox_runner.py',
         'src/arc/repl_tools.py', 'src/arc/repl_runner.py', 'scripts/run_agent_stage.py']


def cell(source, kind='code'):
    lines = source.splitlines(keepends=True)
    if kind == 'markdown':
        return {'cell_type': 'markdown', 'metadata': {}, 'source': lines}
    return {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [], 'source': lines}


def build(args):
    files = {f: (ROOT/f).read_text() for f in FILES}
    raw = ROOT/'data/raw'
    ch = json.loads((raw/'arc-agi_evaluation_challenges.json').read_text())
    so = json.loads((raw/'arc-agi_evaluation_solutions.json').read_text())
    tasks_json = json.dumps({'challenges': {t: ch[t] for t in IDS}, 'solutions': {t: so[t] for t in IDS}})
    setup = f'''import json, os, shutil, subprocess, sys, time, glob
T0 = time.time()
HARD_STOP = T0 + {args.hard_stop_minutes}*60
FILES = {json.dumps(files)}
for name, text in FILES.items():
    path = "/kaggle/working/arc/" + name
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "w").write(text)
print(subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; free -g | head -2; nproc; df -h /kaggle/tmp /kaggle/working | tail -2", shell=True, capture_output=True, text=True).stdout)
ram = os.sysconf("SC_PAGE_SIZE")*os.sysconf("SC_PHYS_PAGES")/1e9
REPORT = {{"host_ram_gb": round(ram), "cpus": os.cpu_count()}}
print(REPORT)
assert "L4" in subprocess.run("nvidia-smi -L", shell=True, capture_output=True, text=True).stdout, "not an L4 machine"
assert ram > 115, "Host RAM too small for the 102 GB BF16 PLE table; stop here"
'''
    install = f'''t = time.time()
wheels = os.path.dirname(glob.glob("/kaggle/input/**/manifest_vllm032.json", recursive=True)[0])
r = subprocess.run(f'pip install -q --no-index --find-links {{wheels}} "vllm=={args.vllm}"', shell=True, capture_output=True, text=True)
print(r.stdout[-1500:], r.stderr[-3000:]); assert r.returncode == 0, "offline vLLM install failed"
# The image's torchaudio/torchvision are built for CUDA 12.8; vLLM 0.32's torch is CUDA 13.0. Use the matching wheels.
extra = [w for w in glob.glob(wheels + "/*.whl") if os.path.basename(w).startswith(("torchaudio-", "torchvision-"))]
r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", "--force-reinstall", *extra],
                   capture_output=True, text=True)
print([os.path.basename(w) for w in extra], r.returncode, r.stderr[-800:])
print(subprocess.run([sys.executable, "-c", "import torch, torchaudio, torchvision; print(torch.__version__, torchaudio.__version__, torchvision.__version__)"],
                     capture_output=True, text=True).stdout)
REPORT["vllm"] = subprocess.run([sys.executable, "-c", "import vllm;print(vllm.__version__)"], capture_output=True, text=True).stdout.strip()
REPORT["install_seconds"] = round(time.time()-t); print(REPORT)
MODEL = next(os.path.dirname(p) for p in glob.glob("/kaggle/input/**/config.json", recursive=True)
             if "Qwen4Exp" in open(p).read())
print("model:", MODEL)
TASKS = {tasks_json}
ch, so = TASKS["challenges"], TASKS["solutions"]
IDS = {IDS!r}
json.dump({{t: ch[t] for t in IDS}}, open("/kaggle/working/arc/challenges.json", "w"))
json.dump({{"challenges": {{t: ch[t] for t in IDS}}, "solutions": {{t: so[t] for t in IDS}}}}, open("/kaggle/working/arc/tasks.json", "w"))
json.dump(IDS, open("/kaggle/working/arc/order.json", "w"))
'''
    server = f'''import urllib.request, re
CONFIGS = {json.dumps(args.configs)}
# FlashInfer JIT links with -lcuda; Kaggle ships only libcuda.so.1, so expose it as libcuda.so.
LINKDIR = "/kaggle/tmp/cudalink"; os.makedirs(LINKDIR, exist_ok=True)
lib = next((l.split("=>")[1].strip() for l in subprocess.run("ldconfig -p", shell=True, capture_output=True, text=True).stdout.splitlines()
            if "libcuda.so.1 " in l and "=>" in l), None) or next(iter(glob.glob("/usr/local/nvidia/lib64/libcuda.so.1") + glob.glob("/usr/lib/x86_64-linux-gnu/libcuda.so.1")), None)
print("libcuda:", lib)
if lib and not os.path.exists(LINKDIR + "/libcuda.so"):
    os.symlink(lib, LINKDIR + "/libcuda.so")
def start(extra, tag):
    cmd = ["vllm", "serve", MODEL, "--served-model-name", "arc-qwen", "--port", "8000",
           "--max-model-len", "{args.max_model_len}", "--gpu-memory-utilization", "0.95", "--kv-cache-dtype", "fp8",
           "--max-num-seqs", "{args.streams}", "--reasoning-parser", "qwen3", "--enable-auto-tool-choice",
           "--tool-call-parser", "qwen3_coder"] + extra
    env = dict(os.environ, VLLM_ENGINE_READY_TIMEOUT_S="1800", VLLM_USE_FLASHINFER_SAMPLER="0",
               LIBRARY_PATH=LINKDIR + ":" + os.environ.get("LIBRARY_PATH", ""))
    return subprocess.Popen(cmd, stdout=open(f"/kaggle/working/vllm_{{tag}}.log", "w"), stderr=subprocess.STDOUT,
                            env=env, start_new_session=True)
def ready(proc, limit):
    t = time.time()
    while time.time()-t < limit and time.time() < HARD_STOP:
        if proc.poll() is not None: return False
        try:
            if "arc-qwen" in urllib.request.urlopen("http://127.0.0.1:8000/v1/models", timeout=5).read().decode(): return True
        except Exception: pass
        time.sleep(10)
    return False
server, REPORT["attempts"] = None, []
for tag, extra in CONFIGS.items():
    t = time.time(); proc = start(extra, tag)
    ok = ready(proc, 2400 if not REPORT["attempts"] else 1500)
    log = open(f"/kaggle/working/vllm_{{tag}}.log").read()
    REPORT["attempts"].append({{"config": tag, "ok": ok, "seconds": round(time.time()-t),
                               "load": re.findall(r"Model loading took[^\\n]*", log)[:1],
                               "kv": re.findall(r"(?:GPU KV cache size|Maximum concurrency)[^\\n]*", log)[:2],
                               "tail": "" if ok else log[-1500:]}})
    print(REPORT["attempts"][-1])
    if ok:
        server, REPORT["server_config"] = proc, tag; break
    try:
        os.killpg(proc.pid, 9)
    except ProcessLookupError:
        pass
    subprocess.run("pkill -9 -f EngineCore; pkill -9 -f 'vllm serve'", shell=True); time.sleep(30)
assert server, "no configuration started"
'''
    run = f'''deadline = min(HARD_STOP - 300, time.time() + {args.harness_minutes}*60)
r = subprocess.run([sys.executable, "/kaggle/working/arc/scripts/run_agent_stage.py", "--challenges", "/kaggle/working/arc/challenges.json",
                    "--order", "/kaggle/working/arc/order.json", "--deadline", str(deadline), "--output", "/kaggle/working/results.json",
                    "--telemetry", "/kaggle/working/telemetry.jsonl", "--streams", "{args.streams}", "--attempts", "2",
                    "--think-tokens", "12288", "--turn-tokens", "16384", "--attempt-tokens", "100000",
                    "--effort", "{args.effort}", "--temperature", "0.7", "--min-launch-seconds", "300",
                    "--context-tokens", "{args.context_tokens}", "--turn-timeout", "2400"], capture_output=True, text=True)
print(r.stdout[-2000:], r.stderr[-2000:])
sys.path.insert(0, "/kaggle/working/arc/src")
from arc.codegen import vote
data = json.load(open("/kaggle/working/arc/tasks.json")); res = json.load(open("/kaggle/working/results.json"))
score = 0
for t, answers in data["solutions"].items():
    v = res.get(t, {{}}).get("verified") or []
    score += sum(bool(vote(v, i)) and vote(v, i)[0] == a for i, a in enumerate(answers))/len(answers)
log = open(f"/kaggle/working/vllm_{{REPORT['server_config']}}.log").read()
gen = sorted(float(x) for x in re.findall(r"Avg generation throughput: ([\\d.]+)", log) if float(x) > 1)
run = sorted(int(x) for x in re.findall(r"Running: (\\d+) reqs", log)); pc = re.findall(r"Prefix cache hit rate: ([\\d.]+)%", log)
REPORT.update(running_median=run[len(run)//2] if run else None, prefix_hit_last=pc[-1] if pc else None,
              kv_line=re.findall(r"GPU KV cache size[^\\n]*", log)[:1])
REPORT.update(summary=json.loads(r.stdout.strip().splitlines()[-1]) if r.stdout.strip() else None,
              score_pct=round(100*score/len(IDS), 1), verified_tasks=sum(bool(v.get("verified")) for v in res.values()),
              decode_tps_median=gen[len(gen)//2] if gen else None, decode_tps_max=gen[-1] if gen else None,
              elapsed_minutes=round((time.time()-T0)/60, 1))
json.dump(REPORT, open("/kaggle/working/probe_report.json", "w"), indent=1)
print(json.dumps(REPORT, indent=1))
os.killpg(server.pid, 9)
'''
    nb = {'nbformat': 4, 'nbformat_minor': 5,
          'metadata': {'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}},
          'cells': [cell('# Flash-Next 4xL4 probe (diagnostic, not a submission)\n\nFit, speed and accuracy of '
                         'Qwen3.8-Flash-Next W4A16 + our verify harness on 20 public-eval tasks.', 'markdown'),
                    cell(setup), cell(install), cell(server), cell(run)]}
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    (out/'probe.ipynb').write_text(json.dumps(nb, indent=1))
    meta = {'id': f'{args.owner}/arc-flashnext-l4-probe', 'title': 'ARC FlashNext L4 Probe', 'code_file': 'probe.ipynb',
            'language': 'python', 'kernel_type': 'notebook', 'is_private': True, 'enable_gpu': True,
            'enable_tpu': False, 'enable_internet': False, 'machine_shape': 'NvidiaL4',
            'dataset_sources': [], 'kernel_sources': [f'{args.owner}/arc-vllm032-wheelhouse'],
            'competition_sources': ['arc-prize-2026-arc-agi-2'],
            'model_sources': ['dfranzen/intel-qwen3.8-flash-next-w4a16-autoround/Transformers/default/1']}
    (out/'kernel-metadata.json').write_text(json.dumps(meta, indent=1))
    print({'notebook': str(out/'probe.ipynb'), 'configs': list(args.configs)})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--owner', default='adityakumarrai0401')
    parser.add_argument('--output', default=str(ROOT/'notebooks/flashnext_probe'))
    parser.add_argument('--vllm', default='0.32.0')
    parser.add_argument('--max-model-len', type=int, default=32768)
    parser.add_argument('--streams', type=int, default=12)
    parser.add_argument('--max-tokens', type=int, default=32768)
    parser.add_argument('--effort', default='medium')
    parser.add_argument('--harness-minutes', type=int, default=45)
    parser.add_argument('--context-tokens', type=int, default=24000)
    parser.add_argument('--hard-stop-minutes', type=int, default=110)
    parser.add_argument('--spec', type=int, default=3, help='MTP speculative tokens for the first config; 0 disables')
    args = parser.parse_args()
    rcfg = ['--reasoning-config', json.dumps({'reasoning_start_str': '<think>', 'reasoning_end_str': '</think>'})]
    ep = ['--tensor-parallel-size', '4', '--enable-expert-parallel']
    # Test-2 lessons: KV was 91% full (134k tokens), ~7 running, prefix hits 0%. Skip the vision tower and
    # shorten contexts so more conversations fit and cached prefixes survive.
    lmo = ['--language-model-only']
    # 0.97 + no prefill cap OOMed on the first request (512 MiB activation); keep 0.95 and cap batch tokens.
    cap = ['--max-num-batched-tokens', '4096']
    args.configs = {'ep_lmo_prefix': ep + rcfg + lmo + cap + ['--enable-prefix-caching'],
                    'ep_lmo_prefix_eager': ep + rcfg + lmo + cap + ['--enable-prefix-caching', '--enforce-eager']}
    build(args)


if __name__ == '__main__':
    main()
