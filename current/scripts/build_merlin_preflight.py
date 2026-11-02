"""CPU-only preflight of the Merlin env on the pinned competition image (no GPU quota).

Checks everything that does not need a GPU, exactly as run_pipeline.py will do it:
unpack → glibc patch → full-env scan for anything else needing a newer glibc → import the
CUDA extensions → host/CUDA toolchain versions and a C++20 nvcc compile (FlashInfer JIT
path) → Merlin launcher checks with SERVE_PRINT_ENV_AND_EXIT=1.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IMAGE = 'gcr.io/kaggle-private-byod/python@sha256:320043e14c68293f1c946585b9257123385205a58af4b94b17d31868cae4e868'


def cell(source):
    return {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [],
            'source': source.splitlines(keepends=True)}


def main(owner='adityakumarrai0401', slug='arc-merlin-preflight'):
    patcher = (ROOT/'src/arc/glibc_compat.py').read_text()
    setup = f'''import glob, json, os, subprocess, time
from pathlib import Path
open("/kaggle/working/glibc_compat.py", "w").write({patcher!r})
ROOT = Path("/kaggle/tmp/merlin-engine"); PY = ROOT/"venv/bin/python"
ENV = {{k: v for k, v in os.environ.items() if not k.startswith(("PYTHON", "VIRTUAL_ENV", "UNSLOTH")) and k not in ("CUDA_HOME", "CUDA_PATH")}}
ENV.update(PATH=f"{{ROOT}}/venv/bin:" + os.environ["PATH"], PYTHONNOUSERSITE="1", HF_HUB_OFFLINE="1")
RESULTS = {{}}
def sh(name, cmd, required=True):
    t = time.time(); r = subprocess.run(cmd, shell=True, capture_output=True, text=True, env=ENV, executable="/bin/bash")
    out = (r.stdout + r.stderr).strip()
    RESULTS[name] = {{"ok": r.returncode == 0, "seconds": round(time.time()-t), "tail": out[-1500:]}}
    print(f"== {{name}} rc={{r.returncode}} {{time.time()-t:.0f}}s\\n{{out[-3000:]}}\\n", flush=True)
    if required and r.returncode:
        json.dump(RESULTS, open("/kaggle/working/preflight.json", "w"), indent=1)
        raise SystemExit(f"preflight failed at {{name}}")
    return out
'''
    checks = '''tar = glob.glob("/kaggle/input/**/merlin_env.tar.gz", recursive=True)
weights = [Path(p).parent for p in glob.glob("/kaggle/input/**/model-mtp.safetensors", recursive=True)]
print(tar, weights)
sh("versions", "ldd --version | head -1; cc --version | head -1; c++ --version | head -1; nproc; free -g | head -2")
sh("unpack", f"rm -rf {ROOT} && mkdir -p /kaggle/tmp && tar -xzf {tar[0]} -C /kaggle/tmp")
sh("glibc_patch", f"{PY} -I /kaggle/working/glibc_compat.py {ROOT}")
# A CPU machine has no libcuda.so.1, so the CUDA extensions cannot finish loading here; the check is that the
# loader gets past glibc (to libcuda) and that nothing else in the env still needs a newer glibc.
imp = sh("import_extensions", f'{PY} -I -c "import torch, vllm, vllm._C_stable_libtorch, vllm._moe_C_stable_libtorch"', required=False)
RESULTS["import_extensions"]["ok"] = RESULTS["import_extensions"]["ok"] or ("libcuda.so.1" in imp and "GLIBC" not in imp)
assert RESULTS["import_extensions"]["ok"], imp[-500:]
nvcc = sh("find_nvcc", f"ls {ROOT}/venv/bin/nvcc 2>/dev/null || find {ROOT}/venv -path '*bin/nvcc' -type f | head -1").splitlines()[-1]
sh("nvcc_version", f"{nvcc} --version | tail -2")
open("/kaggle/working/t.cu", "w").write("#include <concepts>\\n#include <span>\\ntemplate<std::integral T> __global__ void k(T* x){x[threadIdx.x]+=1;}\\n"
                                       "template __global__ void k<int>(int*);\\nint main(){return 0;}\\n")
sh("nvcc_cxx20_sm89", f"cd /kaggle/working && {nvcc} -std=c++20 -arch=sm_89 -ccbin c++ -c t.cu -o t.o && ls -la t.o")
cuda_home = str(Path(nvcc).parent.parent)
jit = ("import torch; from flashinfer.jit.sampling import gen_sampling_module; from flashinfer.jit.norm import gen_norm_module; "
       "from flashinfer.jit.attention.modules import gen_batch_prefill_module; "
       "gen_sampling_module().build(verbose=True); gen_norm_module().build(verbose=True); "
       "gen_batch_prefill_module('fa2', torch.bfloat16, torch.float8_e4m3fn, torch.bfloat16, torch.int32, 256, 256, 0, False, False, False).build(verbose=True); "
       "print('FLASHINFER_JIT_OK')")
open("/kaggle/working/jit_check.py", "w").write(jit)
# CPU machine: no driver, so link against an empty stub libcuda.so (the GPU run links the real one via cuda_link_dir).
sh("libcuda_stub", "mkdir -p /kaggle/tmp/cudastub && echo '' > /kaggle/tmp/cudastub/e.c && cc -shared -fPIC -o /kaggle/tmp/cudastub/libcuda.so /kaggle/tmp/cudastub/e.c")
sh("flashinfer_jit_sm89_gcc", f"cd /kaggle/working && CUDA_HOME={cuda_home} FLASHINFER_CUDA_ARCH_LIST=8.9 MAX_JOBS=4 "
   f"FLASHINFER_WORKSPACE_BASE=/kaggle/tmp/fiws LIBRARY_PATH=/kaggle/tmp/cudastub {PY} -I jit_check.py")
sh("launcher_dry_run", f"cd {ROOT} && SERVE_PRINT_ENV_AND_EXIT=1 GPUS=0 PORT=8100 KV_BYTES=8053063680 CACHE_ROOT=/kaggle/tmp/mcache "
   f"{PY} tools/merlin/launch.py --profile 27b-tp1-sm89-24g -- {weights[0]} --max-num-seqs 8 --max-model-len 32768", required=False)
json.dump(RESULTS, open("/kaggle/working/preflight.json", "w"), indent=1)
print(json.dumps({k: v["ok"] for k, v in RESULTS.items()}))
'''
    out = ROOT/'notebooks/merlin_preflight'
    out.mkdir(parents=True, exist_ok=True)
    nb = {'nbformat': 4, 'nbformat_minor': 5,
          'metadata': {'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}},
          'cells': [cell(setup), cell(checks)]}
    (out/'preflight.ipynb').write_text(json.dumps(nb, indent=1))
    meta = {'id': f'{owner}/{slug}', 'title': 'ARC Merlin Preflight', 'code_file': 'preflight.ipynb', 'language': 'python',
            'kernel_type': 'notebook', 'is_private': True, 'enable_gpu': False, 'enable_tpu': False,
            'enable_internet': False, 'docker_image': IMAGE, 'docker_image_pinning_type': 'original',
            'dataset_sources': [], 'kernel_sources': [f'{owner}/arc-merlin-env', f'{owner}/arc-merlin-q27-weights'],
            'competition_sources': [], 'model_sources': []}
    (out/'kernel-metadata.json').write_text(json.dumps(meta, indent=1))
    print(out)


if __name__ == '__main__':
    main()
