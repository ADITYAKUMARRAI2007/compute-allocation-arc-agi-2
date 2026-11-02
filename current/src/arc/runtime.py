"""Build an isolated, offline vLLM runtime while NVARC uses the notebook env.

This module imports no ML package. Validation happens before pip or GPU startup.
The background installer uses the notebook's pip only to populate a target dir;
the actual server runs inside a clean venv with no system site-packages.
"""
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path


def configure_cuda_linker(env, directory, candidates=None, deadline=None):
    """Expose the installed driver to native JIT linking without system edits.

    Kaggle can provide libcuda.so.1 for execution without the libcuda.so name
    required by `c++ -lcuda`. LIBRARY_PATH affects linking, not runtime loading.
    """
    deadline = deadline or time.time()+30
    if candidates is None:
        candidates = [Path('/usr/lib/x86_64-linux-gnu/libcuda.so.1'),
                      Path('/usr/local/nvidia/lib64/libcuda.so.1')]
        try:
            output = subprocess.check_output(['ldconfig', '-p'], text=True,
                                             timeout=max(.1, deadline-time.time()))
            candidates += [Path(line.split('=>', 1)[1].strip()) for line in output.splitlines()
                           if 'libcuda.so.1 ' in line and '=>' in line]
        except (OSError, subprocess.SubprocessError):
            pass
        candidates += [Path(p)/'libcuda.so.1' for p in env.get('LD_LIBRARY_PATH', '').split(os.pathsep) if p]
    driver = next((Path(p).resolve() for p in candidates if Path(p).is_file()), None)
    if driver is None:
        raise FileNotFoundError('Cannot locate the installed libcuda.so.1 driver for FlashInfer linking')
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    link = directory/'libcuda.so'
    if link.exists() or link.is_symlink():
        raise ValueError('Use a fresh CUDA linker directory')
    link.symlink_to(driver)
    configured = dict(env)
    configured['LIBRARY_PATH'] = os.pathsep.join(filter(None, [str(directory), env.get('LIBRARY_PATH', '')]))
    source = directory/'check_driver_link.c'
    source.write_text('extern int cuInit(unsigned int);\nint arc_driver_link_check(void) { return cuInit(0); }\n')
    # Link only: do not call cuInit or create a CUDA context in the controller.
    result = subprocess.run(['cc', '-shared', '-fPIC', '-Wl,--no-undefined', str(source),
                             '-lcuda', '-o', str(directory/'check_driver_link.so')],
                            env=configured, capture_output=True, text=True,
                            timeout=max(.1, deadline-time.time()))
    if result.returncode:
        raise RuntimeError('CUDA driver linker check failed: '+result.stderr[-2000:])
    return configured, {'driver_library': str(driver), 'link_directory': str(directory), 'link_test_passed': True}


def verify_manifest(wheel_dir, manifest, python_version=None, system=None, machine=None, check_hashes=True):
    version = python_version or f"{sys.version_info.major}.{sys.version_info.minor}"
    system = system or platform.system()
    machine = machine or platform.machine()
    if manifest.get("python") != version:
        raise ValueError(f"Wheel manifest requires Python {manifest.get('python')}; running {version}")
    if manifest.get("system") != system or manifest.get("machine") != machine:
        raise ValueError("Wheel platform differs from the execution host")
    pins = manifest.get("requirements", [])
    if not pins or any(not re.fullmatch(r"[A-Za-z0-9_.-]+==[A-Za-z0-9_.+!-]+", p) for p in pins):
        raise ValueError("Manifest requirements must use exact version pins")
    required = {p.split("==")[0].replace("_", "-").lower(): p.split("==")[1] for p in pins}
    if required.get("vllm") != "0.19.1" or required.get("transformers") != "5.8.0":
        raise ValueError("First experiment requires vLLM 0.19.1 and transformers 5.8.0")
    if "flashinfer-python" not in required:
        raise ValueError("FlashInfer must also be pinned in the runtime manifest")
    files = manifest.get("wheels", [])
    if not files:
        raise ValueError("Manifest contains no checksummed wheels")
    root = Path(wheel_dir).resolve()
    names = []
    for artifact in files:
        name = artifact["file"]
        if Path(name).name != name or not name.endswith(".whl"):
            raise ValueError("Wheel names must be flat relative filenames")
        path = root / name
        if path.resolve().parent != root or not path.is_file():
            raise ValueError(f"Missing or escaped wheel: {name}")
        if check_hashes:
            h = hashlib.sha256()
            with path.open("rb") as f:
                for block in iter(lambda: f.read(4*1024*1024), b""):
                    h.update(block)
            if h.hexdigest() != artifact.get("sha256"):
                raise ValueError(f"Wheel checksum mismatch: {name}")
        names.append(name)
    if len(names) != len(set(names)):
        raise ValueError("Duplicate wheel manifest entries")
    # Avoid accidental dependency selection from unverified files in the folder.
    if {p.name for p in root.glob("*.whl")} != set(names):
        raise ValueError("Wheel folder contains unmanifested artifacts")
    return required


def clean_environment():
    env = dict(os.environ)
    for key in list(env):
        if key.startswith(("PYTHON", "VIRTUAL_ENV", "CONDA", "UNSLOTH")):
            env.pop(key, None)
    env.update(PYTHONNOUSERSITE="1", PYTHONPATH="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               TOKENIZERS_PARALLELISM="false", CUDA_VISIBLE_DEVICES="0,1,2,3")
    return env


def start_install(wheel_dir, manifest, target, log_path):
    verify_manifest(wheel_dir, manifest)
    target = Path(target)
    if target.exists() and any(target.iterdir()):
        raise ValueError("Install target must be empty; stale runtimes cannot be reused silently")
    target.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-m", "pip", "install", "--no-index", "--no-cache-dir",
               "--find-links", str(wheel_dir), "--target", str(target), *manifest["requirements"]]
    with Path(log_path).open("w") as log:
        return subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=clean_environment(), start_new_session=True)


def make_clean_venv(target, venv_path, manifest, deadline=None):
    venv_path = Path(venv_path)
    if venv_path.exists():
        raise ValueError("Use a fresh runtime venv")
    deadline = deadline or time.time()+180
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(venv_path)], check=True,
                   timeout=max(1, deadline-time.time()))
    version = manifest["python"]
    site = venv_path / "lib" / f"python{version}" / "site-packages"
    if not site.is_dir():
        raise ValueError("Unexpected venv Python layout")
    (site / "offline_runtime.pth").write_text(str(Path(target).resolve()) + "\n")
    executable = venv_path / "bin/python"
    check = (
        "import importlib.metadata as m,json,sys,torch,vllm,transformers,flashinfer; "
        "print(json.dumps({'python':sys.version.split()[0], 'vllm':m.version('vllm'), "
        "'transformers':m.version('transformers'), 'flashinfer-python':m.version('flashinfer-python'), "
        "'torch':m.version('torch'), 'cuda_runtime':torch.version.cuda, "
        "'imports':{k.__name__:str(k.__file__) for k in [torch,vllm,transformers,flashinfer]}, "
        "'paths':sys.path}))"
    )
    result = subprocess.run([str(executable), "-I", "-c", check], env=clean_environment(), check=True,
                            capture_output=True, text=True, timeout=max(1, deadline-time.time()))
    versions = json.loads(result.stdout.strip().splitlines()[-1])
    for pin in manifest["requirements"]:
        name, expected = pin.split("==")
        if name in versions and versions[name] != expected:
            raise ValueError(f"Wrong isolated runtime version: {name}")
    if any("site-packages" in p and str(venv_path.resolve()) not in p and str(Path(target).resolve()) not in p
           for p in versions["paths"]):
        raise ValueError("A system site-packages directory leaked into the runtime")
    return executable, versions
