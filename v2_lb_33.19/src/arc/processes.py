"""Bounded process groups and GPU handoff without importing a CUDA library."""
import csv
import io
import json
import math
import os
import re
import signal
import subprocess
import time
import urllib.request
from pathlib import Path


class ManagedProcess:
    registry_path = None

    def __init__(self, command, log_path, *, env=None, cwd=None):
        self.command = list(map(str, command))
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open('w') as log:
            self.process = subprocess.Popen(self.command, stdout=log, stderr=subprocess.STDOUT,
                                            env=env, cwd=cwd, start_new_session=True)
        self.pgid = self.process.pid
        self.stopped = False
        self._register(True)

    def _register(self, active):
        if self.registry_path is None:
            return
        path = Path(self.registry_path)
        registry = json.loads(path.read_text()) if path.exists() else {}
        if active:
            registry[str(self.pgid)] = {'command': self.command, 'started_at': time.time()}
        else:
            registry.pop(str(self.pgid), None)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps(registry))
        temporary.replace(path)

    def wait_until(self, deadline):
        try:
            return self.process.wait(timeout=max(.001, deadline-time.time()))
        except subprocess.TimeoutExpired:
            self.stop()
            return None

    def stop(self, grace_seconds=3):
        if self.stopped:
            return
        # Kill the group even if its leader has exited: CUDA workers and the
        # HTTP engine may still exist as descendants after a parent crash.
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(self.pgid, sig)
            except ProcessLookupError:
                break
            if sig == signal.SIGTERM:
                try:
                    self.process.wait(timeout=grace_seconds)
                except subprocess.TimeoutExpired:
                    pass
        try:
            self.process.wait(timeout=max(1, grace_seconds))
        except subprocess.TimeoutExpired as error:
            raise RuntimeError(f'Unable to stop process group {self.pgid}') from error
        self.stopped = True
        self._register(False)


def stop_registered_groups(registry_path):
    path = Path(registry_path)
    registry = json.loads(path.read_text()) if path.exists() else {}
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for pgid in registry:
            try:
                os.killpg(int(pgid), sig)
            except ProcessLookupError:
                pass
        if registry and sig == signal.SIGTERM:
            time.sleep(1)


def gpu_inventory():
    output = subprocess.check_output(['nvidia-smi', '--query-gpu=index,name,memory.total',
                                     '--format=csv,noheader,nounits'], text=True, timeout=15)
    rows = list(csv.reader(io.StringIO(output)))
    result = [{'index': int(row[0]), 'name': row[1].strip(), 'memory_mib': int(row[2])} for row in rows]
    if len(result) != 4 or any('L4' not in gpu['name'] for gpu in result):
        raise ValueError(f'This experiment requires 4 L4 GPUs; found {result}')
    return result


def gpu_compute_processes():
    output = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,used_gpu_memory',
                                     '--format=csv,noheader,nounits'], text=True, timeout=15)
    rows = list(csv.reader(io.StringIO(output)))
    processes = []
    for row in rows:
        if row and row[0].strip().isdigit():
            processes.append({'pid': int(row[0]), 'memory_mib': row[1].strip()})
    return processes


def wait_for_gpu_release(deadline, inspect=None):
    inspect = inspect or gpu_compute_processes
    while True:
        active = inspect()
        if not active:
            return
        if time.time() >= deadline:
            raise RuntimeError(f'GPU handoff failed: compute processes still active: {active}')
        time.sleep(min(1, max(.001, deadline-time.time())))


def wait_for_server(process, deadline, url='http://127.0.0.1:8000/v1/models'):
    while time.time() < deadline:
        if process.process.poll() is not None:
            raise RuntimeError(f'vLLM exited with {process.process.returncode}; see {process.log_path}')
        # A failed engine worker can leave the HTTP parent alive. Stop promptly
        # instead of consuming the entire startup allocation with an idle GPU.
        if process.log_path.is_file():
            with process.log_path.open('rb') as log:
                log.seek(max(0, process.log_path.stat().st_size-256*1024))
                tail = log.read().decode(errors='replace')
            fatal = re.search(r'Ninja build failed|Engine core initialization failed|CUDA out of memory|Worker failed with error', tail)
            if fatal:
                raise RuntimeError(f'vLLM engine failed during startup ({fatal.group()}); see {process.log_path}')
        try:
            with urllib.request.urlopen(url, timeout=min(5, max(.1, deadline-time.time()))) as response:
                models = json.loads(response.read())
            if any(m.get('id') == 'arc-qwen' for m in models.get('data', [])):
                return
        except (OSError, ValueError):
            pass
        time.sleep(min(1, max(.001, deadline-time.time())))
    raise TimeoutError('vLLM startup deadline exceeded')


def cache_capacity_from_log(log_path, margin=.9):
    text = Path(log_path).read_text(errors='replace')
    text = re.sub(r'\x1b\[[0-9;]*m', '', text)
    counts = [int(x.replace(',', '')) for x in re.findall(r'GPU KV cache size:\s*([\d,]+)\s*tokens', text)]
    if not counts:
        raise ValueError('vLLM log did not report KV token capacity; no guessed capacity is permitted')
    # TP ranks describe the same sequence cache, not independent token pools.
    return int(min(counts)*margin)


def full_context_slots_from_log(log_path, max_context, margin=.9):
    """A separate measured bound for hybrid cache layouts.

    vLLM 0.19.1's get_max_concurrency_for_kv_cache_config accounts for
    per-request memory in every cache group. Its generic token-count log uses
    the smallest group block size and can substantially understate how many
    long hybrid-attention requests fit. Reserve whole worst-case requests;
    never scale the reported token count or add tensor-parallel pools.
    """
    text = Path(log_path).read_text(errors='replace')
    records = re.findall(r'Maximum concurrency for\s*([\d,]+)\s*tokens per request:\s*([\d.]+)x', text)
    values = [float(value) for context, value in records
              if int(context.replace(',', '')) == max_context]
    return max(0, math.floor(min(values)*margin)) if values else 0


def effective_kv_tokens_from_log(log_path, max_context):
    """Sequence-token capacity implied by vLLM's own per-request concurrency report.

    For Qwen3.8's hybrid cache the generic "GPU KV cache size" line counts the
    smallest cache group and understates capacity about fourfold (381k versus
    13.73 × 106,496 ≈ 1.46M on 4×L4). Admitting by that raw count held the first
    hidden run to roughly 12 streams instead of 24. vLLM still preempts if a
    rare overcommit happens, so no extra margin is taken here.
    """
    text = Path(log_path).read_text(errors='replace')
    records = re.findall(r'Maximum concurrency for\s*([\d,]+)\s*tokens per request:\s*([\d.]+)x', text)
    values = [float(value) for context, value in records if int(context.replace(',', '')) == max_context]
    if not values:
        raise ValueError('vLLM log did not report request concurrency at the configured context')
    return int(min(values)*max_context)
