import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

from arc.processes import (ManagedProcess, cache_capacity_from_log, effective_kv_tokens_from_log, full_context_slots_from_log,
                           wait_for_gpu_release, wait_for_server)


class ProcessBoundaryTests(unittest.TestCase):
    def test_failed_worker_is_detected_while_http_parent_stays_alive(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory)/'server.log'
            log.write_text('RuntimeError: Ninja build failed. cannot find -lcuda\n')
            process = SimpleNamespace(process=SimpleNamespace(poll=lambda: None), log_path=log)
            with self.assertRaisesRegex(RuntimeError, 'engine failed during startup'):
                wait_for_server(process, time.time()+10)

    def test_hung_stage_is_stopped_at_its_deadline(self):
        with tempfile.TemporaryDirectory() as directory:
            process = ManagedProcess([sys.executable, '-c', 'import time;time.sleep(60)'], Path(directory)/'stage.log')
            self.addCleanup(process.stop)
            start = time.monotonic()
            self.assertIsNone(process.wait_until(time.time()+.15))
            self.assertIsNotNone(process.process.poll())
            self.assertLess(time.monotonic()-start, 5)

    def test_descendant_is_stopped_after_group_leader_exits(self):
        with tempfile.TemporaryDirectory() as directory:
            heartbeat = Path(directory)/'heartbeat'
            child = ('import pathlib,time,signal;signal.signal(signal.SIGTERM,signal.SIG_IGN);'
                     f'p=pathlib.Path({str(heartbeat)!r});'
                     '\nwhile True:\n p.write_text(str(time.monotonic_ns()));time.sleep(.02)')
            parent = f'import subprocess,sys;subprocess.Popen([sys.executable,"-c",{child!r}])'
            process = ManagedProcess([sys.executable, '-c', parent], Path(directory)/'parent.log')
            self.addCleanup(process.stop)
            self.assertEqual(process.wait_until(time.time()+2), 0)
            deadline = time.monotonic()+2
            while not heartbeat.exists() and time.monotonic() < deadline:
                time.sleep(.02)
            self.assertTrue(heartbeat.exists())
            process.stop()
            time.sleep(.1)
            first = heartbeat.read_text()
            time.sleep(.1)
            self.assertEqual(heartbeat.read_text(), first)

    def test_gpu_handoff_refuses_active_compute(self):
        with self.assertRaises(RuntimeError):
            wait_for_gpu_release(time.time(), inspect=lambda: [{'pid': 123, 'memory_mib': '5000'}])
        wait_for_gpu_release(time.time(), inspect=lambda: [])

    def test_owned_process_registry_clears_after_stop(self):
        with tempfile.TemporaryDirectory() as directory:
            registry = Path(directory)/'processes.json'
            previous = ManagedProcess.registry_path
            ManagedProcess.registry_path = registry
            try:
                process = ManagedProcess([sys.executable, '-c', 'import time;time.sleep(60)'], Path(directory)/'stage.log')
                self.addCleanup(process.stop)
                import json
                self.assertIn(str(process.pgid), json.loads(registry.read_text()))
                process.stop()
                self.assertEqual(json.loads(registry.read_text()), {})
            finally:
                ManagedProcess.registry_path = previous

    def test_tensor_parallel_cache_counts_are_not_added(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory)/'vllm.log'
            log.write_text('GPU KV cache size: 1,000,000 tokens\nGPU KV cache size: 900,000 tokens\n')
            self.assertEqual(cache_capacity_from_log(log), 810000)
            log.write_text('engine started without reporting capacity')
            with self.assertRaises(ValueError):
                cache_capacity_from_log(log)

    def test_full_context_bound_uses_smallest_report_for_matching_context(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory)/'vllm.log'
            log.write_text('Maximum concurrency for 106,496 tokens per request: 13.73x\n'
                           'Maximum concurrency for 106,496 tokens per request: 12.50x\n'
                           'Maximum concurrency for 8,192 tokens per request: 99.00x\n')
            self.assertEqual(full_context_slots_from_log(log, 106496), 11)
            self.assertEqual(full_context_slots_from_log(log, 32768), 0)
            self.assertEqual(effective_kv_tokens_from_log(log, 106496), int(12.5*106496))
            with self.assertRaises(ValueError):
                effective_kv_tokens_from_log(log, 32768)


if __name__ == '__main__':
    unittest.main()
