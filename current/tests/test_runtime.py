import hashlib
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from arc.runtime import clean_environment, configure_cuda_linker, verify_manifest


class RuntimeTests(unittest.TestCase):
    def test_missing_cuda_driver_fails_before_model_startup(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                configure_cuda_linker({}, Path(directory)/'links', candidates=[])

    @unittest.skipUnless(sys.platform == 'linux', 'Real ELF linker regression runs in pinned Linux preflight')
    def test_cuda_driver_without_development_name_can_link(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root/'driver.c'
            source.write_text('int cuInit(unsigned int flags) { return 0; }\n')
            driver = root/'libcuda.so.1'
            subprocess.run(['cc', '-shared', '-fPIC', '-Wl,-soname,libcuda.so.1', str(source),
                            '-o', str(driver)], check=True, capture_output=True)
            original = dict(os.environ)
            env, report = configure_cuda_linker(original, root/'links', candidates=[driver])
            self.assertTrue(report['link_test_passed'])
            self.assertEqual((root/'links/libcuda.so').resolve(), driver)
            self.assertTrue((root/'links/check_driver_link.so').is_file())
            self.assertEqual(env.get('LD_LIBRARY_PATH'), original.get('LD_LIBRARY_PATH'))

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.wheel = self.root / "test-1.0-py3-none-any.whl"
        self.wheel.write_bytes(b"fixture, not an installable wheel")
        self.manifest = {"python": "3.12", "system": "Linux", "machine": "x86_64",
                         "requirements": ["vllm==0.19.1", "transformers==5.8.0", "flashinfer-python==0.6.6"],
                         "wheels": [{"file": self.wheel.name, "sha256": hashlib.sha256(self.wheel.read_bytes()).hexdigest()}]}

    def verify(self):
        return verify_manifest(self.root, self.manifest, python_version="3.12", system="Linux", machine="x86_64")

    def test_pins_and_artifact_hashes_checked(self):
        self.verify()
        self.wheel.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            self.verify()

    def test_wrong_python_rejected(self):
        self.manifest["python"] = "3.13"
        with self.assertRaises(ValueError):
            self.verify()

    def test_unpinned_or_changed_versions_rejected(self):
        for bad in ["vllm>=0.19.1", "vllm==0.18.0"]:
            self.manifest["requirements"][0] = bad
            with self.assertRaises(ValueError):
                self.verify()

    def test_unmanifested_wheels_rejected(self):
        (self.root / "extra.whl").write_bytes(b"unverified")
        with self.assertRaises(ValueError):
            self.verify()

    def test_environment_excludes_old_python_and_adapter_paths(self):
        with patch.dict(os.environ, {"PYTHONPATH": "/old/site-packages", "PYTHONHOME": "/old",
                                    "VIRTUAL_ENV": "/old", "UNSLOTH_PATCH": "old"}):
            env = clean_environment()
        self.assertEqual(env["PYTHONPATH"], "")
        self.assertNotIn("PYTHONHOME", env)
        self.assertNotIn("VIRTUAL_ENV", env)
        self.assertNotIn("UNSLOTH_PATCH", env)


if __name__ == "__main__":
    unittest.main()
