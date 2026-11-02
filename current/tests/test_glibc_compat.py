import hashlib
import shutil
import tempfile
import unittest
from pathlib import Path

from arc.glibc_compat import glibc_needs, patch_file, patch_installation

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = ROOT/'artifacts/glibc_test/cstable.so'  # vllm/_C_stable_libtorch.abi3.so from the Merlin 3.0.0 wheel


@unittest.skipUnless(ORIGINAL.is_file(), 'Merlin extension sample not present')
class GlibcCompatTests(unittest.TestCase):
    def test_rebinds_c23_strtol_and_is_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp)/'ext.so'
            shutil.copy(ORIGINAL, target)
            self.assertEqual({n['symbol'] for n in glibc_needs(target)}, {'__isoc23_strtol', '__isoc23_strtoll'})
            self.assertEqual(patch_file(target), ['__isoc23_strtol', '__isoc23_strtoll'])
            self.assertEqual(glibc_needs(target), [])
            self.assertEqual(patch_file(target), [])
            changed = sum(a != b for a, b in zip(ORIGINAL.read_bytes(), target.read_bytes()))
            self.assertLessEqual(changed, 8)
            self.assertEqual(target.stat().st_size, ORIGINAL.stat().st_size)

    def test_a_newer_host_needs_no_patch(self):
        self.assertEqual(glibc_needs(ORIGINAL, (2, 39)), [])

    def test_installation_patch_refreshes_recorded_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            tree = Path(tmp)
            (tree/'vllm').mkdir()
            shutil.copy(ORIGINAL, tree/'vllm/_C_stable_libtorch.abi3.so')
            (tree/'vllm/plain.py').write_text('x = 1\n')
            sums = [f"{hashlib.sha256((tree/rel).read_bytes()).hexdigest()}  {rel}"
                    for rel in ['vllm/_C_stable_libtorch.abi3.so', 'vllm/plain.py']]
            (tree/'.build-products.sha256').write_text('\n'.join(sums)+'\n')
            report = patch_installation(tree, (2, 35))
            self.assertEqual(report, {'vllm/_C_stable_libtorch.abi3.so': ['__isoc23_strtol', '__isoc23_strtoll']})
            for line in (tree/'.build-products.sha256').read_text().splitlines():
                digest, rel = line.split('  ')
                self.assertEqual(hashlib.sha256((tree/rel).read_bytes()).hexdigest(), digest)
            self.assertEqual(patch_installation(tree, (2, 35)), {})


if __name__ == '__main__':
    unittest.main()
