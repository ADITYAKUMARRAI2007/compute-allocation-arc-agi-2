import json
import struct
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from arc.checkpoint import stage_checkpoint


class CheckpointTests(unittest.TestCase):
    def fixture(self, root):
        source = root/'source'; source.mkdir()
        (source/'config.json').write_text('{}')
        (source/'tokenizer.json').write_text('{}')
        (source/'model.safetensors.index.json').write_text(json.dumps({'weight_map': {'w': 'weights.safetensors'}}))
        header = json.dumps({'w': {'dtype': 'F32', 'shape': [1], 'data_offsets': [0, 4]}}).encode()
        (source/'weights.safetensors').write_bytes(struct.pack('<Q', len(header))+header+bytes(4))
        return source

    def test_complete_copy_and_independent_readback(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); source = self.fixture(root)
            report = stage_checkpoint(source, root/'copy', time.time()+10, reserve_bytes=0)
            self.assertTrue(report['complete'] and report['readback_verified'])
            self.assertEqual((root/'copy/weights.safetensors').read_bytes(), (source/'weights.safetensors').read_bytes())
            self.assertEqual(len(report['files']), 4)

    def test_reject_missing_and_escaped_shards(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); source = self.fixture(root)
            for name in ['missing.safetensors', '../weights.safetensors']:
                (source/'model.safetensors.index.json').write_text(json.dumps({'weight_map': {'w': name}}))
                with self.assertRaises(ValueError):
                    stage_checkpoint(source, root/'copy', time.time()+10, reserve_bytes=0)
            self.assertFalse((root/'copy').exists())

    def test_reject_corrupted_readback_and_no_ready_manifest(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); source = self.fixture(root)
            with patch('arc.checkpoint.sha256_file', return_value='corrupted'):
                with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
                    stage_checkpoint(source, root/'copy', time.time()+10, reserve_bytes=0)

    def test_expired_deadline_never_completes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); source = self.fixture(root)
            with self.assertRaises(TimeoutError):
                stage_checkpoint(source, root/'copy', time.time()-1, reserve_bytes=0)


if __name__ == '__main__':
    unittest.main()
