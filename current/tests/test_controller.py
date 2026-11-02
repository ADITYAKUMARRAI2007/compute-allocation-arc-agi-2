import os
import contextlib
import io
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from run_hybrid import main, model_paths, run_config
from arc.data import read_json, write_json
from arc.hybrid import HybridConfig
from arc.submission import validate_submission


class ControllerTests(unittest.TestCase):
    def test_renamed_smoke_config_cannot_score(self):
        config = replace(HybridConfig(), mode='competition', max_completion_tokens=2048, min_completion_tokens=2048)
        with self.assertRaises(ValueError):
            run_config(config, 'competition', None, True)

    def test_smoke_environment_cannot_score(self):
        with patch.dict(os.environ, {'ARC_COMMIT_TASKS': 'four,tasks,only,ever'}):
            with self.assertRaises(ValueError):
                run_config(HybridConfig(), 'competition', None, True)

    def test_hardware_failure_keeps_full_multitest_submission(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            task = {'train': [{'input': [[1]], 'output': [[2]]}],
                    'test': [{'input': [[3]]}, {'input': [[4, 5]]}]}
            challenges = {'new_id': task, 'another_id': task}
            write_json(root/'arc-agi_evaluation_challenges.json', challenges)
            output = root/'submission.json'
            argv = ['run_hybrid.py', '--mode', 'full_validation', '--input-root', str(root),
                    '--output', str(output), '--work-root', str(root/'work')]
            with patch.object(sys, 'argv', argv), patch.dict(os.environ, {'KAGGLE_IS_COMPETITION_RERUN': ''}), \
                 patch('run_hybrid.gpu_inventory', side_effect=RuntimeError('injected hardware failure')), \
                 contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(main(), 1)
            validate_submission(challenges, read_json(output))
            report = read_json(root/'hybrid_run_report.json')
            self.assertEqual(report['status'], 'degraded')
            self.assertTrue(report['valid_submission'])
            self.assertEqual(report['outputs'], 4)

    def test_model_paths_need_no_utility_script_bundle(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            models = []
            for name in ['nvarc', 'qwen']:
                path = root/name;path.mkdir()
                (path/'config.json').write_text('{}')
                (path/'model.safetensors').write_bytes(b'fixture; not loaded')
                models.append(path)
            inputs = root/'input';inputs.mkdir()
            paths = model_paths(models[0], models[1], root/'wheels', input_root=inputs)
            self.assertEqual(paths, (models[0], models[1], root/'wheels'))


if __name__ == '__main__':
    unittest.main()
