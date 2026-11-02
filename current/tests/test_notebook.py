"""Exercise ordinary-commit and hidden-rerun routing without starting models."""
import contextlib
import io
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from build_notebook import build
from arc.data import read_json, write_json
from arc.submission import validate_submission


class NotebookRoutingTests(unittest.TestCase):
    def exercise(self, rerun, leaked_mode=None):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            task = {'train': [{'input': [[1]], 'output': [[2]]}],
                    'test': [{'input': [[3]]}, {'input': [[4, 5]]}]}
            challenges = {'changed_hidden_id': task, 'another_changed_id': task}
            challenge_path = root/'arc-agi_test_challenges.json'
            write_json(challenge_path, challenges)
            with contextlib.redirect_stdout(io.StringIO()):
                notebook, _ = build('fixture', root/'notebook', 'commit_preflight')
            cells = {cell['id']: cell['source'] for cell in notebook['cells']}
            env = {'KAGGLE_IS_COMPETITION_RERUN': 'true' if rerun else '',
                   'ARC_MODE': leaked_mode} if leaked_mode else {
                       'KAGGLE_IS_COMPETITION_RERUN': 'true' if rerun else ''}
            commands = []
            cpu_run = Mock()

            class FakeDriver:
                def __init__(self, command, *args, **kwargs):
                    commands.append(command)
                    self.process = types.SimpleNamespace(poll=lambda: 0, returncode=0)

                def stop(self):
                    pass

            scope = {'subprocess': types.SimpleNamespace(run=cpu_run), 'test_env': {}}
            with patch.dict(os.environ, env, clear=True), \
                 patch('run_hybrid.resolve_input', return_value=challenge_path), \
                 patch('arc.processes.ManagedProcess', FakeDriver), \
                 patch('arc.processes.stop_registered_groups'), \
                 contextlib.redirect_stdout(io.StringIO()):
                # Replace only the sandbox destination; all notebook routing,
                # environment guards and embedded source execute unchanged.
                for cell_id in ['load-reviewed-source', 'sequential-model-stages']:
                    source = cells[cell_id].replace('/kaggle/working', str(root))
                    exec(compile(source, cell_id, 'exec'), scope)
            validate_submission(challenges, read_json(root/'submission.json'))
            return scope, commands, cpu_run

    def test_ordinary_commit_does_cpu_preflight_without_model_process(self):
        scope, commands, cpu_run = self.exercise(False)
        self.assertTrue(scope['PREFLIGHT_ONLY'])
        self.assertEqual(commands, [])
        cpu_run.assert_called_once()
        self.assertTrue(str(cpu_run.call_args.args[0][1]).endswith('preflight_hybrid.py'))

    def test_hidden_rerun_routes_to_full_pipeline_and_preserves_query_coverage(self):
        scope, commands, cpu_run = self.exercise(True)
        self.assertFalse(scope['PREFLIGHT_ONLY'])
        self.assertEqual(scope['config'].total_seconds, 41400)
        self.assertEqual(scope['config'].nvarc_seconds, 19800)
        self.assertEqual(len(commands), 1)
        self.assertEqual(commands[0][commands[0].index('--mode')+1], 'competition')
        self.assertNotIn('--smoke-limit', commands[0])
        cpu_run.assert_not_called()

    def test_commit_override_cannot_skip_hidden_inference(self):
        with self.assertRaisesRegex(ValueError, 'cannot replace competition scoring'):
            self.exercise(True, 'commit_preflight')


if __name__ == '__main__':
    unittest.main()
