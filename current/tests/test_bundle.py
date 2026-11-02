import base64
import io
import json
import re
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class BundleTests(unittest.TestCase):
    def test_bundled_code_imports_without_the_repo(self):
        """Every module the Kaggle notebook runs must be inside its embedded zip (v4 shipped without arc/hybrid.py)."""
        with tempfile.TemporaryDirectory() as d:
            subprocess.run([sys.executable, ROOT/'scripts/build_hybrid_notebook.py', '--output', d, '--slug', 'bundle-test'],
                           check=True, capture_output=True)
            source = ''.join(json.load(open(Path(d)/'hybrid.ipynb'))['cells'][3]['source'])
            payload = base64.b64decode(re.search(r"b64decode\('([^']+)'\)", source).group(1))
            project = Path(d)/'project'
            zipfile.ZipFile(io.BytesIO(payload)).extractall(project)
            for script in ['run_pipeline', 'run_direct_stage', 'run_agent_stage', 'run_direct_probe']:
                result = subprocess.run([sys.executable, '-I', '-c',
                                         f"import sys; sys.path[:0]=['{project}/scripts','{project}/src']; import {script}"],
                                        capture_output=True, text=True, cwd=project)
                self.assertEqual(result.returncode, 0, f'{script}: {result.stderr[-800:]}')


if __name__ == '__main__':
    unittest.main()
