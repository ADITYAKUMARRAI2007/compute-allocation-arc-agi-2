"""Build the exact offline runtime on an internet-enabled Linux CPU notebook.

This downloads wheels only; it launches no model and allocates no GPU. Run on
the same Python minor and Linux architecture as the final Kaggle notebook.
Do not use an L4 session: competition L4 sessions must have internet disabled.
"""
import argparse
import email
import hashlib
import json
import platform
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path


def wheel_identity(wheel):
    with zipfile.ZipFile(wheel) as archive:
        # Setuptools and other wheels may vendor libraries with nested
        # .dist-info directories. Only the wheel's top-level metadata is ours.
        paths = [n for n in archive.namelist() if n.count('/') == 1 and n.endswith('.dist-info/METADATA')]
        if len(paths) != 1:
            raise ValueError(f'Unexpected top-level wheel metadata: {Path(wheel).name}')
        metadata = email.message_from_bytes(archive.read(paths[0]))
        name, version = metadata['Name'], metadata['Version']
        if not name or not version:
            raise ValueError(f'Missing wheel distribution name/version: {wheel}')
        return name, version


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='qwen_wheelhouse')
    parser.add_argument('--python-version', default='3.12')
    parser.add_argument('--flashinfer-version', required=True, help='Exact version to test with vLLM 0.19.1')
    parser.add_argument('--reuse-wheels', help='Existing complete wheel directory to seal without downloading again')
    args = parser.parse_args()
    current = f'{sys.version_info.major}.{sys.version_info.minor}'
    if current != args.python_version or platform.system() != 'Linux' or platform.machine() != 'x86_64':
        raise ValueError('Build on Linux x86_64 using the final notebook Python minor; do not build on this Mac')
    root = Path(args.output)
    if root.exists() and any(root.iterdir()):
        raise ValueError('Use a fresh output directory')
    root.mkdir(parents=True, exist_ok=True)
    requirements = ['vllm==0.19.1', 'transformers==5.8.0', f'flashinfer-python=={args.flashinfer_version}']
    if args.reuse_wheels:
        source = Path(args.reuse_wheels)
        if not list(source.glob('*.whl')):
            raise ValueError('No existing wheels to seal')
        for path in source.glob('*.whl'):
            shutil.copy2(path, root/path.name)
        # Resolve with internet disabled against these wheels to verify the
        # closure. This uses no installed site-packages as a dependency source.
        subprocess.run([sys.executable, '-m', 'pip', 'download', '--no-index', '--only-binary=:all:',
                        '--find-links', str(root), '--dest', str(root), *requirements], check=True)
    else:
        subprocess.run([sys.executable, '-m', 'pip', 'download', '--only-binary=:all:',
                        '--dest', str(root), *requirements], check=True)
    manifest = {'python': current, 'system': platform.system(), 'machine': platform.machine(),
                'requirements': [], 'wheels': [], 'gpu_tested': False}
    pins = {}
    for wheel in sorted(root.glob('*.whl')):
        name, version = wheel_identity(wheel)
        if name in pins and pins[name] != version:
            raise ValueError(f'Duplicate incompatible distribution: {name}')
        pins[name] = version
        digest = hashlib.sha256()
        with wheel.open('rb') as f:
            for block in iter(lambda: f.read(4*1024*1024), b''):
                digest.update(block)
        manifest['wheels'].append({'file': wheel.name, 'sha256': digest.hexdigest(), 'bytes': wheel.stat().st_size})
    manifest['requirements'] = [f'{name}=={version}' for name, version in sorted(pins.items())]
    (root/'manifest.json').write_text(json.dumps(manifest, indent=2))
    (root/'requirements.lock').write_text('\n'.join(manifest['requirements'])+'\n')
    print(f'Created {len(manifest["wheels"])} checksummed wheels. Install/import and GPU smoke tests are still required.')


if __name__ == '__main__':
    main()
