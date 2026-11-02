"""Verify all offline wheels, then replace this process with pip.

The controller runs this CPU work in parallel with NVARC. exec preserves the
owned process group so pip cannot escape the stage watchdog.
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from arc.data import read_json
from arc.runtime import clean_environment, verify_manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--wheel-dir', required=True)
    parser.add_argument('--target', required=True)
    args = parser.parse_args()
    directory = Path(args.wheel_dir)
    manifest = read_json(directory/'manifest.json')
    verify_manifest(directory, manifest)
    print('QWEN_WHEELS_VERIFIED: all artifact hashes match', flush=True)
    target = Path(args.target)
    if target.exists() and any(target.iterdir()):
        raise ValueError('The isolated install target must be fresh')
    target.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, '-m', 'pip', 'install', '--no-index', '--no-cache-dir',
               '--find-links', str(directory), '--target', str(target), *manifest['requirements']]
    os.execve(sys.executable, command, clean_environment())


if __name__ == '__main__':
    main()
