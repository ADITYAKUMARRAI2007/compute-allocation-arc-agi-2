"""CPU-only checkpoint staging, supervised by the controller's process group."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from arc.checkpoint import stage_checkpoint
from arc.data import write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', required=True)
    parser.add_argument('--target', required=True)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--deadline', type=float, required=True)
    args = parser.parse_args()
    report = stage_checkpoint(args.source, args.target, args.deadline,
                              progress=lambda row: print('COPIED: '+row['file'], flush=True))
    write_json(args.manifest, report)
    print({'checkpoint_ready': True, 'bytes': report['total_bytes'],
           'seconds': report['elapsed_seconds']}, flush=True)


if __name__ == '__main__':
    main()
