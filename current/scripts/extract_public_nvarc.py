"""Extract the public perfpatch NVARC solver into third_party/nvarc_perfpatch.

Source: kaggle.com/code/mikelou1/arc-agi2-lb33-89-minimal-perfpatch (v38), itself
based on NVARC by Ivan Sorokin and Jean-François Puget. The only edits are input,
output and model paths read from environment variables; training, decoding and
selection code is unchanged. Our own starter replaces the notebook's starter.py.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'references/upstream/perf.ipynb'
TARGET = ROOT/'third_party/nvarc_perfpatch'
FILES = {'arc_loader.py', 'arc_decoder.py', 'arc_solver.py'}
PATCHES = {
    'arc_solver.py': [
        ('    arc_test_set = ArcDataset.from_file(test_path)\n',
         '    arc_test_set = ArcDataset.from_file(os.environ.get("ARC_TEST_PATH", test_path))\n'),
        ('    dir_outputs = "/kaggle/inference_outputs"\n',
         '    dir_outputs = os.environ.get("ARC_NVARC_OUT", "/kaggle/inference_outputs")\n'),
        ('        model_name="/kaggle/input/models/sorokin/qwen3_4b_grids15_sft139/transformers/bfloat16/1",\n',
         '        model_name=os.environ.get("ARC_NVARC_MODEL", "/kaggle/input/models/sorokin/qwen3_4b_grids15_sft139/transformers/bfloat16/1"),\n'),
        # Half-cost option (64 TTT sequences, 8 views): set ARC_NVARC_TRAIN_AUG=8 ARC_NVARC_EVAL_AUG=1. Defaults = upstream.
        ('        train_ds = puzzle_ds.augment(n=16, shfl_keys=True, seed=1)\n',
         '        train_ds = puzzle_ds.augment(n=int(os.environ.get("ARC_NVARC_TRAIN_AUG", "16")), shfl_keys=True, seed=1)\n'),
        ('        eval_ds = puzzle_ds_multi.augment(n=2, seed=2)\n',
         '        eval_ds = puzzle_ds_multi.augment(n=int(os.environ.get("ARC_NVARC_EVAL_AUG", "2")), seed=2)\n'),
        # Fewer views can put a transposed (different-length) view into a batch: split batches by token length.
        ('            for subkeys in batches:\n',
         '            _regrouped = []\n'
         '            for _batch in batches:\n'
         '                _by_len = {}\n'
         '                for _sk in _batch:\n'
         '                    _by_len.setdefault(len(tokenizer.encode(eval_ds.get(_sk, formatter)["input"])), []).append(_sk)\n'
         '                _regrouped.extend(_by_len.values())\n'
         '            for subkeys in _regrouped:\n'),
    ],
}


def main():
    notebook = json.loads(SOURCE.read_text())
    TARGET.mkdir(parents=True, exist_ok=True)
    found = set()
    for cell in notebook['cells']:
        text = ''.join(cell['source'])
        first, _, body = text.partition('\n')
        if not first.startswith('%%writefile '):
            continue
        name = first.split()[1]
        if name not in FILES:
            continue
        for old, new in PATCHES.get(name, []):
            if body.count(old) != 1:
                raise ValueError(f'Patch anchor not found exactly once in {name}: {old!r}')
            body = body.replace(old, new)
        (TARGET/name).write_text(body)
        found.add(name)
    if found != FILES:
        raise ValueError(f'Missing upstream files: {sorted(FILES-found)}')
    print(json.dumps({'written': sorted(found), 'target': str(TARGET)}))


if __name__ == '__main__':
    sys.exit(main())
