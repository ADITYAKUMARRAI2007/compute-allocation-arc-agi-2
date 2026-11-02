"""Own NVARC-style transduction stage: per-task LoRA, DFS decoding, 8-view rescoring.

Written from the NVARC paper and the training-data format in the NVARC GitHub
repository (SDG/scripts/build_datasets.py, ARChitects/qwen3_configs). No code
from public Kaggle notebooks is used. `views` is pure Python/numpy; `engine`
and `worker` need torch and transformers from the offline runtime.
"""
