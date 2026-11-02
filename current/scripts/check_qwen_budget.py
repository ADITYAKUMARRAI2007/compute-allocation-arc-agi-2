"""Short diagnostic: verify budgeted reasoning reaches a final content grid."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
sys.path.insert(0, str(ROOT/'scripts'))
from arc.data import write_json
from run_hybrid import rerun_mode
from run_qwen_stage import request_grid


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-path', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--deadline', type=float, required=True)
    args = parser.parse_args()
    if rerun_mode():
        raise ValueError('Budget canary is diagnostic only')
    payload = {'model': 'arc-qwen', 'messages': [{'role': 'user', 'content':
        'Think carefully, then return a single-cell grid containing digit 1 inside a ```grid block.'}],
        'stream': True, 'stream_options': {'include_usage': True},
        'max_tokens': 256, 'thinking_token_budget': 16,
        'temperature': 1., 'top_p': .95, 'top_k': 20, 'seed': 1729,
        'chat_template_kwargs': {'enable_thinking': True, 'reasoning_effort': 'xhigh'}}
    result = request_grid('http://127.0.0.1:8000/v1', payload, args.deadline)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True, trust_remote_code=False)
    reasoning_tokens = len(tokenizer.encode(result.get('reasoning_tail', ''), add_special_tokens=False))
    passed = result.get('grid') == [[1]] and result.get('finish_reason') == 'stop' and reasoning_tokens <= 24
    report = {'passed': passed, 'thinking_token_budget': 16, 'observed_reasoning_tokens': reasoning_tokens,
              'expected_grid': [[1]], **result}
    write_json(args.output, report)
    print(json.dumps(report), flush=True)
    return 0 if passed else 1


if __name__ == '__main__':
    raise SystemExit(main())
