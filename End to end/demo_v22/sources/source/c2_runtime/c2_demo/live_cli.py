"""CLI for real per-query C2 inference with immutable output evidence."""
from __future__ import annotations
import argparse
import json
import traceback
from pathlib import Path
from .live import run_live
from .contracts import atomic_json


def main(argv=None):
    p = argparse.ArgumentParser(description='C2 Lộc V7+V7.5 real inference; NO fake parity claims')
    p.add_argument('--image', required=True, type=Path)
    p.add_argument('--query', required=True)
    p.add_argument('--query-id', required=True)
    p.add_argument('--repo', type=Path, default=Path('.'))
    p.add_argument('--official-config', type=Path, required=True)
    p.add_argument('--qwen-revision', required=True)
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--mode', choices=['frozen-b0', 'full-live'], default='frozen-b0')
    p.add_argument('--b0-directory', type=Path)
    a = p.parse_args(argv)
    try:
        result = run_live(image_path=a.image, query=a.query, query_id=a.query_id,
                          source_repo=a.repo, official_config=a.official_config,
                          qwen_revision=a.qwen_revision, out_dir=a.out_dir,
                          mode=a.mode, b0_directory=a.b0_directory)
    except Exception as e:
        # Expose genuine failure, never convert to a replay prediction.
        # Never overwrite a completed run or an existing failure record.
        a.out_dir.mkdir(parents=True, exist_ok=True)
        if not (a.out_dir/'prediction.json').exists() and not (a.out_dir/'FAILED.json').exists():
            atomic_json(a.out_dir/'FAILED.json', {'status':'FAILED_REAL_INFERENCE',
                        'error_type':type(e).__name__, 'error':str(e),
                        'traceback':traceback.format_exc()[-12000:]})
        print(f'BLOCKED: {type(e).__name__}: {e}', flush=True)
        return 2
    print(json.dumps({'status':'EXECUTED_LIVE_NOT_PARITY_CERTIFIED',
                      'count':result['count'], 'output':str(a.out_dir)}, ensure_ascii=False))
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
