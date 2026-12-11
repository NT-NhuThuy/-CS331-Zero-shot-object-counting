"""CLI for real per-query C2 inference with immutable output evidence."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from .live import run_live
from .model_session import ModelSession, POLICIES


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
    p.add_argument('--model-policy', choices=POLICIES, default='sequential')
    p.add_argument('--hf-cache-dir', type=Path)
    p.add_argument('--offline', action='store_true')
    p.add_argument('--strict-gpu-only', action='store_true')
    p.add_argument('--profiling-mode', choices=('full', 'low-overhead'), default='full')
    a = p.parse_args(argv)
    session = ModelSession(a.model_policy, cache_dir=a.hf_cache_dir, offline=a.offline,
                          strict_gpu_only=a.strict_gpu_only, profiling_mode=a.profiling_mode)
    try:
        result = run_live(image_path=a.image, query=a.query, query_id=a.query_id,
                          source_repo=a.repo, official_config=a.official_config,
                          qwen_revision=a.qwen_revision, out_dir=a.out_dir,
                          mode=a.mode, b0_directory=a.b0_directory, session=session)
    except Exception as e:
        # Expose genuine failure, never convert to a replay prediction.
        # Never overwrite a completed run or an existing failure record.
        # run_live owns failure artifacts only after creating a fresh directory.
        # In particular, do not write into a pre-existing evidence directory.
        print(f'BLOCKED: {type(e).__name__}: {e}', flush=True)
        return 2
    finally:
        session.close()
    print(json.dumps({'status':'EXECUTED_LIVE_NOT_PARITY_CERTIFIED',
                      'count':result['count'], 'output':str(a.out_dir)}, ensure_ascii=False))
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
