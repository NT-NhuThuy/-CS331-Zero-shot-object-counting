"""Gradio UI: honest replay and model-backed live inference are separate modes.

Never present historical replay as live inference or canonical B0 parity.
"""
from __future__ import annotations
import argparse
import json
import os
import tempfile
import uuid
from pathlib import Path
from PIL import Image, ImageDraw
from .contracts import sha256
from .model_session import ModelSession, POLICIES


def _annotate(image_path: str | Path, candidates: list):
    with Image.open(image_path) as img:
        out = img.convert('RGB')
    draw = ImageDraw.Draw(out)
    width = max(2, min(out.size) // 180)
    for cand in candidates[:2000]:
        box = cand.get('box_xyxy', cand.get('box'))
        if box and len(box) == 4:
            draw.rectangle(tuple(map(float, box)), outline=(255, 69, 0), width=width)
    return out


def _replay(image_path: str, query_id: str, query: str, replay_file: str, b0_dir: str):
    data = json.loads(Path(replay_file).read_text(encoding='utf-8'))
    row = data.get(query_id)
    if row is None:
        raise ValueError('No historical prediction for query ID (replay is not arbitrary inference)')
    if row['image_sha256'] != sha256(image_path) or row['query'] != query:
        raise ValueError('Replay input image SHA/query mismatch; cannot display unrelated output')
    # Optional canonical B0 overlay; NEVER pass boxes off as final V7 instance boxes.
    boxes = []
    if b0_dir:
        from .frozen import load_frozen_b0
        boxes = load_frozen_b0(Path(b0_dir), query_id, Path(image_path), query)
    result = dict(row)
    result['execution'] = 'HISTORICAL_REPLAY_NO_LIVE_MODEL'
    result['canonical_b0_parity'] = 'FAIL'
    result['overlay'] = 'canonical_B0_boxes_not_final_C2_instances' if boxes else 'none'
    return _annotate(image_path, boxes), result, (
        '**HISTORICAL REPLAY — NOT LIVE.** Predictions derive from old C2 baseline; '
        'canonical B0 parity FAIL (102 baseline-count differences / 1301 queries). '
        'The displayed orange boxes, if provided, are canonical B0 proposals only.'
    ), None


def _real(image_path: str, query_id: str, query: str, mode: str, config: dict):
    from .live import run_live
    if '_model_session' not in config:
        config['_model_session'] = ModelSession(config.get('model_policy', 'sequential'),
            cache_dir=config.get('hf_cache_dir'), offline=config.get('offline', False),
            strict_gpu_only=config.get('strict_gpu_only', False),
            profiling_mode=config.get('profiling_mode', 'full'))
    run_dir = Path(config['runs_root']) / uuid.uuid4().hex
    result = run_live(image_path=Path(image_path), query=query, query_id=query_id,
                      source_repo=Path(config['repo']), official_config=Path(config['official_config']),
                      qwen_revision=config['qwen_revision'], out_dir=run_dir,
                      mode='frozen-b0' if mode == 'Canonical B0 + live C2' else 'full-live',
                      b0_directory=Path(config['b0_directory']) if config['b0_directory'] else None,
                      session=config['_model_session'])
    baseline = json.loads((run_dir/'stage1_baseline.json').read_text(encoding='utf-8'))
    return (_annotate(image_path, baseline['candidates']), result,
            '**REAL MODEL EXECUTION.** The boxes are B0 candidates, not verified final instances. '
            '**Canonical parity remains unverified**, even when frozen B0 is reused. '
            f"V7.5 status: **{result['v75_execution_status']}**. "
            'See JSON evidence, timings.json and model_asset_gate for validation.',
            str(run_dir/'prediction.json'))


def build_app(config: dict):
    import gradio as gr
    config = dict(config)
    # One session for the whole app, not a new model manager per click.
    config['_model_session'] = ModelSession(config.get('model_policy', 'sequential'),
        cache_dir=config.get('hf_cache_dir'), offline=config.get('offline', False),
        strict_gpu_only=config.get('strict_gpu_only', False),
        profiling_mode=config.get('profiling_mode', 'full'))
    replay = Path(config['replay_file']) if config.get('replay_file') else None
    options = sorted(json.loads(replay.read_text(encoding='utf-8'))) if replay and replay.is_file() else []
    with gr.Blocks(title='CS331 — C2 Lộc V7 + V7.5') as demo:
        gr.Markdown('# C2 Lộc — CountGD++ + V7 + V7.5\n'
                    'Research demonstration. Historical replay and real-model inference are distinct. '
                    'A real result does **not** by itself certify canonical B0 parity.')
        mode = gr.Radio(['Historical replay', 'Canonical B0 + live C2', 'Full live E2E'],
                        value='Historical replay', label='Execution mode')
        with gr.Row():
            image = gr.Image(label='Image (required, exact SHA for replay)', type='filepath')
            with gr.Column():
                qid = gr.Textbox(label='Query ID', placeholder='POS__5365__marbles')
                query = gr.Textbox(label='Target category', placeholder='marbles')
                if options:
                    choice = gr.Dropdown(options, label='Available historical IDs (optional)',
                                         interactive=True, filterable=True)
                    choice.change(fn=lambda x: x, inputs=choice, outputs=qid)
                run_btn = gr.Button('Run selected mode', variant='primary')
        status = gr.Markdown()
        with gr.Row():
            overlay = gr.Image(label='Visualize B0 candidate boxes only', type='pil')
            result = gr.JSON(label='Count + trace/provenance')
        artifact = gr.File(label='Real run prediction.json')

        def execute(file, target, identifier, selected):
            if not file or not target.strip() or not identifier.strip():
                raise gr.Error('Provide image, target query and query ID')
            try:
                if selected == 'Historical replay':
                    if not replay or not replay.is_file():
                        raise ValueError('C2_REPLAY_JSON not configured')
                    return _replay(file, identifier.strip(), target.strip(), str(replay), config['b0_directory'])
                return _real(file, identifier.strip(), target.strip(), selected, config)
            except Exception as e:
                # No hidden fallback to replay or old results.
                raise gr.Error(f'{type(e).__name__}: {e}')
        run_btn.click(execute, inputs=[image,query,qid,mode], outputs=[overlay,result,status,artifact])
    return demo


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--repo', default=os.environ.get('C2_REPO', '.'))
    p.add_argument('--replay-file', default=os.environ.get('C2_REPLAY_JSON', ''))
    p.add_argument('--b0-directory', default=os.environ.get('C2_B0_DIRECTORY', ''))
    p.add_argument('--official-config', default=os.environ.get('C2_OFFICIAL_CONFIG', ''))
    p.add_argument('--qwen-revision', default=os.environ.get('C2_QWEN_REVISION', ''))
    p.add_argument('--runs-root', default=os.environ.get('C2_RUNS_ROOT', './outputs/c2_demo_runs'))
    p.add_argument('--port', default=int(os.environ.get('PORT', '7860')), type=int)
    p.add_argument('--model-policy', choices=POLICIES, default='sequential')
    p.add_argument('--hf-cache-dir', default=None)
    p.add_argument('--offline', action='store_true')
    p.add_argument('--strict-gpu-only', action='store_true')
    p.add_argument('--profiling-mode', choices=('full', 'low-overhead'), default='full')
    a = p.parse_args()
    cfg = dict(repo=a.repo, replay_file=a.replay_file, b0_directory=a.b0_directory,
               official_config=a.official_config, qwen_revision=a.qwen_revision,
               runs_root=a.runs_root, model_policy=a.model_policy,
               hf_cache_dir=a.hf_cache_dir, offline=a.offline, strict_gpu_only=a.strict_gpu_only,
               profiling_mode=a.profiling_mode)
    Path(a.runs_root).mkdir(parents=True, exist_ok=True)
    app = build_app(cfg)
    app.queue(default_concurrency_limit=1).launch(server_name='0.0.0.0', server_port=a.port)

if __name__ == '__main__':
    main()
