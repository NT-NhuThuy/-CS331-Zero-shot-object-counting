"""C3 standalone local Gradio demo. CPU examples are clearly labeled synthetic."""
import argparse,json,os,subprocess,sys,tempfile,uuid
from pathlib import Path
import gradio as gr
from demo.examples import CASES,example
from demo.view import render,open_image,replay
ROOT=Path(__file__).resolve().parent

def simulate(case,method):
    im,z=example(case,method)
    return render(im,z,'SYNTHETIC — hand-authored evidence; no neural inference')

def replay_run(image,record):
    if not image or not record:raise gr.Error('Upload original image and live JSON.')
    try:im,z=replay(record,image);return render(im,z,'REPLAY — supplied evidence; not a new neural run')
    except Exception as e:raise gr.Error(str(e)) from e

def live_run(image,query,method,config,progress=gr.Progress()):
    if not image or not query or not query.strip():raise gr.Error('Upload an image and enter an English category.')
    if not config.is_file():raise gr.Error('Live config is missing. See README: prepare exact GPU assets, then launch with --config. No fake results will be returned.')
    try:
        im=open_image(image)
        if min(im.size)<2:raise ValueError('Image too small')
        output=ROOT/'demo_outputs'/f'{uuid.uuid4().hex}.json';output.parent.mkdir(exist_ok=True)
        cmd=[sys.executable,'-B',str(ROOT/'scripts/infer.py'),'--config',str(config),'--image',str(Path(image).resolve()),'--query',query.strip(),'--method',method,'--output',str(output)]
        progress(0,desc='Starting frozen detector / SAMTok / CycleGRPO')
        # Logs retained separately for diagnostics. No shell and no automatic fallback.
        log=output.with_suffix('.log')
        with log.open('w',encoding='utf-8') as f:
            with subprocess.Popen(cmd,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',bufsize=1) as proc:
                for line in proc.stdout:
                    f.write(line);f.flush()
                    if line.startswith('FQIE_STAGE '):
                        stage=line.split()[-1]; progress({'detect':.1,'encode':.35,'verify':.6,'final':.95}.get(stage,0),desc=stage)
                rc=proc.wait()
        if rc:raise RuntimeError(f'Neural inference failed (exit {rc}). See local log: {log.name}\n'+log.read_text(encoding='utf-8')[-1800:])
        z=json.loads(output.read_text(encoding='utf-8'));progress(1,desc='Complete')
        return (*render(im,z,'LIVE NEURAL — deployment candidate; fresh benchmark parity unverified'),str(output))
    except Exception as e:raise gr.Error(str(e)) from e

def outputs():
    status=gr.Markdown()
    with gr.Row():
        before=gr.Image(label='Native CountGD++ boxes',interactive=False)
        after=gr.Image(label='Final representative boxes',interactive=False)
    with gr.Row():
        counts=gr.Dataframe(headers=['Stage','Predicted count'],datatype=['str','number'],interactive=False)
        candidates=gr.Dataframe(headers=['Candidate ID','Role','Confidence','Unary evidence','Final representative'],datatype=['str','str','number','str','bool'],interactive=False)
    with gr.Accordion('Evidence / trace JSON',open=False):raw=gr.JSON()
    return [status,before,after,counts,candidates,raw]

def build(config=None):
    config=Path(config or ROOT/'configs/local.json').expanduser().resolve()
    with gr.Blocks(title='CS331 | Thuy C3 — FQIE & JIER') as ui:
        gr.Markdown('# CS331 · C3 — FQIE & JIER\nFrozen Query-only Evidence · Joint Instance Evidence Reasoning\n\n**Primary:** FQIE V1 (pairwise). **Extension:** JIER. Independent C3; not the old integrated UNICOUNT C3. No training or GT in inference.')
        with gr.Tab('CPU illustration — no model required'):
            gr.Markdown('These examples use synthetic drawings and **manually authored evidence**. The real reconciliation code runs on that evidence; this is not an accuracy benchmark.')
            case=gr.Dropdown(CASES,value=CASES[0],label='Illustrative scenario')
            method=gr.Radio(['fqie','jier'],value='fqie',label='Identity acquisition strategy (illustrative)')
            go=gr.Button('Run illustration',variant='primary'); out=outputs();go.click(simulate,[case,method],out,api_name='illustrate');ui.load(simulate,[case,method],out,api_name=False)
        with gr.Tab('Live inference — configured GPU required'):
            gr.Markdown('Requires exact CountGD++, BERT, SAMTok and CycleGRPO assets and separate CUDA environments. Upload original image bytes (not a resized preview). A failure is reported; no synthetic fallback.')
            image=gr.File(label='Image (original JPG/PNG)',file_types=['.jpg','.jpeg','.png'],type='filepath')
            query=gr.Textbox(label='Text query / object category',value='apple',max_lines=1)
            method=gr.Radio(['fqie','jier'],value='fqie',label='Method');go=gr.Button('Run live inference',variant='primary'); out=outputs(); download=gr.File(label='Download predictions and replay evidence',interactive=False)
            def run(im,q,m,progress=gr.Progress()):return live_run(im,q,m,config,progress)
            go.click(run,[image,query,method],[*out,download],concurrency_limit=1,api_name='live')
        with gr.Tab('Replay exported evidence — CPU'):
            gr.Markdown('Use the exact original image and live JSON from this application. Recomputes reconciliation and validates input hash/coverage. Does not authenticate the origin of supplied evidence.')
            image=gr.File(label='Original image',file_types=['.jpg','.jpeg','.png'],type='filepath'); record=gr.File(label='Live evidence JSON',file_types=['.json'],type='filepath'); go=gr.Button('Replay',variant='primary');out=outputs();go.click(replay_run,[image,record],out,api_name='replay')
        with gr.Tab('Research results'):
            gr.Markdown((ROOT/'docs/RESULTS_CURRENT.md').read_text(encoding='utf-8'))
    return ui

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,default=ROOT/'configs/local.json');p.add_argument('--port',type=int,default=7860);a=p.parse_args()
    build(a.config).queue(default_concurrency_limit=1).launch(server_name='127.0.0.1',server_port=a.port,share=False,show_error=True)

if __name__=='__main__':main()
