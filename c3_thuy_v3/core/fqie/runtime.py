"""Frozen VQ and LM execution extracted from the verified runtime."""
from __future__ import annotations
import sys, time, base64, io, re, math
from pathlib import Path
from .policy import require, decide, STATES
def gpu_gate(minfree):
    import torch
    require(torch.cuda.is_available(),'CUDA_REQUIRED');require(0<=minfree<float('inf'),'INVALID_VRAM_LIMIT');free,total=torch.cuda.mem_get_info(0)
    print('GPU_FREE_GIB',free/2**30,'TOTAL',total/2**30,flush=True);require(free/2**30>=minfree,'INSUFFICIENT_FREE_VRAM');return torch

def load_vq(asset,minfree):
    torch=gpu_gate(minfree);import hydra
    source=Path(asset['source']);lock=asset['lock'];sys.path.insert(0,str(source))
    from projects.transformers.vq_sam2 import VQ_SAM2,VQ_SAM2Config,SAM2Config
    with hydra.initialize_config_dir(version_base=None,config_dir=str(source/'projects/transformers/vq_sam2/sam2/sam2_configs')):
        sam=SAM2Config(cfg_path='sam2.1_hiera_l.yaml',ckpt_path=lock['sam2_path']);cfg=VQ_SAM2Config(sam2_config=sam,codebook_size=256,codebook_depth=2,shared_codebook=False,latent_dim=256)
    vq=VQ_SAM2(cfg).cuda().eval();vq.load_state_dict(torch.load(lock['vq_sam2_path'],map_location='cpu',weights_only=True),strict=True);return vq

def image_ref(path):
    from PIL import Image
    with Image.open(path) as im:
        if Path(path).suffix.lower() in ('.jpg','.jpeg') and Path(path).open('rb').read(2)==b'\xff\xd8':return 'data:image/jpeg;base64,'+base64.b64encode(Path(path).read_bytes()).decode()
        b=io.BytesIO();im.convert('RGB').save(b,format='PNG');return 'data:image/png;base64,'+base64.b64encode(b.getvalue()).decode()

class LM:
    def __init__(self,asset,minfree):
        self.torch=gpu_gate(minfree);from transformers import AutoProcessor,Qwen3VLForConditionalGeneration
        path=asset['lock']['model_dir'];self.proc=AutoProcessor.from_pretrained(path,local_files_only=True,trust_remote_code=False)
        self.model=Qwen3VLForConditionalGeneration.from_pretrained(path,torch_dtype='auto',local_files_only=True,trust_remote_code=False).cuda().eval();tok=self.proc.tokenizer
        require(all(x in tok.get_vocab() for x in ('<|mt_start|>','<|mt_end|>','<|mt_0000|>','<|mt_0511|>')),'MASK_TOKENIZER_MISMATCH')
        self.ids=[]
        for a in 'ABC':
            ids=tok.encode(a,add_special_tokens=False);require(len(ids)==1 and tok.decode(ids).strip()==a,'OPTION_TOKEN_NOT_SINGLE');self.ids+=ids
        require(len(set(self.ids))==3,'OPTION_TOKEN_COLLISION');self.calls=0;self.seconds=0.
    def inputs(self,ref,prompt):
        msg=[{'role':'user','content':[{'type':'image','image':ref},{'type':'text','text':prompt}]}]
        x=self.proc.apply_chat_template(msg,tokenize=True,add_generation_prompt=True,return_dict=True,return_tensors='pt');require(x.input_ids.shape[-1]<=8192,'INPUT_BUDGET_EXCEEDED');return x.to(self.model.device)
    def gen(self,ref,prompt,n):
        x=self.inputs(ref,prompt);t=time.monotonic()
        with self.torch.inference_mode():y=self.model.generate(**x,max_new_tokens=n,do_sample=False)
        self.torch.cuda.synchronize();dt=time.monotonic()-t;self.calls+=1;self.seconds+=dt
        ids=y[0,x.input_ids.shape[-1]:];tok=self.proc.tokenizer
        # Keep native mask tokens. Trim EOS only; do not skip mask special tokens.
        stop=set(getattr(tok,'all_special_ids',[]));eos=tok.eos_token_id
        keep=ids.tolist()
        if keep and keep[-1]==eos:keep=keep[:-1]
        return {'raw':tok.decode(keep,skip_special_tokens=False,clean_up_tokenization_spaces=False),'tokens':int(ids.numel()),'limit':n,'seconds':dt}
    def scores(self,ref,prompt):
        x=self.inputs(ref,prompt);t=time.monotonic();tok=self.proc.tokenizer
        with self.torch.inference_mode():
            y=self.model.generate(**x,max_new_tokens=24,do_sample=False,return_dict_in_generate=True,output_logits=True)
        self.torch.cuda.synchronize();self.calls+=1;self.seconds+=time.monotonic()-t
        ids=y.sequences[0,x.input_ids.shape[-1]:].tolist()
        complete=bool(ids) and ids[-1]==tok.eos_token_id
        if complete:ids=ids[:-1]
        raw=tok.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)
        ans=re.sub(r'^<think>\s*</think>\s*','',raw.strip(),count=1).strip()
        result={'raw':raw,'answer':ans,'status':'UNRESOLVED','logits':None}
        if not complete or ans not in ('A','B','C') or not ids or ids[-1]!=self.ids['ABC'.index(ans)]:return result
        step=len(ids)-1
        prefix=tok.decode(ids[:step],skip_special_tokens=False,clean_up_tokenization_spaces=False)
        if re.sub(r'^<think>\s*</think>\s*','',prefix.strip(),count=1).strip():return result
        z=y.logits[step][0,self.ids].float().cpu().tolist()
        if not all(math.isfinite(v) for v in z):return result
        return dict(result,status='VALID',answer_step=step,answer_prefix=prefix,logits=z)
    def judge(self,ref,prompt,states=STATES,descriptions=None):
        require(len(states)==3,'THREE_CHOICES_REQUIRED');desc=descriptions or {'TARGET':'exactly one countable target instance in the marked region (occlusion allowed)', 'NON_TARGET':'not exactly one countable target instance: wrong class, background, part or multiple objects', 'UNRESOLVED':'the visible evidence does not resolve the question'}
        rotations=[];traces=[]
        for i in range(3):
            order=[states[(i+j)%3] for j in range(3)]
            options='\n'.join(f'{a}. {desc[s]}' for a,s in zip('ABC',order))
            result=self.scores(ref,prompt+'\n'+options+'\nAnswer with exactly one uppercase letter A, B, or C.');traces.append(result);rotations.append(result['logits'])
        if any(z is None for z in rotations):return {'state':'UNRESOLVED','scores':None,'rotations':rotations,'answer_trace':traces}
        state,score=decide(rotations,states);return {'state':state,'scores':score,'rotations':rotations,'answer_trace':traces}
