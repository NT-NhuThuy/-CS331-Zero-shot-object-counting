"""Per-query exact-input computation sharing; no prediction or evidence cache across arms.
Supports original frozen SAMTok and Qwen3-VL generation. No external code edits.
"""
from contextlib import contextmanager
from dataclasses import fields, is_dataclass
import copy
import functools
from collections import UserDict
import time


def equal(a, b):
    import torch
    import numpy as np
    from PIL import Image
    if isinstance(a, Image.Image) and isinstance(b, Image.Image):
        return a.mode == b.mode and a.size == b.size and a.tobytes() == b.tobytes()
    if type(a) is not type(b):
        return False
    if isinstance(a, torch.Tensor):
        return a.shape == b.shape and a.dtype == b.dtype and a.device == b.device and torch.equal(a, b)
    if isinstance(a, np.ndarray):
        return a.shape == b.shape and a.dtype == b.dtype and np.array_equal(a, b)
    if isinstance(a, Image.Image):
        return a.mode == b.mode and a.size == b.size and a.tobytes() == b.tobytes()
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(equal(x,y) for x,y in zip(a,b))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equal(a[k], b[k]) for k in a)
    if a is None or isinstance(a, (str, int, float, bool, bytes, torch.dtype, torch.device)):
        return a == b
    # Unsupported input types never create a cache hit.
    return False


def clone(x):
    """Copy output containers/tensors so later ModelOutput field assignments cannot corrupt the cache."""
    import torch
    import numpy as np
    from PIL import Image
    if isinstance(x, torch.Tensor): return x.detach().clone()
    if isinstance(x, np.ndarray): return x.copy()
    if isinstance(x, Image.Image): return x.copy()
    if is_dataclass(x) and not isinstance(x, type):
        return type(x)(**{f.name: clone(getattr(x,f.name)) for f in fields(x) if f.init})
    if isinstance(x, UserDict):
        z=copy.copy(x); z.data=clone(x.data); return z
    if type(x) is dict: return {k:clone(v) for k,v in x.items()}
    if type(x) is tuple: return tuple(clone(v) for v in x)
    if type(x) is list: return [clone(v) for v in x]
    if x is None or isinstance(x,(str,int,float,bool,bytes,torch.dtype,torch.device)):return x
    return copy.deepcopy(x)


@contextmanager
def replace(obj, name, new):
    """Temporary instance override, preserving class methods and restoring on failure."""
    old = getattr(obj, name)
    own = name in vars(obj)
    setattr(obj,name,new)
    try: yield old
    finally:
        if own: setattr(obj,name,old)
        else: delattr(obj,name)


class Memo:
    """Single-entry memo; only identical arguments share. Counts actual underlying calls."""
    def __init__(self, fn, enabled):
        self.fn=fn; self.enabled=enabled; self.args=None; self.result=None
        self.calls=0; self.hits=0; self.requests=0
        functools.update_wrapper(self,fn,updated=())
    def __call__(self,*a,**k):
        self.requests+=1
        if self.enabled and self.args is not None and equal(self.args,(a,k)):
            self.hits+=1
            return clone(self.result)
        before=clone((a,k)) if self.enabled else None
        z=self.fn(*a,**k); self.calls+=1
        if self.enabled:
            self.args=before; self.result=clone(z)
        return z
    def stats(self):return {'requests':self.requests,'actual_forwards':self.calls,'hits':self.hits}


class PrefixGenerate:
    """Experimental exact-prefix reuse using HF 5.16.1 DynamicCache.
    Generation still sees full original token IDs. Only a verified shared image prefix
    is kept. Suffix and generated tokens are discarded after every independent call.
    No silent fallback for unsupported cache APIs or prefix mismatch.
    """
    def __init__(self, model, enabled):
        self.model=model; self.fn=model.generate; self.enabled=enabled
        self.cache=None; self.prefix=None; self.prefix_pos=None; self.image=None
        self.length=0; self.calls=0; self.hits=0; self.reused_tokens=0
        self.generated=[]; self.seconds=0.0
        self.original_use_cache=getattr(model.generation_config,'use_cache',None)
        self.text_config_use_cache=getattr(getattr(model.config,'text_config',None),'use_cache',None)
        if enabled:
            from importlib.metadata import version
            if version('transformers')!='5.16.1':raise RuntimeError('PREFIX_REQUIRES_TRANSFORMERS_5.16.1')
            if getattr(model.config,'model_type',None)!='qwen3_vl':raise RuntimeError('PREFIX_REQUIRES_QWEN3_VL')
            if not callable(getattr(model,'_prepare_position_ids_for_generation',None)):raise RuntimeError('MISSING_POSITION_API')
            # GenerationConfig can leave use_cache unset (None), or a checkpoint
            # can disable it. Explicitly enable only for the experimental arm.
            # Never mutate the baseline's config; neural parity is required.
            if getattr(model.generation_config,'prefill_chunk_size',None) is not None:raise RuntimeError('PREFIX_INCOMPATIBLE_PREFILL_CHUNKING')
            if getattr(model.generation_config,'num_beams',1) not in (None,1):raise RuntimeError('PREFIX_REQUIRES_GREEDY')
            if getattr(model.generation_config,'cache_implementation',None) not in (None,'dynamic'):raise RuntimeError('UNSUPPORTED_CACHE_IMPLEMENTATION')
            layers=getattr(model.config.text_config,'layer_types',None)
            if layers is not None and any(z!='full_attention' for z in layers):raise RuntimeError('PREFIX_REQUIRES_FULL_ATTENTION_LAYERS')
    def __call__(self,*args,**kwargs):
        import torch
        self.calls+=1
        if args:raise RuntimeError('EXPECTED_KEYWORD_GENERATION')
        x=kwargs['input_ids']; n=x.shape[-1]
        want_dict=kwargs.get('return_dict_in_generate',False)
        # Full original output always collected, including actual generated IDs.
        k=dict(kwargs); k['return_dict_in_generate']=True
        if self.enabled:
            if x.ndim!=2 or x.shape[0]!=1:raise RuntimeError('PREFIX_SINGLE_IMAGE_SINGLE_SEQUENCE_ONLY')
            if k.get('do_sample',False):raise RuntimeError('PREFIX_GREEDY_ONLY')
            if k.get('past_key_values') is not None or k.get('position_ids') is not None:raise RuntimeError('UNEXPECTED_EXTERNAL_CACHE_OR_POSITIONS')
            if k.get('pixel_values') is None or k.get('image_grid_thw') is None or k.get('pixel_values_videos') is not None:raise RuntimeError('PREFIX_REQUIRES_ONE_IMAGE')
            if k['image_grid_thw'].shape[0]!=1:raise RuntimeError('PREFIX_REQUIRES_ONE_IMAGE_GRID')
            if k.get('mm_token_type_ids') is None or k['mm_token_type_ids'].shape!=x.shape:raise RuntimeError('PREFIX_REQUIRES_MM_TOKEN_TYPE_IDS')
            mask=k.get('attention_mask')
            if mask is None or mask.shape!=x.shape or not bool(mask.eq(1).all()):raise RuntimeError('PREFIX_REQUIRES_UNPADDED_INPUT')
            positions=(x[0]==self.model.config.image_token_id).nonzero().flatten()
            if not positions.numel():raise RuntimeError('NO_IMAGE_PLACEHOLDERS')
            start=int(positions[0]); end=int(positions[-1])+1
            if end-start!=positions.numel() or end>=n:raise RuntimeError('NONCONTIGUOUS_OR_TERMINAL_IMAGE_PREFIX')
            # Include only the invariant image block, not any region token or question.
            l=end
            if getattr(self.model.config,'vision_end_token_id',None)==int(x[0,end]):l+=1
            if l>=n:raise RuntimeError('EMPTY_QUESTION_SUFFIX')
            # Full positions computed exactly as the uncached model does (4 x batch x seq in 5.16.1).
            poskw={name:k[name] for name in ('attention_mask','image_grid_thw','mm_token_type_ids','video_grid_thw') if name in k}
            poskw['input_ids']=x
            pos=self.model._prepare_position_ids_for_generation(x,poskw)
            if pos.shape[-1]!=n or pos.ndim!=3 or pos.shape[0]!=4:raise RuntimeError('UNEXPECTED_QWEN_POSITION_SHAPE')
            visual=(k['pixel_values'],k['image_grid_thw'])
            if self.cache is None:
                self.length=l;self.prefix=x[:,:l].clone();self.prefix_pos=pos[...,:l].clone();self.image=clone(visual)
            else:
                if l!=self.length or not equal(self.prefix,x[:,:l]) or not equal(self.prefix_pos,pos[...,:l]) or not equal(self.image,visual):raise RuntimeError('SHARED_PREFIX_INPUT_MISMATCH')
                if self.cache.get_seq_length()!=l:raise RuntimeError('PREFIX_CACHE_LENGTH_MISMATCH')
                k['past_key_values']=self.cache
                k['position_ids']=pos
                # Image information is already present in the cached KV. No image placeholders in suffix.
                for name in ('pixel_values','image_grid_thw','mm_token_type_ids'):
                    k.pop(name,None)
                self.hits+=1;self.reused_tokens+=l
            k['use_cache']=True
        t=time.monotonic()
        y=self.fn(**k)
        if x.is_cuda:torch.cuda.synchronize(x.device)
        self.seconds+=time.monotonic()-t
        if y.sequences.shape[0]!=1 or not equal(y.sequences[:,:n],x):raise RuntimeError('GENERATE_PREFIX_OUTPUT_MISMATCH')
        # Hash/compare generated token IDs, not only count or text.
        import hashlib
        h=hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
        self.generated.append({'ids':y.sequences[0,n:].tolist(),'input_tokens':n,'prompt_ids_sha256':h,'max_new_tokens':k.get('max_new_tokens'),'output_logits':bool(k.get('output_logits',False))})
        if self.enabled:
            cache=y.past_key_values
            if cache is None or type(cache).__name__!='DynamicCache' or not callable(getattr(cache,'crop',None)):raise RuntimeError('UNSUPPORTED_PREFIX_CACHE_TYPE')
            if cache.get_seq_length()<self.length:raise RuntimeError('INCOMPLETE_PREFIX_CACHE')
            cache.crop(self.length)
            if cache.get_seq_length()!=self.length:raise RuntimeError('CACHE_CROP_FAILED')
            self.cache=cache
        return y if want_dict else y.sequences
    def stats(self):return {'calls':self.calls,'prefix_hits':self.hits,'reused_prefill_tokens':self.reused_tokens,'prefix_length':self.length,'generation_wall_seconds':self.seconds,'original_use_cache':self.original_use_cache,'text_config_use_cache':self.text_config_use_cache,'explicit_use_cache':True if self.enabled else None}
