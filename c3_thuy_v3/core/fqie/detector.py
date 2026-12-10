"""Single-image adapter for the original two full passes + four recovery tiles."""
import random, tempfile
from pathlib import Path
from .assets import detector_config, check_detector_env
from .policy import require
from .pseudo3 import official_selector, select_exemplars, unpack
from .countgd_adapter import normalized_box_to_xyxy
from .recovery import tile_bounds, canonical_pool, bounded_pool

def detect(image_path, query, local, resident=None):
    import torch
    from PIL import Image
    from .countgd_backend import CountGDBackend
    require(torch.cuda.is_available() and torch.cuda.device_count()==1,'expose exactly one GPU')
    torch.manual_seed(42);random.seed(42);torch.backends.cudnn.benchmark=False
    def initialize():
        check_detector_env();n=detector_config(local)
        b=CountGDBackend({k:v for k,v in n.items() if k!='threshold'})
        b.model.eval();selector=official_selector(Path(n['repo']),torch)
        return n,b,selector
    if resident is None:n,b,selector=initialize()
    else:n,b,selector=resident.get_detector(local,initialize)
    threshold=n['threshold']
    # Same forwards and pseudo-exemplar parity check as detector.py in the archive.
    with torch.inference_mode():
        tensor,(w,h)=b._input(image_path);rh,rw=tensor.shape[-2:];nested=b.nested_fn([tensor]);caption=query+' .'
        first=b.model(nested,nested,[torch.empty((0,4),device=b.device)],[],[],captions=[caption]);r1,boxes,scores=unpack(first,b,query,w,h,threshold);ids,ex=select_exemplars(boxes,scores,rw,rh,threshold)
        inp=dict(first)
        if 'token' not in inp:inp['token']=b.model.tokenizer([caption],return_tensors='pt').to(b.device)
        ref=selector(inp,[(rh,rw)],[torch.tensor([0],device=b.device)],[[query]],[caption],threshold,num_exemplars=3)[0]
        torch.testing.assert_close(ex,ref,rtol=1e-5,atol=1e-3);del first,inp,boxes,scores
        second=b.model(nested,nested,[ref],[],[],captions=[caption]);r2,_,_=unpack(second,b,query,w,h,threshold)
        # Original full() returned before tile calls; release its GPU temporaries.
        del second,tensor,nested,ids,ex,ref,_
        tiles=[]
        with Image.open(image_path) as im:rgb=im.convert('RGB')
        require(rgb.size==(w,h),'IMAGE_SIZE_MISMATCH')
        with tempfile.TemporaryDirectory(prefix='fqie_tiles_') as td:
            for view,(x0,y0,x1,y1) in tile_bounds(w,h,grids=(2,),overlap=.2):
                t=Path(td)/(view+'.png');rgb.crop((x0,y0,x1,y1)).save(t);z=b.predict(str(t),query);tw,th=z['original_size']
                for j,(coords,score,passed) in enumerate(zip(z['boxes_cxcywh_normalized'],z['native_scores'],z['native_text_pass'])):
                    v=normalized_box_to_xyxy(coords,tw,th,(x0,y0))
                    if v is not None:tiles.append({'candidate_id':f'{view}:{j}','box_xyxy':v,'confidence':float(score),'text_pass':bool(passed)})
    torch.cuda.synchronize()
    return bounded_pool(canonical_pool(r1,r2,tiles),2)
