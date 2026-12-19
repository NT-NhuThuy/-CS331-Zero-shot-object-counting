"""Matched application pseudo-exemplar selection, not the paper headline recipe."""
import ast
from .policy import sha
SOURCE_HASHES = {'cfg_app.py': 'b7e7061e8f343f054adff6b9417a6acd4e7c155e767c22cf58f533c8d8fd0587', 'engine_inference.py': '78398449f65517e08ffcddc8eb87965749edb476c37058da42bf9b28471b51e5', 'models/GroundingDINO/groundingdino_app.py': '83da2f46d2c0a7489ce20425a07ebbd622ffd37da59abfde06dad5d912ad6f45', 'test_carpk.py': 'a5bbbab77cd73a89a8bc490a9e58557fcb2b63875c6f3d7bcafe05ae1c3cad55'}
def select_exemplars(boxes,scores,w,h,threshold,k=3):
    import torch
    ids=torch.where(scores>threshold)[0]
    ids=ids[torch.sort(scores[ids],descending=True).indices][:k]
    b=boxes[ids]; cx,cy,bw,bh=b.unbind(-1)
    return ids, torch.stack(((w*(cx-bw/2)).clamp(0,w),(h*(cy-bh/2)).clamp(0,h),(w*(cx+bw/2)).clamp(0,w),(h*(cy+bh/2)).clamp(0,h)),dim=-1)

def official_selector(repo,torch):
    p=repo/'test_carpk.py'; assert sha(p)==SOURCE_HASHES['test_carpk.py']
    tree=ast.parse(p.read_text()); nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='get_pseudo_exemplars']
    assert len(nodes)==1 and not nodes[0].decorator_list
    namespace={'torch':torch}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(p),'exec'),namespace)
    return namespace['get_pseudo_exemplars']

def unpack(output,backend,query,w,h,threshold):
    from .countgd_adapter import normalized_box_to_xyxy
    import torch
    boxes=output['pred_boxes'][0].detach().float()
    probs=output['pred_logits'][0].sigmoid().detach()
    scores=probs.amax(-1).float()
    ids=output.get('input_ids')
    if ids is None and 'token' in output: ids=output['token']['input_ids']
    assert ids is not None, 'missing output token ids; refuse silent fallback'
    separators=torch.where(ids[0]==1012)[0]
    assert len(separators)>0 and int(separators[0])>1
    end=int(separators[0]); passed=(probs[:,1:end]>backend.cfg['text_threshold']).all(-1)
    assert boxes.shape==(900,4) and scores.shape==(900,) and torch.isfinite(boxes).all() and torch.isfinite(scores).all()
    raw=[]; invalid=[]
    for i,(b,s,t) in enumerate(zip(boxes.cpu().tolist(),scores.cpu().tolist(),passed.cpu().tolist())):
        p=normalized_box_to_xyxy(b,w,h)
        if p is None:
            if s>threshold: invalid.append(i)
            continue
        raw.append(dict(candidate_id=f'baseline:full:{i}',box_xyxy=p,confidence=s,text_pass=t,score_pass=s>threshold,role='baseline',view_id='full'))
    assert not invalid, ('score-passing invalid boxes',invalid)
    return raw, boxes, scores
