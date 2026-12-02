#!/usr/bin/env python3
"""GT-blind whole-instance and physical-identity verifier for V7 rescue boxes."""
from __future__ import annotations
import argparse, hashlib, json, math, os, sys, tempfile, time
from collections import defaultdict
from pathlib import Path

ROOT=Path('/mlcv1/WorkingSpace/Personal/core_baotg/thuy/ZOC')
HERE=Path(__file__).resolve().parent
CAP=ROOT/'target_aware_counting/output/cyclegrpo_capability_probe_20261027_v1'
sys.path[:0]=[str(CAP),str(ROOT/'target_aware_counting')]
from common import sha256,write_json_new

MAX_NEW_TOKENS=8;SEED=0

def strict_parse(raw,tokens):
    if not isinstance(raw,str) or tokens>=MAX_NEW_TOKENS:return 'UNKNOWN'
    if '<think>' in raw and '</think>' not in raw:return 'UNKNOWN'
    text=raw.split('</think>')[-1].strip().lower()
    return text.upper() if text in {'yes','no'} else 'UNKNOWN'

def write_once(path,payload):
    path.parent.mkdir(parents=True,exist_ok=True)
    data=(json.dumps(payload,indent=2,sort_keys=True)+'\n').encode()
    if path.exists():
        if path.read_bytes()!=data:raise RuntimeError(f'write conflict {path}')
        return
    fd,tmp=tempfile.mkstemp(prefix='.pending-',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as f:f.write(data);f.flush();os.fsync(f.fileno())
        os.link(tmp,path)
    finally:os.unlink(tmp)

def message(mask_tokens,query,image_ref,kind,other=None):
    from capability_parser import parse_native_mask_tokens
    if parse_native_mask_tokens(mask_tokens)['status']!='mask_tokens_valid':raise ValueError('bad region tokens')
    if kind=='semantic':q=f"Does region {mask_tokens} depict an instance of '{query}'? Answer only yes, no, or uncertain."
    elif kind=='whole':q=(f"Does region {mask_tokens} depict exactly one complete, countable instance of '{query}', "
                           "rather than only a part, texture, background, or multiple objects? Answer only yes, no, or uncertain.")
    elif kind=='same':
        if parse_native_mask_tokens(other)['status']!='mask_tokens_valid':raise ValueError('bad second region tokens')
        q=(f"Do region {mask_tokens} and region {other} depict the same specific physical instance of "
           f"'{query}'? Answer only yes, no, or uncertain.")
    else:raise ValueError(kind)
    return [{'role':'user','content':[{'type':'image','image':image_ref},{'type':'text','text':q}]}]

def prepare():
    out=HERE/'identity_manifest.json'
    if out.exists():raise FileExistsError(out)
    cp=HERE/'consensus_candidates.jsonl';lock=json.loads((HERE/'consensus_lock.json').read_text())
    candidates=[json.loads(x) for x in cp.read_text().splitlines() if x.strip()]
    if lock.get('status')!='BIDIRECTIONAL_UNARY_TASKS_LOCKED_BEFORE_GT' or lock.get('candidates_sha256')!=sha256(cp):raise RuntimeError('consensus lock mismatch')
    public={int(x['id']):x for x in json.loads((HERE/'pool/inference_coco.json').read_text())['images']};items=[]
    for c in candidates:
        qid=int(c['query_id']);m=public[qid];box=[float(v) for v in c['box_xyxy']];x0,y0,x1,y1=box
        valid=all(math.isfinite(v) for v in box) and 0<=x0<x1<=float(m['width']) and 0<=y0<y1<=float(m['height'])
        image=HERE/'images'/m['file_name']
        if not image.is_file():raise FileNotFoundError(image)
        items.append({'task_id':c['candidate_id'],'candidate_id':c['candidate_id'],'query_id':qid,'query':m['query_name'],
                      'image_path':str(image),'image_sha256':sha256(image),'box_xyxy':box,'geometry_valid':valid})
    write_json_new(out,{'schema':'fqie_v11_instance_identity_v1','uses_gt':False,'seed':SEED,'max_new_tokens':MAX_NEW_TOKENS,
                        'consensus_lock_sha256':sha256(HERE/'consensus_lock.json'),'runtime_lock_sha256':sha256(CAP/'runtime_lock.json'),'items':items})
    print(json.dumps({'tasks':len(items),'valid':sum(x['geometry_valid'] for x in items),'manifest_sha256':sha256(out)},indent=2))

def runtime():
    from runtime_gate import inspect_lock
    report=inspect_lock(CAP/'runtime_lock.json')
    if report['blockers']:raise RuntimeError(report['blockers'])
    return json.loads((CAP/'runtime_lock.json').read_text())

def encode():
    import torch
    from run_native_smoke import load_vq
    from native_bridge import encode_rectangle_region_native
    mp=HERE/'identity_manifest.json';m=json.loads(mp.read_text());finger=sha256(mp);target=HERE/'identity_encodings';target.mkdir(exist_ok=True)
    pending=[x for x in m['items'] if x['geometry_valid'] and not (target/(x['task_id']+'.json')).exists()]
    if not pending:print('{"stage":"encode","status":"already_complete"}');return
    torch.manual_seed(SEED);model=load_vq(runtime());started=time.monotonic()
    with torch.inference_mode():
        for n,x in enumerate(pending,1):
            result=encode_rectangle_region_native(x['image_path'],x['box_xyxy'],model)
            write_once(target/(x['task_id']+'.json'),{'task_id':x['task_id'],'manifest_sha256':finger,**result})
            if n%25==0 or n==len(pending):print(json.dumps({'stage':'encode','done':n,'total':len(pending)}),flush=True)
    print(json.dumps({'stage':'encode','wall_seconds':time.monotonic()-started,'peak_vram_gib':torch.cuda.max_memory_allocated()/1024**3}))

def unary():
    import torch
    from run_native_smoke import load_qwen
    from native_bridge import generate_native_message
    from capability_parser import clean_jpeg_data_url
    mp=HERE/'identity_manifest.json';m=json.loads(mp.read_text());finger=sha256(mp);target=HERE/'identity_unary';target.mkdir(exist_ok=True)
    pending=[x for x in m['items'] if x['geometry_valid'] and not (target/(x['task_id']+'.json')).exists()]
    if not pending:print('{"stage":"unary","status":"already_complete"}');return
    for x in pending:
        if not (HERE/'identity_encodings'/(x['task_id']+'.json')).is_file():raise RuntimeError(f'missing encoding {x["task_id"]}')
    torch.manual_seed(SEED);model,processor=load_qwen(runtime());started=time.monotonic()
    with torch.inference_mode():
        for n,x in enumerate(pending,1):
            ep=HERE/'identity_encodings'/(x['task_id']+'.json');enc=json.loads(ep.read_text());image=clean_jpeg_data_url(x['image_path']);answers={}
            for kind in ('semantic','whole'):
                r=generate_native_message(model,processor,message(enc['mask_tokens'],x['query'],image,kind),MAX_NEW_TOKENS)
                answers[kind]={**r,'decision':strict_parse(r['raw_response'],r['output_tokens'])}
            write_once(target/(x['task_id']+'.json'),{'task_id':x['task_id'],'manifest_sha256':finger,'encoding_sha256':sha256(ep),'answers':answers})
            if n%25==0 or n==len(pending):print(json.dumps({'stage':'unary','done':n,'total':len(pending)}),flush=True)
    print(json.dumps({'stage':'unary','wall_seconds':time.monotonic()-started,'peak_vram_gib':torch.cuda.max_memory_allocated()/1024**3}))

def freeze_unary():
    mp=HERE/'identity_manifest.json';m=json.loads(mp.read_text());finger=sha256(mp);rows=[]
    for x in m['items']:
        if not x['geometry_valid']:
            rows.append({'candidate_id':x['candidate_id'],'query_id':x['query_id'],'semantic':'UNKNOWN','whole':'UNKNOWN','eligible':False});continue
        ep=HERE/'identity_encodings'/(x['task_id']+'.json');rp=HERE/'identity_unary'/(x['task_id']+'.json')
        if not ep.is_file() or not rp.is_file():raise RuntimeError(f'incomplete {x["task_id"]}')
        r=json.loads(rp.read_text())
        if r['manifest_sha256']!=finger or r['encoding_sha256']!=sha256(ep):raise RuntimeError('binding mismatch')
        semantic=strict_parse(r['answers']['semantic']['raw_response'],r['answers']['semantic']['output_tokens']);whole=strict_parse(r['answers']['whole']['raw_response'],r['answers']['whole']['output_tokens'])
        rows.append({'candidate_id':x['candidate_id'],'query_id':x['query_id'],'semantic':semantic,'whole':whole,'eligible':semantic=='YES' and whole=='YES'})
    out=HERE/'identity_unary_decisions.jsonl'
    if out.exists():raise FileExistsError(out)
    out.write_text(''.join(json.dumps(x,separators=(',',':'))+'\n' for x in rows))
    counts={'total':len(rows),'semantic_yes':sum(x['semantic']=='YES' for x in rows),'whole_yes':sum(x['whole']=='YES' for x in rows),'eligible':sum(x['eligible'] for x in rows)}
    write_json_new(HERE/'identity_unary_freeze.json',{'status':'BIDIRECTIONAL_UNARY_FROZEN_BEFORE_GT','uses_gt':False,'manifest_sha256':finger,'decisions_sha256':sha256(out),'counts':counts});print(json.dumps(counts,indent=2))

