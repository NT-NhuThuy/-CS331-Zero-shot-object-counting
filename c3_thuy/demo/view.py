"""Verify replay coverage and compute actual FQIE solver output, never a fake model."""
from PIL import Image,ImageDraw
from fqie.policy import pool_validate,sha
from fqie.evidence import plan_candidates
from fqie.reconciliation import infer,key,STATES,RELATIONS

def stages(z):
    cs=z['pool'];u=z['unary']; p=plan_candidates(cs);pool_validate(cs)
    if set(u)!=set(p['unary']) or not set(u.values())<=STATES:raise ValueError('Unary coverage/state mismatch')
    rel={key(x['a'],x['b']):x['state'] for x in z['relations']}
    if len(rel)!=len(z['relations']) or set(rel)!={key(*e) for e in p['pairs']} or not set(rel.values())<=RELATIONS:raise ValueError('Pair coverage/state mismatch')
    native=[c for c in cs if c['role']=='baseline']; retained=[c for c in native if u[c['id']]!='NON_TARGET']; admitted=retained+[c for c in cs if c['role']=='rescue' and u.get(c['id'])=='TARGET']; final=infer(cs,u,rel)
    if 'count' in z and (z['count']!=final['count'] or z.get('instances')!=final['instances']):raise ValueError('Recorded predictions differ from computed reconciliation')
    return native,retained,admitted,final

def open_image(path):
    with Image.open(path) as im:return im.convert('RGB')

def replay(path,image_path):
    import json
    with open(path,encoding='utf-8') as f:z=json.load(f)
    if z.get('schema')!='c3-demo-evidence-v1' or z.get('origin')!='live-neural-candidate':raise ValueError('Use the JSON exported from a live run; synthetic examples have their own tab.')
    if z.get('image_sha256')!=sha(image_path):raise ValueError('Image bytes do not match the recorded SHA-256.')
    stages(z)
    return open_image(image_path),z

def annotate(im,cs):
    out=im.copy(); d=ImageDraw.Draw(out);w,h=out.size
    for c in cs:
        x0,y0,x1,y1=c['box'];x0=max(0,min(w-1,x0));x1=max(0,min(w-1,x1));y0=max(0,min(h-1,y0));y1=max(0,min(h-1,y1));color='#1964c1' if c['role']=='baseline' else '#10945b';width=max(2,round(min(w,h)/180));d.rectangle((x0,y0,x1,y1),outline=color,width=width); label=c['id']; bb=d.textbbox((0,0),label);yy=max(0,y0-16);d.rectangle((x0,yy,x0+bb[2]+6,yy+15),fill=color);d.text((x0+3,yy),label,fill='white')
    return out

def render(im,z,mode):
    native,retained,admitted,final=stages(z)
    counts=[['CountGD++ native (F0)',len(native)],['Unary filtering (F1)',len(retained)],['+ Recovery admission (F2)',len(admitted)],['+ Identity reconciliation (F3)',final['count']]]
    trace=final['trace']; info=f'**{mode}** | Query: {z["query"]} | Method: {z["method"]}\n\n**Count: {len(native)} → {final["count"]}**. Removed native: {len(trace["rejected_native"])}; admitted rescue: {len(trace["admitted_rescue"])}; merged duplicates: {len(admitted)-final["count"]}.\n\nBlue = native; green = rescue. These are predictions, not ground truth.'
    if 'illustrative_identity_calls' in z:info+=f'\n\nTheoretical identity calls: {z["illustrative_pairwise_calls"]} pairwise → {z["illustrative_identity_calls"]} selected method (not measured).'
    if 'vlm_generations' in z:info+=f'\n\nRecorded VLM generations: {z["vlm_generations"]}. Stage wall times and exact relation records are in the JSON.'
    rows=[[c['id'],c['role'],round(c['confidence'],4),z['unary'].get(c['id'],'NOT_CHECKED'),c['id'] in trace['representatives']] for c in z['pool']]
    return info,annotate(im,native),annotate(im,final['instances']),counts,rows,z
