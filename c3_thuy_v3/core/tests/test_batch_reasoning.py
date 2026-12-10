import unittest,random
from unittest.mock import patch
from types import SimpleNamespace
from collections import Counter
import torch
from fqie.batch_reasoning import two_wave,trim_row,generate_many
from fqie.decision_controller import prompts,controller
from fqie.evidence import strict_yes,plan_candidates
from fqie.shared_compute import PrefixGenerate,replace
from test_shared import gen_input

class DynamicCache:
    def __init__(self,x):self.x=x.clone()
    def get_seq_length(self):return self.x.shape[-1]
    def crop(self,n):self.x=self.x[:,:n]
    def batch_repeat_interleave(self,b):self.x=self.x.repeat_interleave(b,dim=0)

class FakeModel:
    config=SimpleNamespace(model_type='qwen3_vl',image_token_id=9,vision_end_token_id=10,text_config=SimpleNamespace(layer_types=['full_attention'],eos_token_id=99))
    generation_config=SimpleNamespace(use_cache=True,num_beams=1,prefill_chunk_size=None,cache_implementation=None,eos_token_id=99,pad_token_id=0)
    def __init__(self):self.model=SimpleNamespace(rope_deltas=None);self.sizes=[]
    def _prepare_position_ids_for_generation(self,x,kw):
        self.model.rope_deltas=torch.zeros((x.shape[0],1),dtype=torch.long)
        p=torch.arange(x.shape[-1]).reshape(1,1,-1).repeat(4,x.shape[0],1);p[1:,:,3:]-=1;return p
    def generate(self,**k):
        x=k['input_ids'];past=k.get('past_key_values');l=past.get_seq_length() if past else 0
        if past:
            assert torch.equal(x[:,:l],past.x)
            assert 'pixel_values' not in k
            assert k['position_ids'].shape==(4,x.shape[0],x.shape[-1])
            assert self.model.rope_deltas.shape==(x.shape[0],1)
        self.sizes.append(x.shape[0]);rows=[]
        for row in x.tolist():
            answer=sum(row)%7+20;rows.append([answer,99] if answer%2 else [answer,answer+1,99])
        m=max(map(len,rows));suffix=torch.tensor([r+[0]*(m-len(r)) for r in rows])
        seq=torch.cat((x,suffix),dim=-1)
        if past is not None:
            past.x=seq.clone()
            return SimpleNamespace(sequences=seq,past_key_values=past)
        return SimpleNamespace(sequences=seq,past_key_values=DynamicCache(seq))
class FakeLM:
    def __init__(self):self.model=FakeModel();self.proc=SimpleNamespace(tokenizer=SimpleNamespace(eos_token_id=99,decode=lambda ids,**kw:','.join(map(str,ids))));self.calls=0;self.seconds=0
    def inputs(self,ref,p):return {k:v for k,v in gen_input(tuple(map(int,p.split(','))),image=int(ref)).items() if k not in ('do_sample','max_new_tokens')}
    def gen(self,ref,p,n):
        x=self.inputs(ref,p);y=self.model.generate(**x,max_new_tokens=n,do_sample=False);self.calls+=1
        ids=y[0,x['input_ids'].shape[-1]:].tolist();return {'raw':','.join(map(str,ids[:-1])),'tokens':len(ids),'limit':n,'seconds':0.}

class BatchTests(unittest.TestCase):
    def test_trim_eos_padding(self):
        self.assertEqual(trim_row([21,99,0,0],{99},0,8),[21,99]);self.assertEqual(trim_row([1,2,3],{99},0,3),[1,2,3]);self.assertEqual(trim_row([21,99,99],{99},99,8),[21,99]);self.assertRaises(ValueError,trim_row,[1,99,2],{99},0,8);self.assertRaises(ValueError,trim_row,[1,2],{99},0,8)
    @patch('importlib.metadata.version',return_value='5.16.1')
    def test_batch_equal_serial_and_cache_isolation(self,_):
        qs=['11,12','12,13','13,14','14,15','16,17,18','19,20,21','22,23']
        a=FakeLM();ga=PrefixGenerate(a.model,True);ga.batch_sizes=[]
        with replace(a.model,'generate',ga):serial={q:a.gen('2',q,8) for q in qs}
        b=FakeLM();gb=PrefixGenerate(b.model,True);gb.batch_sizes=[]
        with replace(b.model,'generate',gb):
            batched=generate_many(b,gb,'2',qs,3)
            self.assertEqual(gb.cache.x.shape,(1,5));self.assertEqual(b.model.model.rope_deltas.shape,(1,1))
            b.gen('2','30,31',8)
        self.assertEqual({q:(z['raw'],z['tokens']) for q,z in serial.items()},{q:(z['raw'],z['tokens']) for q,z in batched.items()});self.assertEqual(gb.calls,len(qs)+1);self.assertTrue(any(k>1 for k in b.model.sizes));self.assertEqual(gb.hits,len(qs));self.assertEqual(gb.cache.x.shape,(1,5))
    @patch('importlib.metadata.version',return_value='5.16.1')
    def test_image_change_rejected(self,_):
        b=FakeLM();g=PrefixGenerate(b.model,True);g.batch_sizes=[]
        with replace(b.model,'generate',g):
            generate_many(b,g,'2',['11,12'],2)
            self.assertRaisesRegex(ValueError,'IMAGE_MISMATCH',generate_many,b,g,'3',['12,13','13,14'],2)
    def test_two_wave_matches_serial_question_set_and_decision(self):
        rng=random.Random(53)
        for _ in range(250):
            cs=[{'id':str(i),'role':'baseline' if i<5 else 'rescue','confidence':rng.random(),'box':[float(i),0.,float(i+4),4.]} for i in range(7)];p=plan_candidates(cs);tokens={i:'t'+str(int(i)%4) for i in p['encode']};q='a';answers={s:{'raw':rng.choice(['yes','no','uncertain']),'tokens':1,'limit':8} for i in p['unary'] for s in prompts(tokens[i],q)};calls=[]
            def au(i,j,s):calls.append(s);return answers[s]
            ap=lambda a,b,p:'DIFFERENT';z=controller(cs,p,tokens,q,au,ap,strict_yes);waves=[]
            def gm(qs):waves.extend(qs);return {s:answers[s] for s in qs}
            cache=two_wave(cs,p,tokens,q,gm);w=controller(cs,p,tokens,q,lambda i,j,s:cache[s],ap,strict_yes)
            self.assertEqual(Counter(calls),Counter(waves));self.assertEqual(z,w)
