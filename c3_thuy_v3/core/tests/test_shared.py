import unittest, tempfile, random
from unittest.mock import patch
from pathlib import Path
from types import SimpleNamespace
from dataclasses import dataclass
from collections import UserDict
import torch
from PIL import Image
from fqie.shared_compute import Memo,PrefixGenerate,replace,clone,equal
from fqie.region_shared import encode_all
from fqie.evidence import plan_candidates,verify,strict_yes
from fqie.reconciliation import infer,decode_pairs
from fqie.decision_controller import controller
from benchmark import compare

torch.set_num_threads(1)

@dataclass
class Output:
    pooler_output:object
    deepstack_features:object

class DynamicCache:
    def __init__(self,x):self.x=x.clone()
    def get_seq_length(self):return self.x.shape[-1]
    def crop(self,n):self.x=self.x[:,:n]

class FakeLM:
    config=SimpleNamespace(model_type='qwen3_vl',image_token_id=9,vision_end_token_id=10,text_config=SimpleNamespace(layer_types=['full_attention']))
    generation_config=SimpleNamespace(use_cache=True,num_beams=1,prefill_chunk_size=None,cache_implementation=None)
    def __init__(self):self.seen=[]
    def _prepare_position_ids_for_generation(self,x,kw):
        # Stand-in for full 4-D multimodal positions, invariant before question.
        p=torch.arange(x.shape[-1]).reshape(1,1,-1).repeat(4,1,1);p[1:,:,3:]-=1;return p
    def generate(self,**k):
        x=k['input_ids'];past=k.get('past_key_values');l=past.get_seq_length() if past is not None else 0
        if past is not None:
            assert torch.equal(x[:,:l],past.x)
            assert 'pixel_values' not in k and 'image_grid_thw' not in k
            assert torch.equal(k['position_ids'],self._prepare_position_ids_for_generation(x,{}))
        else:assert 'pixel_values' in k
        self.seen.append(x.shape[-1]-l)
        answer=x.sum(dim=-1,keepdim=True)%31
        return SimpleNamespace(sequences=torch.cat((x,answer),dim=-1),past_key_values=DynamicCache(torch.cat((x,answer),dim=-1)))

def gen_input(suffix=(11,12),image=2):
    x=torch.tensor([[1,8,9,9,10,*suffix]])
    return dict(input_ids=x,attention_mask=torch.ones_like(x),mm_token_type_ids=(x==9).long(),pixel_values=torch.tensor([[image,3.]]),image_grid_thw=torch.tensor([[1,2,4]]),do_sample=False,max_new_tokens=8)

class FakeSAM:
    def __init__(self):self.calls=0;self.pre=0;self.reg=0
    def preprocess_image(self,p):self.pre+=1;return p/255
    def get_sam2_embeddings(self,p,expand_size=1):self.calls+=1;return {'x':p.mean().reshape(1,1)}
    def encode_mask_box_input(self,state,masks,boxes):
        self.reg+=1;return torch.cat((state['x'],masks[0].sum().float().reshape(1,1)/100,boxes),dim=-1)
class FakeVQ:
    dtype=torch.float32;device=torch.device('cpu')
    def __init__(self):self.model=FakeSAM()
    def eval(self):return self
    def concate_mask_embeds(self,x):return x
    def quantizer(self,x,freeze_codebook):
        a=(x.sum()*101).round().long()%256;b=(x.flatten()[-1]*10000).round().long()%256
        return x,x,torch.stack([a,b]).view(1,1,2)
    def __call__(self,p,m,b,reconstruct_mask=False):
        p=torch.stack([self.model.preprocess_image(z) for z in p]);st=self.model.get_sam2_embeddings(p,expand_size=1)
        e=self.model.encode_mask_box_input(st,m,b);e=self.concate_mask_embeds(e.reshape(1,1,-1).contiguous());return SimpleNamespace(quant_codes=self.quantizer(e,False)[2])

class SharedTests(unittest.TestCase):
    def test_memo_mutation_and_input_mismatch(self):
        def f(x,grid):return Output(x*2,[grid.clone()])
        m=Memo(f,True);x=torch.ones(2);g=torch.ones(1)
        z=m(x,grid=g);z.pooler_output.fill_(99);z.deepstack_features[0].fill_(99)
        z=m(x.clone(),grid=g.clone());self.assertEqual(z.pooler_output.tolist(),[2.,2.]);self.assertEqual(z.deepstack_features[0].tolist(),[1.])
        m(x+1,grid=g);self.assertEqual(m.stats(),{'requests':3,'actual_forwards':2,'hits':1})
    def test_processor_cache_container(self):
        im=Image.new('RGB',(4,4),(23,7,9));m=Memo(lambda images:UserDict(pixel_values=torch.tensor([images[0].getpixel((0,0))])),True)
        a=m([im]);a['pixel_values'].zero_();b=m([im.copy()]);self.assertEqual(b['pixel_values'].tolist(),[[23,7,9]])
        im.putpixel((0,0),(9,8,7));c=m([im]);self.assertEqual(c['pixel_values'].tolist(),[[9,8,7]]);self.assertEqual(m.hits,1)
    def test_context_restores_on_exception(self):
        class X:
            def f(self):return 1
        x=X()
        with self.assertRaisesRegex(ValueError,'bad'):
            with replace(x,'f',lambda:2):self.assertEqual(x.f(),2);raise ValueError('bad')
        self.assertEqual(x.f(),1);self.assertNotIn('f',vars(x))
    @patch('importlib.metadata.version',return_value='5.16.1')
    def test_prefix_cache_crops_and_retains_suffix(self,_):
        m=FakeLM();f=PrefixGenerate(m,True);ref=PrefixGenerate(FakeLM(),False)
        for suf in ((11,12),(13,14,15),(11,12),(17,)):
            x=gen_input(suf);a=f(**x);b=ref(**x);self.assertTrue(torch.equal(a,b));self.assertEqual(f.cache.get_seq_length(),5)
        self.assertEqual(m.seen,[7,3,2,1]);self.assertEqual(f.hits,3);self.assertEqual(f.reused_tokens,15)
    @patch('importlib.metadata.version',return_value='5.16.1')
    def test_prefix_rejects_image_change(self,_):
        f=PrefixGenerate(FakeLM(),True);f(**gen_input())
        with self.assertRaisesRegex(RuntimeError,'SHARED_PREFIX_INPUT_MISMATCH'):f(**gen_input(image=3))
    @patch('importlib.metadata.version',return_value='5.16.1')
    def test_prefix_rejects_missing_mm_types(self,_):
        f=PrefixGenerate(FakeLM(),True);x=gen_input();x.pop('mm_token_type_ids')
        with self.assertRaisesRegex(RuntimeError,'MM_TOKEN'):f(**x)
    @patch('importlib.metadata.version',return_value='5.15.0')
    def test_prefix_rejects_wrong_version(self,_):
        with self.assertRaisesRegex(RuntimeError,'5.16.1'):PrefixGenerate(FakeLM(),True)
    def test_factorized_encoder_matches_original_cpu(self):
        rng=random.Random(42)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'image.png';im=Image.new('RGB',(37,29),(15,100,240));im.putpixel((4,5),(200,0,30));im.save(path)
            boxes={'one':[0.,0.,.7,.8],'two':[.3,.5,1.9,2.1],'edge':[36.1,28.1,37.,29.],'dup':[.01,.01,.8,.9]}
            for i in range(25):
                x=rng.uniform(0,35);y=rng.uniform(0,27);boxes[str(i)]=[x,y,rng.uniform(x+.01,37),rng.uniform(y+.01,29)]
            eager=FakeVQ();shared=FakeVQ();a,ast=encode_all(path,boxes,eager,False);b,bst=encode_all(path,boxes,shared,True)
            self.assertEqual(a,b);self.assertEqual(ast['actual_forwards'],len(boxes));self.assertEqual(bst['actual_forwards'],1);self.assertEqual(shared.model.calls,1);self.assertEqual(shared.model.pre,1);self.assertGreaterEqual(bst['raster_cache_hits'],1)
    def test_lazy_matches_original_policy(self):
        rng=random.Random(12)
        for _ in range(500):
            cs=[{'id':str(i),'role':'baseline' if i<4 else 'rescue','confidence':rng.random(),'box':[float(i),0.,float(i+4),4.]} for i in range(6)]
            p=plan_candidates(cs);tok={i:'tok'+i for i in p['encode']};unary={i:[rng.choice(['yes','no','uncertain']) for _ in range(2)] for i in p['unary']};rel={tuple(sorted(e)):rng.choice(['SAME','DIFFERENT','UNRESOLVED']) for e in p['pairs']}
            def au(i,j,prompt):return {'raw':unary[i][j],'tokens':1,'limit':8}
            def ap(a,b,prompt):return rel[tuple(sorted((a,b)))];
            a=controller(cs,p,tok,'q',au,ap,strict_yes,True);b=controller(cs,p,tok,'q',au,ap,strict_yes,False)
            self.assertEqual(a['arms'],b['arms']);self.assertEqual(a['groups'],b['groups'])
            states={i:('TARGET' if u==['yes','yes'] else 'NON_TARGET' if u==['no','no'] else 'UNRESOLVED') for i,u in unary.items()}
            original=infer(cs,states,rel);self.assertEqual(original['instances'],b['arms']['F3_consolidated']);self.assertEqual(original['trace']['identity_groups'],b['groups'])
    def test_benchmark_fails_changed_tokens_even_with_equal_count(self):
        r={'ids':[1],'prompt_ids_sha256':'x','max_new_tokens':8,'output_logits':False}
        a=dict(generated=[r],retained_native=['a'],admitted_rescue=[],groups=[['a']],instances=[{'id':'a'}],count=1,raw_evidence={})
        b={**a,'generated':[{**r,'ids':[2]}]};self.assertFalse(compare(a,b,[],[],{}, {},True)['pass'])
        self.assertTrue(compare(a,a,[],[],{}, {},True)['pass'])
    def test_benchmark_empty(self):
        a=dict(generated=[],retained_native=[],admitted_rescue=[],groups=[],instances=[],count=0,raw_evidence={});self.assertTrue(compare(a,a,[],[],{}, {},False)['pass'])

if __name__=='__main__':unittest.main()
