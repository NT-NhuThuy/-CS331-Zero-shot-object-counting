import json,tempfile,unittest
from pathlib import Path
from demo.examples import CASES,example
from demo.view import stages,replay,render
from fqie.policy import sha
class DemoTests(unittest.TestCase):
    def test_all_examples(self):
        for case,expected in zip(CASES,[(3,2,4,3),(2,0,0,0),(1,1,3,2)]):
            for m in ['fqie','jier']:
                im,z=example(case,m);r=render(im,z,'synthetic');self.assertEqual(tuple(x[1] for x in r[3]),expected)
                self.assertEqual(z['origin'],'synthetic-manual-evidence')
    def test_triangle_cost(self):
        _,z=example(CASES[0],'jier');self.assertEqual(z['illustrative_pairwise_calls'],9);self.assertEqual(z['illustrative_identity_calls'],6)
    def test_replay_validation(self):
        im,z=example(CASES[0],'fqie')
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'image.png';j=Path(tmp)/'record.json';im.save(p);z['image_sha256']=sha(p)
            j.write_text(json.dumps(z))
            with self.assertRaises(ValueError):replay(j,p)
            # Simulate a live-shaped record for testing ONLY; this is not genuine neural evidence.
            z['origin']='live-neural-candidate';j.write_text(json.dumps(z));_,r=replay(j,p);self.assertEqual(r['count'],3)
            z['image_sha256']='bad';j.write_text(json.dumps(z))
            with self.assertRaises(ValueError):replay(j,p)
    def test_incomplete_evidence(self):
        _,z=example(CASES[0],'fqie');z['relations'].pop()
        with self.assertRaises(ValueError):stages(z)
    def test_mismatching_count(self):
        _,z=example(CASES[0],'fqie');z['count']=9
        with self.assertRaises(ValueError):stages(z)
if __name__=='__main__':unittest.main()
