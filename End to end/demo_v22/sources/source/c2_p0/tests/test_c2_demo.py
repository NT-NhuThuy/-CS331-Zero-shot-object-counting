import json
import sys
from pathlib import Path
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from c2_demo.contracts import (compose, no_gt, sha256, v7_route, v75_gate, validate_instances)
from c2_demo.frozen import load_frozen_b0
from c2_demo.app import _replay


def test_v7_frozen_routes():
    row = dict(baseline_count=15, v4_filtered_count=8, neg_text_count=11,
               neg_text_exemplar_count=9, target_evidence='NONE',
               decision='USE', target_consensus=False)
    assert v7_route(row)[:2] == ('NEG_TEXT_EXEMPLAR', 9)
    row.update(target_evidence='STRONG', target_consensus=True)
    assert v7_route(row)[:2] == ('BASELINE', 15)
    row['baseline_count'] = 0
    assert v7_route(row)[:2] == ('BASELINE_ZERO', 0)


def test_v75_gate_original_composition():
    gate = v75_gate(2, 10, 12, 'YES', {i:'YES' for i in range(6)}, checked=True)
    assert gate['recovery_accepted'] and gate['v75_count'] == 11
    assert compose(2, 1, gate) == 11
    for bad in ('NO','UNCERTAIN','NOT_RUN'):
        gate = v75_gate(2, 10, 12, bad, {i:'YES' for i in range(6)}, checked=True)
        assert not gate['recovery_accepted'] and compose(2, 1, gate) == 1
    assert not v75_gate(2, 10, 12, 'YES', {0:'YES'}, checked=True)['recovery_accepted']
    assert not v75_gate(2, 6, 20, 'YES', {i:'YES' for i in range(6)}, checked=True)['recovery_accepted']


def test_source_and_gt_safety():
    no_gt({'query':'cat','instances':[{'box':[0,0,2,2]}]})
    with pytest.raises(ValueError, match='GT field'):
        no_gt({'ground_truth_count':42})
    validate_instances([{'candidate_id':'a','box_xyxy':[0,0,2,2],'confidence':.9}])
    with pytest.raises(ValueError):
        validate_instances([{'candidate_id':'x','box_xyxy':[0,0,2,2],'confidence':.9},
                            {'candidate_id':'x','box_xyxy':[1,1,3,3],'confidence':.9}])


def test_frozen_b0_strict_pairing(tmp_path):
    img = tmp_path/'photo.png'; Image.new('RGB',(40,30),'blue').save(img)
    qid = 'POS__demo__cat'; digest=sha256(img)
    (tmp_path/'public.json').write_text(json.dumps([{'query_id':qid,'query':'cat','image_sha256':digest}]))
    (tmp_path/'B0.json').write_text(json.dumps({qid:{'count':1,'image_sha256':digest,
        'instances':[{'id':'b1','box':[1,2,15,16],'confidence':.7}]}}))
    rows = load_frozen_b0(tmp_path,qid,img,'cat')
    assert len(rows)==1 and rows[0]['candidate_id']=='b1'
    with pytest.raises(ValueError):
        load_frozen_b0(tmp_path,qid,img,'dog')
    (tmp_path/'B0.json').write_text(json.dumps({qid:{'count':2,'image_sha256':digest,
        'instances':[{'id':'b1','box':[1,2,15,16],'confidence':.7}]}}))
    with pytest.raises(ValueError,match='count'):
        load_frozen_b0(tmp_path,qid,img,'cat')


def test_replay_never_pretends_to_be_live(tmp_path):
    img = tmp_path/'photo.png'; Image.new('RGB',(40,30),'white').save(img)
    qid='CAND__demo__cat'
    payload={qid:{'query':'cat','image_sha256':sha256(img),'count':3,
                 'historical_B0_count':4,'canonical_B0_count':5}}
    file=tmp_path/'history.json'; file.write_text(json.dumps(payload))
    annotated, record, notice, artifact = _replay(str(img),qid,'cat',str(file),'')
    assert annotated.size == (40,30)
    assert record['execution'] == 'HISTORICAL_REPLAY_NO_LIVE_MODEL'
    assert record['canonical_b0_parity']=='FAIL'
    assert 'NOT LIVE' in notice and artifact is None
    with pytest.raises(ValueError,match='SHA'):
        _replay(str(img),qid,'dog',str(file),'')
