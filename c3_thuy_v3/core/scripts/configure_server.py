"""Create a local path config for the archived Thuy research workspace; no downloads."""
import argparse,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,default=ROOT/'configs/local.json');a=p.parse_args()
    base=a.root.expanduser().resolve();zoc=base/'ZOC';repo=zoc/'CountGDPlusPlus_restored';models=zoc/'checkpoints/cyclegrpo_smoke_20261027'
    cfg={'bert_dir':repo/'checkpoints/bert-base-uncased','countgd_checkpoint':repo/'checkpoints/countgd_plusplus.pth','countgd_repo':repo,'cycle_model':models/'CycleGRPO-4B','cycle_source':zoc/'external/CycleGRPO_a0a45c561310','detector_python':zoc/'countgd_runtime_v2/venv/bin/python','samtok_aux':models/'SAMTok_aux','verifier_python':base/'DIFFUSION_STATE/.venv/bin/python'}
    missing=[f'{k}: {v}' for k,v in cfg.items() if not v.exists()]
    if missing:p.error('Missing expected paths (edit configs/local.example.json manually if relocated):\n'+'\n'.join(missing))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x',encoding='utf-8') as f:json.dump({k:str(v) for k,v in cfg.items()},f,indent=2);f.write('\n')
    print('WROTE',a.output,'(paths only; run preflight for hashes)')
if __name__=='__main__':main()
