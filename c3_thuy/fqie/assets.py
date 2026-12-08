"""Relocatable external dependency contract; fail closed on known hash mismatches."""
import importlib.metadata as metadata
import os
from pathlib import Path
from .policy import load, sha, require
ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT/'configs/assets.lock.json'
KEYS = ('countgd_repo','countgd_checkpoint','bert_dir','cycle_source','cycle_model','samtok_aux','detector_python','verifier_python')

def local_config(path):
    path = Path(path).expanduser().resolve()
    cfg = load(path)
    require(set(cfg)==set(KEYS), 'Expected exactly the keys in configs/local.example.json')
    return {k:os.path.abspath(path.parent/Path(v).expanduser()) for k,v in cfg.items()}

def verify_files(root, files):
    root=Path(root)
    for name,h in files.items():
        p=root/name
        require(p.is_file(), f'MISSING_ASSET {p}')
        require(sha(p)==h, f'ASSET_HASH_MISMATCH {p}')

def detector_config(local):
    d=load(LOCK)['detector']; repo=Path(local['countgd_repo']); ckpt=Path(local['countgd_checkpoint'])
    verify_files(repo,d['source_files'])
    require(ckpt.is_file() and sha(ckpt)==d['checkpoint_sha256'], 'DETECTOR_CHECKPOINT_MISMATCH')
    require((Path(local['bert_dir'])/'config.json').is_file(), 'BERT_CONFIG_MISSING')
    n=dict(d['config'],repo=str(repo),checkpoint=str(ckpt),bert_dir=local['bert_dir'])
    return n

def check_detector_env():
    env=load(LOCK)['detector']['env']
    for k,v in env.items():
        try: actual=metadata.version(k)
        except metadata.PackageNotFoundError: actual=None
        require(actual==v, f'DETECTOR_ENV_MISMATCH {k}: expected {v}, found {actual}')

def verifier_assets(local):
    a=load(LOCK)['cyclegrpo']; source=local['cycle_source']; model=local['cycle_model']; aux=Path(local['samtok_aux'])
    verify_files(source,a['source_files']); verify_files(model,a['model_files']); verify_files(aux,a['aux_files'])
    return {'source':source,'lock':{'model_dir':model,'sam2_path':str(aux/'sam2.1_hiera_large.pt'),'vq_sam2_path':str(aux/'mask_tokenizer_256x2.pth')}}
