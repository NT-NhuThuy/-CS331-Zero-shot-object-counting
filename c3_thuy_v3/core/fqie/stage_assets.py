"""Validate only assets consumed by each stage, without dropping any full-run checks."""
from pathlib import Path
from .assets import LOCK,verify_files,verifier_assets
from .policy import load


def assets_for_stage(local,stage,shared):
    if not shared:return verifier_assets(local)
    a=load(LOCK)['cyclegrpo'];source=local['cycle_source'];model=local['cycle_model'];aux=Path(local['samtok_aux'])
    if stage=='encode':
        verify_files(source,a['source_files']);verify_files(aux,a['aux_files'])
    elif stage=='verify':verify_files(model,a['model_files'])
    else:raise ValueError('BAD_ASSET_STAGE')
    return {'source':source,'lock':{'model_dir':model,'sam2_path':str(aux/'sam2.1_hiera_large.pt'),'vq_sam2_path':str(aux/'mask_tokenizer_256x2.pth')}}
