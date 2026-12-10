"""Process-local, stage-scoped model residency. Full locked assets verified once per session.
No persistent image features, predictions, or region evidence across requests.
Restart the session when changing any model files or config. Not a multi-user service.
"""
import time
from .policy import require

class Resident:
    def __init__(self):
        self.local=None; self.stage=None; self.model=None
    def _bind(self,local,stage):
        if self.local is not None:
            require(self.local==local and self.stage==stage,'RESIDENT_CONFIG_OR_STAGE_CHANGED')
        else:self.local=dict(local);self.stage=stage
    def get(self,local,stage,loader):
        self._bind(local,stage)
        if self.model is not None:
            return self.model,{'asset_validation':0.,'model_load':0.,'resident_hit':True}
        import torch
        from .stage_assets import assets_for_stage
        t=time.monotonic(); assets=assets_for_stage(local,stage,True); val=time.monotonic()-t
        t=time.monotonic(); model=loader(assets);torch.cuda.synchronize();loading=time.monotonic()-t
        self.model=model
        return model,{'asset_validation':val,'model_load':loading,'resident_hit':False}
    def get_detector(self,local,loader):
        self._bind(local,'detect')
        if self.model is None:self.model=loader()
        return self.model
