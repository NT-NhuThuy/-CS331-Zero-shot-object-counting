"""Exact factorization of frozen VQ_SAM2.forward(reconstruct_mask=False).
The locked SAM2 encoder's encode_mask_box_input reads sam_states without mutation.
Preserve all region prompts, original rasterization, normalization and quantizer.
"""
from .region_encoder import pixel_bounds_from_xyxy, native_region_token
from .shared_compute import Memo,replace


def encode_all(image_path, boxes, vq, shared):
    import numpy as np
    import torch
    from PIL import Image
    from .region_encoder import encode_rectangle_region_native
    if not boxes:return {}, {'requests':0,'actual_forwards':0,'hits':0,'region_forwards':0,'raster_cache_hits':0,'image_preprocess_calls':0}
    vq.eval();sam=vq.model;result={};rcache={};rforwards=0
    with torch.inference_mode():
        if shared:
            with Image.open(image_path) as src: image=src.convert('RGB')
            w,h=image.size
            pixels=torch.from_numpy(np.asarray(image.resize((1024,1024))).copy()).permute(2,0,1).contiguous().unsqueeze(0).to(vq.dtype).to(vq.device)
            # Factor the *same* original VQ forward at the image/region boundary.
            pixels=torch.stack([sam.preprocess_image(pixel) for pixel in pixels])
            states=sam.get_sam2_embeddings(pixels,expand_size=1)
            whwh=torch.tensor([[w,h,w,h]],dtype=torch.float32)
            for cid,box in boxes.items():
                l,t,r,b=pixel_bounds_from_xyxy(box,w,h); key=(l,t,r,b)
                if key not in rcache:
                    # masks_to_boxes returns INCLUSIVE maxima; rectangle pixels are half-open.
                    m=torch.zeros((1,h,w),dtype=torch.uint8);m[:,t:b,l:r]=1
                    norm=(torch.tensor([[l,t,r-1,b-1]],dtype=torch.float32)/whwh).to(vq.device)
                    embeds=sam.encode_mask_box_input(states,[m.to(vq.device)],norm)
                    embeds=vq.concate_mask_embeds(embeds.reshape(1,1,-1).contiguous())
                    _,_,code=vq.quantizer(embeds,False)
                    codes=code.reshape(-1).detach().cpu().tolist()
                    if len(codes)!=2:raise RuntimeError('UNEXPECTED_CODEBOOK_DEPTH')
                    rcache[key]=native_region_token(int(codes[0]),int(codes[1]));rforwards+=1
                result[cid]=rcache[key]
            stats={'requests':rforwards,'actual_forwards':1,'hits':rforwards-1,'image_preprocess_calls':1}
        else:
            memo=Memo(sam.get_sam2_embeddings,False)
            with replace(sam,'get_sam2_embeddings',memo):
                for cid,box in boxes.items():
                    result[cid]=encode_rectangle_region_native(image_path,box,vq)['mask_tokens'];rforwards+=1
            stats={**memo.stats(),'image_preprocess_calls':rforwards}
        if torch.cuda.is_available():torch.cuda.synchronize()
    return result,{**stats,'region_forwards':rforwards,'raster_cache_hits':len(boxes)-rforwards}
