"""Run in fasth3-omni: compare packed layouts and exact BSA masks on NPU."""
import math
import os
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch_npu
import mindiesd.layers.flash_attn.sparse_flash_attn

root = Path(__file__).resolve().parents[1] / 'optimizations'
sys.path.insert(0, str(root))
import h3_fused_layout as layout
sys.modules['vllm_omni.diffusion.attention.ops.h3_fused_layout'] = layout
torch.npu.set_device(0)
torch.manual_seed(48)
mod = runpy.run_path(str(root / 'fastvideo_h3.a10.py'))
forward = mod['MiniMaxH3VSAImpl']._forward_h3_npu
impl = SimpleNamespace(topk=3, softmax_scale=128**-0.5)


def check(tile, sparsity, ref=None):
    prefix = (65, 2)
    spans = []
    extra = {'vsa_h3_tile_size': tile, 'vsa_h3_sparsity': sparsity}
    if tile == 128:
        prefix = (65, 5*8*17, 2)
        spans.append(SimpleNamespace(start=65, latent_grid=(5,8,17), role='reference'))
        extra.update(vsa_h3_ref_policy='p2_multi_region', vsa_h3_ref_keep_rate=ref)
    extra['vsa_h3_prefix_segments'] = prefix
    shape = (9, 8, 17)
    spans.append(SimpleNamespace(start=sum(prefix), latent_grid=shape, role='target'))
    meta = SimpleNamespace(extra=extra, video_layout=SimpleNamespace(video_spans=spans))
    qkv = [torch.randn((1,sum(prefix)+math.prod(shape),2,128), device='npu',
                       dtype=torch.bfloat16) for _ in range(3)]
    if tile == 128:
        regions = tuple((s.start,s.latent_grid) for s in spans)
        _, sizes, _, _, p, bounds = mod['_get_h3_multiregion_tile_metadata'](prefix, regions, qkv[0].device)
    else:
        _, sizes, _, _, p, n = mod['_get_h3_tile_metadata'](prefix,shape,qkv[0].device)
        bounds = [(p,p+n)]
    nb = len(sizes)
    calls = []
    def capture(**kw):
        assert kw['block_shape'] == [tile, tile]
        calls.append([kw[k] for k in ('query','key','value','block_sparse_mask')])
        return kw['query'], None
    with patch.dict(forward.__globals__, {'_get_gate_compress': lambda _: None}), \
         patch.object(torch.ops.mindiesd, 'block_sparse_attention', capture), \
         patch.dict(os.environ, FASTH3_BSA_PAIR='0'):
        for fused, triple in [('0','0'),('1','0'),('1','1')]:
            os.environ.update(FASTH3_FUSED_LAYOUT=fused, FASTH3_POOL3=triple)
            out = forward(impl, *qkv, meta)
            torch.testing.assert_close(out, qkv[0], atol=0, rtol=0)
    for call in calls[1:]:
        torch.testing.assert_close(call, calls[0], atol=0, rtol=0)
    mask = calls[-1][-1].cpu()
    assert mask[:,:,:p,:nb].all() and mask[:,:,:nb,:p].all()
    if nb % 2:
        assert not mask[..., -1].any() and mask[..., -1, 0].all()
    counts = []
    for start, end in bounds:
        rate = ref if end != nb else (1-sparsity if sparsity is not None else None)
        count = impl.topk if rate is None else math.ceil(rate*(end-start))
        assert (mask[:,:,p:nb,start:end].sum(-1) == count).all()
        counts.append(count)
    print(f'{tile=} {sparsity=} {ref=} {nb=} {counts=} QKV+mask+untile exact', flush=True)


check(64, None)
check(64, .9)
check(64, .8)
check(128, .9, .1)
check(128, .8, .25)
