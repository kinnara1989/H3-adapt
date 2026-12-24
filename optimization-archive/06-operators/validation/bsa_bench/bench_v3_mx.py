"""A5 V3 operator probe. Real routing, synthetic QKV, physical device 4 only."""
import os
from pathlib import Path
import sys

if os.environ.get('ASCEND_RT_VISIBLE_DEVICES') != '4':
    raise RuntimeError('Require ASCEND_RT_VISIBLE_DEVICES=4')

from bench_pair import torch, torch_npu, pair_bsa, timed, dev

mode = int(sys.argv[1])
torch.manual_seed(48)
mask = torch.load(Path(__file__).resolve().parents[1] / 'real_masks/mask_dev0_0.pt',
                  map_location='cpu', weights_only=True).to(dev).contiguous()
shape = (1, mask.shape[1], mask.shape[2] * 64, 128)
q, k, v = [torch.randn(shape, device=dev, dtype=torch.bfloat16) for _ in range(3)]
scale = 128 ** -0.5
print('mode', mode, 'shape', shape, 'mask', mask.shape, flush=True)


def quant():
    if mode == 1:
        return [torch_npu.npu_dynamic_quant(x.reshape(*shape[:2], -1, 64 * 128),
                                            dst_type=torch_npu.float8_e4m3fn)
                for x in (q, k, v)]
    result = []
    for x, axis in ((q, -1), (k, -1), (v, 2)):
        data, scales = torch_npu.npu_dynamic_mx_quant(x, axis=axis, dst_type=torch_npu.float8_e4m3fn)
        if scales.ndim == 4:
            if axis == 2:
                scales = scales.reshape(1, shape[1], -1, 2, 128).transpose(-1, -2).contiguous()
            else:
                scales = scales.reshape(*shape[:3], 2, 2)
        result.append((data, scales))
    return result


ms, tensors = timed(quant)
print('quant ms', ms, [(x.dtype, s.dtype, s.shape) for x, s in tensors], flush=True)
(qq, qs), (kk, ks), (vv, vs) = tensors
qq, kk, vv = (x.reshape(shape) for x in (qq, kk, vv))
scale_types = {} if mode == 1 else {f'{key}_scale_dtype': torch_npu.float8_e8m0fnu for key in 'qkv'}


def call(m, rows, lse):
    return torch.ops.mindiesd.block_sparse_attention(
        query=qq, key=kk, value=vv, block_sparse_mask=m, block_shape=[rows, 64],
        q_input_layout='BNSD', kv_input_layout='BNSD', num_key_value_heads=shape[1],
        scale_value=scale, inner_precise=4, softmax_lse_flag=lse, quant_mode=mode,
        q_dequant_scale=qs, k_dequant_scale=ks, v_dequant_scale=vs,
        **scale_types)


shared, excl, empty = pair_bsa.build_pair_masks(mask)
for m, rows, lse in [(mask, 64, 0), (shared, 128, 1), (excl, 64, 1)]:
    assert m.amax(-1).all().item()
    ref_ms, (ref, _) = timed(lambda: pair_bsa._call_bsa(q, k, v, m, rows, 64, scale, lse))
    print('rows', rows, 'lse', lse, 'bf16 ms', ref_ms, flush=True)
    mx_ms, (out, _) = timed(lambda: call(m, rows, lse))
    delta = (out.float() - ref.float()).abs()
    print('mx ms', mx_ms, 'mae', delta.mean().item(), 'max', delta.max().item(),
          'finite', out.isfinite().all().item(), flush=True)
