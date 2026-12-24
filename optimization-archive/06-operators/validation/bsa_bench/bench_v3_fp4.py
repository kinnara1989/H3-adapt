"""BSA-03: compare native FP4 with A10 on identical tile64 routes."""
import os
from pathlib import Path

if os.environ.get('ASCEND_RT_VISIBLE_DEVICES') != '4':
    raise RuntimeError('Use physical NPU 4 only')

from bench_pair import torch, torch_npu, pair_bsa, timed, dev
from mindiesd.layers.flash_attn.sparse_flash_attn_rf_v3 import _get_rot_matrices, _mxfp4_quant_qkv
from mindiesd.layers.flash_attn.sparse_flash_attn_rf_v3 import _eagle_qbsa_quant_qkv

backend = os.getenv('BSA_PROBE', 'fp4')

torch.manual_seed(48)
mask = torch.load(Path(__file__).resolve().parents[1] / 'real_masks/mask_dev0_0.pt',
                  map_location='cpu', weights_only=True).to(dev).contiguous()
shape = (1, mask.shape[1], mask.shape[2] * 64, 128)
q, k, v = [torch.randn(shape, device=dev, dtype=torch.bfloat16) for _ in range(3)]
rot = _get_rot_matrices(dev, q.dtype, 128)
scale = 128 ** -0.5
assert mask.amax(-1).all().item()
print('shape', shape, 'mask', mask.shape)


def quant():
    if backend == 'eagle':
        return _eagle_qbsa_quant_qkv(q, k, v, block_size_q=64, layout='BNSD')
    return _mxfp4_quant_qkv(q, k, v, *rot, layout='BNSD')


def attention(args):
    x, y, z, sx, sy, sz = args
    if backend == 'eagle':
        return torch.ops.mindiesd.eagle_quant_block_sparse_attention(
            query=x, key=y, value=z.view(torch.int8), block_sparse_mask=mask,
            block_shape=[64, 64], q_input_layout='BNSD', kv_input_layout='BNSD',
            num_key_value_heads=shape[1], scale_value=scale, inner_precise=4,
            softmax_lse_flag=0, query_scale=sx, key_scale=sy, value_scale=sz,
            query_dtype=torch.int8, key_dtype=torch.int8, value_dtype=torch_npu.float8_e4m3fn,
            output_dtype=torch.bfloat16)[0]
    fp4, e8 = torch_npu.float4_e2m1fn_x2, torch_npu.float8_e8m0fnu
    return torch.ops.mindiesd.block_sparse_attention(
        query=x, key=y, value=z, block_sparse_mask=mask, block_shape=[64, 64],
        q_input_layout='BNSD', kv_input_layout='BNSD', num_key_value_heads=shape[1],
        scale_value=scale, inner_precise=4, softmax_lse_flag=0, quant_mode=2,
        q_dequant_scale=sx, k_dequant_scale=sy, v_dequant_scale=sz,
        q_dtype=fp4, k_dtype=fp4, v_dtype=fp4,
        q_scale_dtype=e8, k_scale_dtype=e8, v_scale_dtype=e8)[0]


prep, args = timed(quant)
print('prep_ms', prep, [a.shape for a in args])
kernel, _ = timed(lambda: attention(args))
print('kernel_ms', kernel)
base, ref = timed(lambda: pair_bsa.paired_block_sparse_attention(q, k, v, mask, 64, scale))
total, out = timed(lambda: attention(quant()))
delta = (out.float() - ref.float()).abs()
print('pair_ms', base, backend + '_total_ms', total, 'saved_200_s', (base-total)*0.2,
      'mae', delta.mean().item(), 'max', delta.max().item(), 'finite', out.isfinite().all().item(),
      'cos', torch.nn.functional.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0).item())
