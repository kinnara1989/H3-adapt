import os, sys, torch, torch_npu
sys.path.insert(0, "/vllm-workspace/vllm-omni")
torch.npu.set_device(0)
dev = torch.device("npu:0")
print("device", torch.npu.get_device_name(0), flush=True)
from vllm_omni.diffusion.layers.fused_qk_norm_rope import _npu_qk_norm_rope, _launch_fused_qk_norm_rope

T, H, D = 27408, 56, 128
rotary = 96
g = torch.Generator(device="cpu").manual_seed(0)
# qkv-like storage: q/k are strided views [T,H,D] into [T, 3*H*D]
qkv = torch.randn((T, 3 * H * D), generator=g).to(dev, dtype=torch.bfloat16)
q = qkv[:, : H * D].view(T, H, D)
k = qkv[:, H * D : 2 * H * D].view(T, H, D)
q_w = torch.randn((D,), generator=g).to(dev, dtype=torch.float32) * 0.1 + 1.0
k_w = torch.randn((D,), generator=g).to(dev, dtype=torch.float32) * 0.1 + 1.0
rope_table = torch.randn((T, rotary), generator=g).to(dev, dtype=torch.bfloat16) * 0.5
# keep cos/sin valid-ish
rope_table[:, :48] = torch.cos(rope_table[:, :48].float()).to(torch.bfloat16)
rope_table[:, 48:] = torch.sin(rope_table[:, 48:].float()).to(torch.bfloat16)
eps = 1e-6


def timed(fn, warm=2, rep=5):
    for _ in range(warm):
        fn()
    torch.npu.synchronize()
    s = torch.npu.Event(enable_timing=True)
    e = torch.npu.Event(enable_timing=True)
    s.record()
    for _ in range(rep):
        fn()
    e.record()
    torch.npu.synchronize()
    return s.elapsed_time(e) / rep


ref_q, ref_k = _npu_qk_norm_rope(q, k, q_w, k_w, rope_table, eps, rotary)
torch.npu.synchronize()
print("ref shapes", ref_q.shape, ref_q.stride(), ref_q.dtype, "q w", q_w.dtype, flush=True)
ms_ref = timed(lambda: _npu_qk_norm_rope(q, k, q_w, k_w, rope_table, eps, rotary))
print(f"npu ref ms={ms_ref:.3f}", flush=True)
try:
    out_q, out_k = _launch_fused_qk_norm_rope(q, k, q_w, k_w, rope_table, eps, interleaved=False)
    torch.npu.synchronize()
    dq = (out_q.float() - ref_q.float()).abs()
    dk = (out_k.float() - ref_k.float()).abs()
    print(f"triton shapes {out_q.shape} {out_q.stride()} maxdiff q={dq.max().item():.6f} k={dk.max().item():.6f} "
          f"mean q={dq.mean().item():.6f} k={dk.mean().item():.6f} nan={out_q.isnan().any().item()} "
          f"bit_equal={torch.equal(out_q, ref_q) and torch.equal(out_k, ref_k)}", flush=True)
    ms_tr = timed(lambda: _launch_fused_qk_norm_rope(q, k, q_w, k_w, rope_table, eps, interleaved=False))
    print(f"triton ms={ms_tr:.3f}", flush=True)
except Exception as ex:
    import traceback
    print("triton FAILED", repr(ex)[:400], flush=True)
    traceback.print_exc()
