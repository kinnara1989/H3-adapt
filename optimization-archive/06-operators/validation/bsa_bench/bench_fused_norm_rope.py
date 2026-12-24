import os, sys, torch, torch_npu
sys.path.insert(0, "/vllm-workspace/vllm-omni")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
torch.npu.set_device(0)
dev = torch.device("npu:0")
print("device", torch.npu.get_device_name(0), flush=True)
from vllm_omni.diffusion.layers.fused_qk_norm_rope import _npu_qk_norm_rope
import h3_fused_qk_norm_rope as fnr

T, H, D = 27408, 56, 128
g = torch.Generator().manual_seed(0)
qkv = torch.randn((T, 3 * H * D), generator=g).to(dev, dtype=torch.bfloat16)
q = qkv[:, : H * D].view(T, H, D)
k = qkv[:, H * D : 2 * H * D].view(T, H, D)
q_w = (torch.randn((D,), generator=g) * 0.1 + 1.0).to(dev, dtype=torch.float32)
k_w = (torch.randn((D,), generator=g) * 0.1 + 1.0).to(dev, dtype=torch.float32)
rt = torch.randn((T, 96), generator=g).to(dev, dtype=torch.bfloat16) * 0.5
rt[:, :48] = torch.cos(rt[:, :48].float()).to(torch.bfloat16)
rt[:, 48:] = torch.sin(rt[:, 48:].float()).to(torch.bfloat16)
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


ref_q, ref_k = _npu_qk_norm_rope(q, k, q_w, k_w, rt, eps, 96)
torch.npu.synchronize()
ms_ref = timed(lambda: _npu_qk_norm_rope(q, k, q_w, k_w, rt, eps, 96))
print(f"npu ref ms={ms_ref:.3f}", flush=True)
for bt, hh in [(8, 4), (16, 4), (32, 4), (16, 8), (32, 2)]:
    try:
        oq, ok = fnr.qk_norm_rope(q, k, q_w, k_w, rt, eps, block_t=bt, heads=hh)
        torch.npu.synchronize()
        dq = (oq.float() - ref_q.float()).abs()
        dk = (ok.float() - ref_k.float()).abs()
        ms = timed(lambda: fnr.qk_norm_rope(q, k, q_w, k_w, rt, eps, block_t=bt, heads=hh))
        print(f"bt={bt} h={hh} ms={ms:.3f} max q={dq.max().item():.5f} k={dk.max().item():.5f} "
              f"mean q={dq.mean().item():.7f} k={dk.mean().item():.7f} bit={torch.equal(oq, ref_q) and torch.equal(ok, ref_k)} nan={oq.isnan().any().item()}", flush=True)
    except Exception as ex:
        print(f"bt={bt} h={hh} FAILED {repr(ex)[:200]}", flush=True)
