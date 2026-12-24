import os, sys, torch, torch_npu
sys.path.insert(0, "/vllm-workspace/vllm-omni")
torch.npu.set_device(0)
dev = torch.device("npu:0")
from vllm_omni.diffusion.layers.fused_qk_norm_rope import _npu_qk_norm_rope, _npu_apply_rope_table

T, H, D = 128, 56, 128
g = torch.Generator().manual_seed(1)
q = torch.randn((T, H, D), generator=g).to(dev, dtype=torch.bfloat16)
k = torch.randn((T, H, D), generator=g).to(dev, dtype=torch.bfloat16)
q_w = (torch.randn((D,), generator=g) * 0.1 + 1.0).to(dev, dtype=torch.float32)
k_w = (torch.randn((D,), generator=g) * 0.1 + 1.0).to(dev, dtype=torch.float32)
rt = torch.randn((T, 96), generator=g).to(dev, dtype=torch.bfloat16) * 0.5
rt[:, :48] = torch.cos(rt[:, :48].float()).to(torch.bfloat16)
rt[:, 48:] = torch.sin(rt[:, 48:].float()).to(torch.bfloat16)
eps = 1e-6
ref_q, ref_k = _npu_qk_norm_rope(q, k, q_w, k_w, rt, eps, 96)
torch.npu.synchronize()

def manual(x, w, rt, round_norm_bf16=False, apply_weight_after=False):
    xf = x.float()
    inv = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + eps)
    if apply_weight_after:
        n = (xf * inv).to(torch.bfloat16).float()
        n = n * w.float()
        if round_norm_bf16:
            n = n.to(torch.bfloat16).float()
    else:
        n = xf * inv * w.float()
        if round_norm_bf16:
            n = n.to(torch.bfloat16).float()
    cos = rt[:, :48].float().unsqueeze(1)  # [T,1,48]
    sin = rt[:, 48:].float().unsqueeze(1)
    out = n.clone()
    a = n[..., :48]
    b = n[..., 48:96]
    out[..., :48] = a * cos - b * sin
    out[..., 48:96] = b * cos + a * sin
    return out.to(torch.bfloat16)

for rb in [False, True]:
    for aw in [False, True]:
        mq = manual(q, q_w, rt, rb, aw)
        d = (mq.float() - ref_q.float()).abs()
        print(f"round_norm={rb} weight_after={aw}: max={d.max().item():.6f} mean={d.mean().item():.6f} bit={torch.equal(mq, ref_q)}")
# also check npu_rms_norm output vs manual
import torch_npu
qnorm = torch_npu.npu_rms_norm(q, q_w, epsilon=eps)[0]
xf = q.float(); inv = torch.rsqrt((xf*xf).mean(-1,keepdim=True)+eps)
for name, n in [("fp32", xf*inv*q_w.float()), ("bf16", (xf*inv*q_w.float()).to(torch.bfloat16)),
                ("bf16_pre_w", (xf*inv).to(torch.bfloat16).float()*q_w.float()),
                ("bf16_pre_w_cast", ((xf*inv).to(torch.bfloat16).float()*q_w.float()).to(torch.bfloat16))]:
    d = (n.to(torch.bfloat16).float() - qnorm.float()).abs()
    print("rms variant", name, "max", d.max().item(), "mean", d.mean().item(), "bit", torch.equal(n.to(torch.bfloat16), qnorm))
PY_END = None
