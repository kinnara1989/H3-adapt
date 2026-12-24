import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch, torch_npu, triton
import pair_bsa as pb

torch.npu.set_device(0)
dev = torch.device("npu:0")
H, S, D = 2, 256, 128
QB = S // 64
torch.manual_seed(0)
o_s = torch.randn((1, H, S, D), device=dev, dtype=torch.bfloat16)
o_e = torch.randn((1, H, S, D), device=dev, dtype=torch.bfloat16)
ls = torch.randn((1, H, S, 1), device=dev, dtype=torch.float32)
le = torch.randn((1, H, S, 1), device=dev, dtype=torch.float32)
empty = torch.zeros((1, H, QB), device=dev, dtype=torch.bool)
empty[0, 0, 2] = True
empty[0, 1, 0] = True
# torch reference
ls_f, le_f = ls.float(), le.float()
em = torch.repeat_interleave(empty, 64, dim=2).unsqueeze(-1)
le2 = le_f.masked_fill(em, float("-inf"))
ls2 = ls_f.masked_fill(em, 0.0)
L = torch.logaddexp(ls2, le2)
ws = torch.exp(ls2 - L)
we = torch.exp(le2 - L).masked_fill(em, 0.0)
ref = (o_s.float() * ws + o_e.float() * we).to(torch.bfloat16)
out = pb.pair_combine(o_s, o_e, ls, le, empty, block_r=64)
torch.npu.synchronize()
d = (out.float() - ref.float()).abs()
print("maxdiff", d.max().item(), "mean", d.mean().item(), "nan", out.isnan().any().item())
# check per-row errors
row_err = d.amax(dim=(0, 3))
bad = (row_err > 1e-2).nonzero().flatten()
print("bad rows count", bad.numel(), "first", bad[:20].tolist())
if bad.numel():
    h, s = int(bad[0].item() // S), int(bad[0].item() % S)
    print("sample h,s", h, s, "block", s // 64)
    print("out", out[0, h, s, :4].tolist(), "ref", ref[0, h, s, :4].tolist())
    print("ls", ls[0, h, s, 0].item(), "le", le[0, h, s, 0].item(), "empty", bool(empty[0, h, s // 64]))
