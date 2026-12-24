import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch, torch_npu, triton, triton.language as tl
import pair_bsa as pb

torch.npu.set_device(0)
dev = torch.device("npu:0")


@triton.jit
def k_bf16(a, out, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    v = tl.load(a + offs, mask=m, other=0.0).to(tl.float32)
    tl.store(out + offs, v * 2.0, mask=m)


def test_small(o_s, o_e, ls, le, empty, name):
    H, S, D = o_s.shape[1], o_s.shape[2], o_s.shape[3]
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
    print(f"[{name}] maxdiff {d.max().item():.6f} mean {d.mean().item():.6f}")
    print("  out[0,0,0,:4]", out[0, 0, 0, :4].tolist(), "ref", ref[0, 0, 0, :4].tolist())
    print("  os[0,0,0,:4]", o_s[0, 0, 0, :4].tolist(), "oe", o_e[0, 0, 0, :4].tolist())
    print("  ws ref", ws[0, 0, 0, 0].item(), "we ref", we[0, 0, 0, 0].item())


# bf16 cast test
a = torch.arange(8, device=dev, dtype=torch.bfloat16)
o = torch.empty(8, device=dev, dtype=torch.float32)
k_bf16[(1,)](a, o, 8, BLOCK=16)
torch.npu.synchronize()
print("bf16 cast test", a.tolist(), "->", o.tolist())

H, S, D = 2, 256, 128
QB = S // 64
empty = torch.zeros((1, H, QB), device=dev, dtype=torch.bool)
empty[0, 0, 2] = True
empty[0, 1, 0] = True
ls = torch.zeros((1, H, S, 1), device=dev, dtype=torch.float32)
le = torch.full((1, H, S, 1), -100.0, device=dev, dtype=torch.float32)
test_small(torch.ones((1, H, S, D), device=dev, dtype=torch.bfloat16),
           torch.zeros((1, H, S, D), device=dev, dtype=torch.bfloat16), ls, le, empty, "ones/zero")
ls2 = torch.zeros((1, H, S, 1), device=dev, dtype=torch.float32)
le2 = torch.zeros((1, H, S, 1), device=dev, dtype=torch.float32)
torch.manual_seed(0)
os_ = (torch.rand((1, H, S, D), device=dev, dtype=torch.bfloat16) - 0.5)
oe_ = (torch.rand((1, H, S, D), device=dev, dtype=torch.bfloat16) - 0.5)
test_small(os_, oe_, ls2, le2, empty, "equal-lse")
