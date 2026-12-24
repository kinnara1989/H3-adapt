import torch, torch_npu, triton, triton.language as tl
torch.npu.set_device(0)
dev = torch.device("npu:0")


@triton.jit
def k_exp(x, out_e, out_l, out_log2, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    v = tl.load(x + offs, mask=m, other=0.0).to(tl.float32)
    tl.store(out_e + offs, tl.math.exp(v), mask=m)
    tl.store(out_l + offs, tl.math.log(v), mask=m)
    tl.store(out_log2 + offs, tl.math.log(2.0), mask=m)


@triton.jit
def k_w(ls, le, ws, we, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    a = tl.load(ls + offs, mask=m, other=0.0).to(tl.float32)
    b = tl.load(le + offs, mask=m, other=0.0).to(tl.float32)
    mx = tl.maximum(a, b)
    z = tl.math.exp(a - mx) + tl.math.exp(b - mx)
    L = mx + tl.math.log(z)
    tl.store(ws + offs, tl.math.exp(a - L), mask=m)
    tl.store(we + offs, tl.math.exp(b - L), mask=m)


x = torch.tensor([0.0, 1.0, 2.5440971851348877, 0.3515823483467102, -1.0], device=dev, dtype=torch.float32)
n = x.numel()
oe = torch.empty_like(x); ol = torch.empty_like(x); ol2 = torch.empty_like(x)
k_exp[(1,)](x, oe, ol, ol2, n, BLOCK=16)
torch.npu.synchronize()
print("x", x.cpu().tolist())
print("exp", oe.cpu().tolist(), "ref", torch.exp(x).cpu().tolist())
print("log", ol.cpu().tolist(), "ref", torch.log(x).cpu().tolist())
print("log(2)", ol2[0].item())
ls = torch.tensor([2.5440971851348877, 1.0, -3.0], device=dev, dtype=torch.float32)
le = torch.tensor([0.3515823483467102, -1.0, 2.0], device=dev, dtype=torch.float32)
ws = torch.empty_like(ls); we = torch.empty_like(ls)
k_w[(1,)](ls, le, ws, we, 3, BLOCK=16)
torch.npu.synchronize()
L = torch.logaddexp(ls, le)
print("ws", ws.cpu().tolist(), "ref", torch.exp(ls - L).cpu().tolist())
print("we", we.cpu().tolist(), "ref", torch.exp(le - L).cpu().tolist())
