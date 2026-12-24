import sys, torch, torch_npu
sys.path.insert(0, "/mnt/nvme3n1/w00889129/H3-case/profiling_20261216/optimizations")
import h3_head_chunk_overlap as hc

torch.npu.set_device(0)
dev = torch.device("npu:0")
S, H, NB, D = 21488, 56, 673, 128
O0 = torch.randn((1, S, H, D), device=dev, dtype=torch.bfloat16)
G = torch.randn((1, S, H, D), device=dev, dtype=torch.bfloat16)
C = torch.randn((1, H, NB, D), device=dev, dtype=torch.bfloat16)
blk = torch.randint(0, NB, (S,), device=dev, dtype=torch.int32)
Y = torch.empty_like(O0)
hc._deferred_gate_residual(O0, G, C, blk, 0, S, S, H, NB)
torch.npu.synchronize()
# reference in chunks to avoid huge memory
ref = torch.empty_like(O0)
C0 = C[0]
for i in range(0, S, 2048):
    j = min(S, i + 2048)
    b = blk[i:j].long()
    csel = C0[:, b, :].permute(1, 0, 2)  # [n,H,D]
    o = O0[0, i:j].float()
    g = G[0, i:j].float()
    prod = (g * csel.float()).to(torch.bfloat16).float()
    ref[0, i:j] = (o + prod).to(torch.bfloat16)
eq = torch.equal(Y, ref)
diff = (Y.float() - ref.float()).abs().max().item()
print("3d equal", eq, "maxdiff", diff, flush=True)

def bench(fn, iters=8):
    fn(); torch.npu.synchronize()
    ts = []
    for _ in range(iters):
        s = torch.npu.Event(enable_timing=True); e = torch.npu.Event(enable_timing=True)
        s.record(); fn(); e.record(); torch.npu.synchronize(); ts.append(s.elapsed_time(e))
    ts.sort(); return ts[len(ts) // 2]
print("ms", round(bench(lambda: hc._deferred_gate_residual(O0, G, C, blk, 0, S, S, H, NB)), 4), flush=True)
