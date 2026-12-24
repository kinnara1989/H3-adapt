import os, sys, torch, torch_npu, triton
import triton.language as tl

sys.path.insert(0, "/mnt/nvme3n1/w00889129/H3-case/profiling_20261216/optimizations")
import h3_head_chunk_overlap as hc

torch.npu.set_device(0)
dev = torch.device("npu:0")
S, H, NB, D = 21488, 56, 673, 128

@triton.jit
def _res3d(O, G, C, BLK, Y, s_local, H, NB, g_base, valid_len,
           R: tl.constexpr, HC: tl.constexpr, D: tl.constexpr):
    pid_h = tl.program_id(0)
    pid_r = tl.program_id(1)
    h_base = pid_h * HC
    r = pid_r * R + tl.arange(0, R)
    rows_ok = (r < s_local) & ((g_base + r) < valid_len)
    h = h_base + tl.arange(0, HC)
    d = tl.arange(0, D)
    col_ok = h < H
    mask = rows_ok[:, None, None] & col_ok[None, :, None]
    op = r[:, None, None] * (H * D) + h[None, :, None] * D + d[None, None, :]
    o = tl.load(O + op, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(G + op, mask=mask, other=0.0).to(tl.float32)
    blk = tl.load(BLK + r, mask=r < s_local, other=0).to(tl.int32)
    cp = (h[None, :, None] * NB + blk[:, None, None]) * D + d[None, None, :]
    c = tl.load(C + cp, mask=mask, other=0.0).to(tl.bfloat16).to(tl.float32)
    prod = (g * c).to(tl.bfloat16).to(tl.float32)
    tl.store(Y + op, o + prod, mask=mask)

@triton.jit
def _reshead(O, G, C, BLK, Y, s_local, H, NB, g_base, valid_len,
             R: tl.constexpr, D: tl.constexpr):
    h = tl.program_id(0)
    r = tl.program_id(1) * R + tl.arange(0, R)
    rows_ok = (r < s_local) & ((g_base + r) < valid_len)
    d = tl.arange(0, D)
    mask = rows_ok[:, None]
    op = r[:, None] * (H * D) + h * D + d[None, :]
    o = tl.load(O + op, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(G + op, mask=mask, other=0.0).to(tl.float32)
    blk = tl.load(BLK + r, mask=r < s_local, other=0).to(tl.int32)
    cp = (h * NB + blk[:, None]) * D + d[None, :]
    c = tl.load(C + cp, mask=mask, other=0.0).to(tl.bfloat16).to(tl.float32)
    prod = (g * c).to(tl.bfloat16).to(tl.float32)
    tl.store(Y + op, o + prod, mask=mask)

def bench(fn, iters=8):
    fn(); torch.npu.synchronize()
    ts = []
    for _ in range(iters):
        s = torch.npu.Event(enable_timing=True); e = torch.npu.Event(enable_timing=True)
        s.record(); fn(); e.record(); torch.npu.synchronize(); ts.append(s.elapsed_time(e))
    ts.sort(); return ts[len(ts) // 2]

O = torch.randn((1, S, H, D), device=dev, dtype=torch.bfloat16)
G = torch.randn((1, S, H, D), device=dev, dtype=torch.bfloat16)
C = torch.randn((1, H, NB, D), device=dev, dtype=torch.bfloat16)
blk = torch.randint(0, NB, (S,), device=dev, dtype=torch.int32)
Y = torch.empty_like(O)
# reference via kernel current (defer) call once
hc._deferred_gate_residual(O, G, C, blk, 0, S, S, H, NB)
torch.npu.synchronize()
ref = O.clone()
print("current defer kernel ms", round(bench(lambda: hc._deferred_gate_residual(O, G, C, blk, 0, S, S, H, NB)), 4), flush=True)

for R in (2, 4, 8):
    def run3(R=R):
        _res3d[(triton.cdiv(H, 8), triton.cdiv(S, R))](O, G, C, blk, Y, S, H, NB, 0, S, R=R, HC=8, D=D)
    try:
        O.zero_(); run3(); torch.npu.synchronize()
        eq = torch.equal(Y, ref)
        print(f"res3d R={R} HC=8 ms={bench(run3):.4f} equal={eq}", flush=True)
    except Exception as exc:
        print(f"res3d R={R} FAILED {type(exc).__name__} {str(exc)[:200]}", flush=True)
for R in (8, 16, 32):
    def runh(R=R):
        _reshead[(H, triton.cdiv(S, R))](O, G, C, blk, Y, S, H, NB, 0, S, R=R, D=D)
    try:
        O.zero_(); runh(); torch.npu.synchronize()
        eq = torch.equal(Y, ref)
        print(f"reshead R={R} ms={bench(runh):.4f} equal={eq}", flush=True)
    except Exception as exc:
        print(f"reshead R={R} FAILED {type(exc).__name__} {str(exc)[:200]}", flush=True)

# copy variants uniform
qkv = torch.randn((S, 21504), device=dev, dtype=torch.bfloat16)
q4 = qkv[:, :7168].view(1, S, 56, D)
send = torch.empty((4 * S * 7, D), device=dev, dtype=torch.bfloat16)
starts = [0, 14, 28, 42]
counts = [14, 14, 14, 14]
chunk_sizes = ([7, 7, 7, 7], [7, 7, 7, 7])
def copy_old():
    hc._uneven_copy_to_send(q4, send, starts, chunk_sizes, 0, 4, S, D)
def copy_new():
    x4 = q4.view(1, S, 4, 14, D)
    send4 = send.view(4, S, 1, 7, D)
    send4.copy_(x4[:, :, :, 0:7, :].permute(2, 1, 0, 3, 4))
print("copy slices ms", round(bench(copy_old), 4), "permute-copy ms", round(bench(copy_new), 4), "equal", torch.equal(send, (lambda: (send.zero_(), copy_new(), send.clone())[2])()), flush=True)
