"""Microbenchmark gate_untile v2, gather layout and qk norm rope tunings on NPU."""
import sys, time
sys.path.insert(0, "/mnt/nvme3n1/w00889129/H3-case/profiling_20261216/optimizations")
import torch
import torch_npu
import triton
from h3_fused_layout import (
    _gate_untile_kernel, _gate_untile_kernel2,
    transpose_pad_pool, gather_transpose_pad_pool, transpose_pad_pool3,
)
from h3_fused_qk_norm_rope import _norm_rope_one

torch.npu.set_device(0)
dev = torch.device("npu:0")


def bench(fn, iters=10):
    fn()
    torch.npu.synchronize()
    times = []
    for _ in range(iters):
        s = torch.npu.Event(enable_timing=True)
        e = torch.npu.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.npu.synchronize()
        times.append(s.elapsed_time(e))
    times.sort()
    return times[len(times)//2]


# gate_untile shapes (img243-like, chunked H=7)
S, H, D, BT, NB = 85940, 7, 128, 128, 673
T = 86272
out = torch.randn(1, H, T, D, device=dev, dtype=torch.bfloat16)
gate = torch.randn(1, S, H, D, device=dev, dtype=torch.bfloat16)
comp = torch.randn(1, H, NB, D, device=dev, dtype=torch.float32)
untile = torch.randperm(S, device=dev, dtype=torch.long)

def run_v1():
    y = torch.empty_like(gate)
    _gate_untile_kernel[(1 * H, triton.cdiv(S, 32))](
        out, gate, comp, untile, y, S, T, H, NB, BT=BT, R=32)
    return y

def run_v2():
    y = torch.empty_like(gate)
    block_w = triton.next_power_of_2(H * D)
    r = max(1, 4096 // block_w)
    _gate_untile_kernel2[(triton.cdiv(S, r), 1)](
        out, gate, comp, untile, y, S, T, H, NB, BT=BT, R=r, BLOCK_W=block_w, D=D)
    return y

y1 = run_v1(); y2 = run_v2()
torch.npu.synchronize()
print("gate_untile maxdiff", (y1.float() - y2.float()).abs().max().item())
print("gate_untile v1 ms", bench(run_v1))
print("gate_untile v2 ms", bench(run_v2))

# H=14 variant (no head chunk)
H14 = 14
out14 = torch.randn(1, H14, T, D, device=dev, dtype=torch.bfloat16)
gate14 = torch.randn(1, S, H14, D, device=dev, dtype=torch.bfloat16)
comp14 = torch.randn(1, H14, NB, D, device=dev, dtype=torch.float32)

def run_v1_14():
    y = torch.empty_like(gate14)
    _gate_untile_kernel[(1 * H14, triton.cdiv(S, 32))](
        out14, gate14, comp14, untile, y, S, T, H14, NB, BT=BT, R=32)
    return y

def run_v2_14():
    y = torch.empty_like(gate14)
    block_w = triton.next_power_of_2(H14 * D)
    r = max(1, 4096 // block_w)
    _gate_untile_kernel2[(triton.cdiv(S, r), 1)](
        out14, gate14, comp14, untile, y, S, T, H14, NB, BT=BT, R=r, BLOCK_W=block_w, D=D)
    return y

y1 = run_v1_14(); y2 = run_v2_14()
torch.npu.synchronize()
print("gate_untile14 maxdiff", (y1.float() - y2.float()).abs().max().item())
print("gate_untile14 v1 ms", bench(run_v1_14))
print("gate_untile14 v2 ms", bench(run_v2_14))

# layout transform (S rows logical, T slots padded)
KB = T // 128
full_index = torch.zeros(T, device=dev, dtype=torch.int64)
perm = torch.randperm(S, device=dev, dtype=torch.long)
nonpad = torch.arange(S, device=dev)
full_index[nonpad] = perm
block_sizes = torch.full((KB,), 128, device=dev, dtype=torch.int32)
block_sizes[-3] = 52
block_sizes[-2] = 0
block_sizes[-1] = 0
q = torch.randn(1, T, 7, D, device=dev, dtype=torch.bfloat16)

def run_old():
    qt = q.index_select(1, full_index)
    return transpose_pad_pool(qt, block_sizes, NB, 128, True)

def run_gather():
    return gather_transpose_pad_pool(q, full_index, block_sizes, NB, 128, True)

o1 = run_old(); o2 = run_gather()
torch.npu.synchronize()
print("layout maxdiff", (o1[0].float() - o2[0].float()).abs().max().item(),
      (o1[1] - o2[1]).abs().max().item())
print("layout old ms", bench(run_old))
print("layout gather ms", bench(run_gather))

# pool3 after 3 index_selects
q3 = torch.randn(3, 1, T, 7, D, device=dev, dtype=torch.bfloat16)

def run_old3():
    outs = []
    for i in range(3):
        outs.append(transpose_pad_pool(q3[i].index_select(1, full_index), block_sizes, NB, 128, True))
    return outs

def run_pool3():
    a = q3[0].index_select(1, full_index)
    b = q3[1].index_select(1, full_index)
    c = q3[2].index_select(1, full_index)
    return transpose_pad_pool3(a, b, c, block_sizes, NB, 128)

print("layout3 old ms", bench(run_old3))
print("layout3 pool3 ms", bench(run_pool3))

# qk norm rope tuning
qk = torch.randn(S, 56, D, device=dev, dtype=torch.bfloat16)
w = torch.randn(D, device=dev, dtype=torch.bfloat16)
rt = torch.randn(S, 96, device=dev, dtype=torch.bfloat16)
ref = _norm_rope_one(qk, w, rt, 1e-5, 64, 2)
for bt, hd in [(32, 1), (32, 2), (32, 4), (64, 1), (64, 2), (64, 4), (128, 1), (128, 2), (128, 4), (64, 7), (32, 7)]:
    def run(bt=bt, hd=hd):
        return _norm_rope_one(qk, w, rt, 1e-5, bt, hd)
    try:
        y = run()
        torch.npu.synchronize()
        md = (y.float() - ref.float()).abs().max().item()
        print(f"qk bt={bt} heads={hd} ms={bench(run, 20):.4f} maxdiff={md}", flush=True)
    except Exception as exc:
        print(f"qk bt={bt} heads={hd} FAILED {type(exc).__name__}", flush=True)
