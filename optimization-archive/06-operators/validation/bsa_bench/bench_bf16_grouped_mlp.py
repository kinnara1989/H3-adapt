"""BF16 grouped-matmul probe for the dominant Omni Ref2VA MLP shape."""
import os
import torch
import torch_npu

if os.environ.get("ASCEND_RT_VISIBLE_DEVICES") != "4":
    raise RuntimeError("run on physical device 4 only")
torch.npu.set_device(0)
dev = torch.device("npu:0")
M, K, N = 12576, 5376, 28672
torch.manual_seed(48)
x = torch.randn((M, K), device=dev, dtype=torch.bfloat16)
w = torch.randn((1, K, N), device=dev, dtype=torch.bfloat16)
groups = torch.tensor([M], device=dev, dtype=torch.int64)

def timed(fn, warm=2, rep=5):
    for _ in range(warm): fn()
    torch.npu.synchronize()
    s, e = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
    s.record()
    for _ in range(rep): out = fn()
    e.record(); torch.npu.synchronize()
    return s.elapsed_time(e) / rep, out

def dense():
    return torch.matmul(x, w[0])

def grouped():
    return torch_npu.npu_grouped_matmul(
        x=[x], weight=[w], split_item=2, group_type=0,
        group_list=groups, group_list_type=0,
    )[0]

for name, fn in (("dense", dense), ("grouped", grouped)):
    try:
        ms, out = timed(fn)
        print(name, "ms", round(ms, 4), "shape", tuple(out.shape), flush=True)
        if name == "grouped":
            ref = dense()
            d = (out.float() - ref.float()).abs()
            cos = torch.nn.functional.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0)
            print("grouped_error", "max", float(d.max()), "mean", float(d.mean()), "cos", float(cos), flush=True)
    except Exception as exc:
        print(name, "FAILED", type(exc).__name__, str(exc)[:1000], flush=True)
