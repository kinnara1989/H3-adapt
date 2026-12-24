import sys, torch, torch_npu, time
sys.path.insert(0, "/mnt/nvme3n1/w00889129/H3-case/profiling_20261216/optimizations")
torch.npu.set_device(0); dev=torch.device("npu:0")
import importlib.util
spec = importlib.util.spec_from_file_location("fastvideo_h3", "/mnt/nvme3n1/w00889129/H3-case/profiling_20261216/optimizations/fastvideo_h3.a10.py")
fv = importlib.util.module_from_spec(spec); spec.loader.exec_module(fv)
_get_h3_tile128_npu_indices = fv._get_h3_tile128_npu_indices
from h3_fused_layout import transpose_pad_pool3, gather_transpose_pad_pool3
prefix_segments=(6434,2040,2040,2040,810)
video_shape=(72,24,42)
regions=((sum(prefix_segments), video_shape),)
res=_get_h3_tile128_npu_indices(prefix_segments, regions, dev)
(partition, sizes, non_pad, untile, prefix_blocks, spans, full_index, pad_mask, has_pad,
 block_sizes, sizes_f, logical_blocks, pair_pad, kernel_blocks, total_tiled) = res
S = int(partition.numel())
H = 7
print("S",S,"logical",logical_blocks,"kernel",kernel_blocks,"total",total_tiled)
torch.manual_seed(0)
q=torch.randn(1,S,H,128,device=dev,dtype=torch.bfloat16)
k=torch.randn_like(q); v=torch.randn_like(q)
def old():
    return transpose_pad_pool3(q.index_select(1,full_index), k.index_select(1,full_index), v.index_select(1,full_index), block_sizes, logical_blocks, 128)
def new():
    return gather_transpose_pad_pool3(q,k,v,full_index,block_sizes,logical_blocks,128)
o=old(); n=new(); torch.npu.synchronize()
for i,(a,b) in enumerate(zip(o,n)):
    print(i, a.shape, torch.equal(a,b), (a.float()-b.float()).abs().max().item())
def bench(fn,iters=10):
    fn(); torch.npu.synchronize(); ts=[]
    for _ in range(iters):
        s=torch.npu.Event(enable_timing=True); e=torch.npu.Event(enable_timing=True)
        s.record(); fn(); e.record(); torch.npu.synchronize(); ts.append(s.elapsed_time(e))
    ts.sort(); return ts[len(ts)//2]
print("old", round(bench(old),4), "new", round(bench(new),4))
