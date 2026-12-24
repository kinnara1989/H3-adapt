import torch, torch_npu, time
print("device", torch.npu.get_device_name(0))
props = torch_npu._C._npu_getDeviceProperties(0) if hasattr(torch_npu._C,'_npu_getDeviceProperties') else None
try:
    from triton.runtime import driver
    print(driver.active.utils.get_device_properties(0))
except Exception as e:
    print('props err', e)
# torch ops available
names=[n for n in dir(torch.ops.cann_ops_transformer)] if hasattr(torch.ops,'cann_ops_transformer') else []
print('cann_ops_transformer ops:', names[:50])
try:
    import cann_ops_transformer
    print('cann_ops_transformer file', cann_ops_transformer.__file__)
    print([n for n in dir(cann_ops_transformer)])
except Exception as e:
    print('import err', e)
print('npu bsa', hasattr(torch.ops.npu, 'npu_block_sparse_attention'))
for ns in ['npu','mindiesd','vllm_omni']:
    try:
        o=getattr(torch.ops, ns)
        print(ns, [n for n in dir(o) if 'sparse' in n or 'block' in n or 'attention' in n][:40])
    except Exception as e:
        print(ns, 'err', e)
# HBM bandwidth: big copy
import torch
N = 512*1024*1024  # 512M bf16 = 1GB
x = torch.randn(N, device='npu', dtype=torch.bfloat16)
y = torch.empty_like(x)
for _ in range(3): y.copy_(x)
torch.npu.synchronize()
s=torch.npu.Event(enable_timing=True); e=torch.npu.Event(enable_timing=True)
s.record()
for _ in range(10): y.copy_(x)
e.record(); torch.npu.synchronize()
ms=s.elapsed_time(e)/10
print(f'copy 1GB read+write = {ms:.3f} ms -> {2*N*2/ms/1e6:.1f} GB/s')
# read-only-ish sum
for _ in range(3): z=x.view(-1,1024).sum(dim=1)
torch.npu.synchronize()
s.record()
for _ in range(10): z=x.view(-1,1024).sum(dim=1)
e.record(); torch.npu.synchronize()
ms=s.elapsed_time(e)/10
print(f'sum read 1GB = {ms:.3f} ms -> {N*2/ms/1e6:.1f} GB/s')
