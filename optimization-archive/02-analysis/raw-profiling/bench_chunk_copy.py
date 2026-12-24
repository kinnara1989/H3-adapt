import torch, torch_npu, time

torch.npu.set_device(0)
dev = torch.device("npu:0")

def bench(fn, iters=8):
    fn(); torch.npu.synchronize()
    ts=[]
    for _ in range(iters):
        s=torch.npu.Event(enable_timing=True); e=torch.npu.Event(enable_timing=True)
        s.record(); fn(); e.record(); torch.npu.synchronize(); ts.append(s.elapsed_time(e))
    ts.sort(); return ts[len(ts)//2]

S = 21488
world = 4
h_local = 14
D = 128
q = torch.randn((1, S, world, h_local, D), device=dev, dtype=torch.bfloat16)

for c0 in (0, 7):
    chunk = q[:, :, :, c0:c0+7, :]
    def prep(chunk=chunk):
        return chunk.permute(2, 1, 0, 3, 4).contiguous()
    out = prep()
    print(f"chunk c0={c0} out ptr={out.data_ptr()} mod512={out.data_ptr()%512} mod256={out.data_ptr()%256} ms={bench(prep):.4f}", flush=True)

# test with explicitly aligned source storage offset
base = torch.empty((1, S, world, h_local+1, D), device=dev, dtype=torch.bfloat16)
for c0 in (0, 7):
    chunk = base[:, :, :, c0:c0+7, :]
    def prep(chunk=chunk):
        return chunk.permute(2, 1, 0, 3, 4).contiguous()
    print(f"padded-base chunk c0={c0} src_ptr={chunk.data_ptr()} mod512={chunk.data_ptr()%512} ms={bench(prep):.4f}", flush=True)

# simulate chunk1 starting at aligned storage offset by slicing from c0=8
for c0 in (0, 7, 8):
    chunk = base[:, :, :, c0:c0+7, :]
    def prep(chunk=chunk):
        return chunk.permute(2, 1, 0, 3, 4).contiguous()
    print(f"base offset c0={c0} src_ptr={chunk.data_ptr()} mod512={chunk.data_ptr()%512} ms={bench(prep):.4f}", flush=True)

# reverse materialize test
recv = torch.randn((world*S, 1, 7, D), device=dev, dtype=torch.bfloat16)
def rev():
    return recv.reshape(world, S, 1, 7, D).permute(2, 1, 0, 3, 4).contiguous()
print(f"rev materialize ms={bench(rev):.4f}", flush=True)

# out_view copy test
out_view = torch.empty((1, S, world, h_local, D), device=dev, dtype=torch.bfloat16)
raw = rev()
def outcopy():
    out_view[:, :, :, 0:7, :].copy_(raw)
print(f"out_view copy chunk0 ms={bench(outcopy):.4f}", flush=True)
def outcopy1():
    out_view[:, :, :, 7:14, :].copy_(raw)
print(f"out_view copy chunk1 ms={bench(outcopy1):.4f}", flush=True)

# alternative: write chunks into contiguous out [1,S,world,h_local,D] using view/copy
out2 = torch.empty((1, S, world, h_local, D), device=dev, dtype=torch.bfloat16)
# raw is [1,S,world,7,D] contiguous; place into out2 slice with a strided copy
def outcopy_alt():
    out2[:, :, :, 0:7, :].copy_(raw)
print(f"out2 chunk0 ms={bench(outcopy_alt):.4f}", flush=True)
