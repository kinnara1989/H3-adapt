import os, multiprocessing as mp
from statistics import median

def worker(rank, barrier):
    import torch, torch_npu
    import mindiesd.layers.flash_attn.sparse_flash_attn
    torch.set_num_threads(2)
    torch.npu.set_device(rank)
    dev = f"npu:{rank}"
    torch.manual_seed(48)
    tile = 128
    blocks = 674
    heads = 7
    def tensor(*shape):
        return torch.randn(*shape, dtype=torch.bfloat16, device=dev)
    q, k, v = [tensor(1, heads, blocks * tile, 128) for _ in range(3)]
    mask = torch.zeros(1, heads, blocks, blocks, dtype=torch.int8, device=dev)
    mask[:, :, :106, :] = 1
    mask[:, :, :, :106] = 1
    ids = torch.rand(1, heads, blocks - 106, blocks - 106, device=dev).topk(57, sorted=False).indices + 106
    mask[:, :, 106:].scatter_(-1, ids, 1)
    mask[:, :, -1, 0] = 1
    mask = mask.contiguous()
    def bsa():
        return torch.ops.mindiesd.block_sparse_attention(
            query=q, key=k, value=v, block_sparse_mask=mask,
            block_shape=[tile, tile], q_input_layout="BNSD", kv_input_layout="BNSD",
            num_key_value_heads=heads, scale_value=128**-0.5, inner_precise=4,
        )[0]
    bsa(); torch.npu.synchronize()
    barrier.wait()
    ts = []
    for _ in range(5):
        s = torch.npu.Event(enable_timing=True); e = torch.npu.Event(enable_timing=True)
        barrier.wait()
        s.record(); bsa(); e.record(); torch.npu.synchronize()
        ts.append(s.elapsed_time(e))
    print(f"rank={rank} device={rank+4} bsa_ms={median(ts):.3f} samples={[round(t,2) for t in ts]}", flush=True)

if __name__ == "__main__":
    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(4, timeout=60)
    ps = [ctx.Process(target=worker, args=(i, barrier)) for i in range(4)]
    for p in ps: p.start()
    for p in ps: p.join()
    print("exit", [p.exitcode for p in ps], flush=True)
