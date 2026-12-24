import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch, torch_npu
import h3_fused_layout as hfl

torch.npu.set_device(0)
dev = torch.device("npu:0")
print("device", torch.npu.get_device_name(0), flush=True)


def timed(fn, warm=3, rep=10):
    for _ in range(warm):
        fn()
    torch.npu.synchronize()
    s = torch.npu.Event(enable_timing=True)
    e = torch.npu.Event(enable_timing=True)
    s.record()
    for _ in range(rep):
        fn()
    e.record()
    torch.npu.synchronize()
    return s.elapsed_time(e) / rep


if __name__ == "__main__":
    B, H, D = 1, 14, 128
    nb = 1810
    kb = nb + (nb % 2)
    T = kb * 64
    # synthetic variable block sizes summing to 109599
    total_valid = 109599
    sizes = torch.full((nb,), 64, dtype=torch.int32)
    rem = total_valid - 64 * (nb - 40)
    sizes[-40:] = torch.linspace(1, 63, 40).to(torch.int32)
    diff = total_valid - int(sizes.sum())
    if diff > 0:
        sizes[:diff] += 1
    elif diff < 0:
        for i in range(nb):
            take = min(int(sizes[i]) - 1, -diff)
            sizes[i] -= take
            diff += take
            if diff == 0:
                break
    assert int(sizes.sum()) == total_valid, int(sizes.sum())
    block_sizes = torch.zeros(kb, dtype=torch.int32)
    block_sizes[:nb] = sizes
    block_sizes = block_sizes.to(dev)
    sizes_f = sizes.to(torch.float32).view(1, 1, nb, 1).clamp_min(1).to(dev)

    # emulate compact packed source and static gather into tiled order
    S = total_valid
    src = torch.randn((B, S, H, D), device=dev, dtype=torch.bfloat16)
    g = torch.Generator().manual_seed(0)
    perm = torch.randperm(S, generator=g)
    full_index = torch.zeros(T, dtype=torch.int64)
    non_pad = []
    for b in range(nb):
        non_pad.extend(range(b * 64, b * 64 + int(sizes[b])))
    non_pad = torch.tensor(non_pad, dtype=torch.long)
    full_index[non_pad] = perm
    full_index = full_index.to(dev)

    def new_pipeline():
        qt = src.index_select(1, full_index)
        out, psum = hfl.transpose_pad_pool(qt, block_sizes, nb, 64, True, out_blocks=kb)
        pool = psum / sizes_f
        return out, pool

    def old_pipeline():
        qt = src.index_select(1, full_index)
        pad_mask = torch.ones(T, dtype=torch.bool, device=dev)
        pad_mask[non_pad.to(dev)] = False
        qt[:, pad_mask] = 0
        out = qt.permute(0, 2, 1, 3).contiguous()
        pool = out[:, :, : nb * 64].view(B, H, nb, 64, D).to(torch.float32).sum(3) / sizes_f
        return out, pool

    out, pool = new_pipeline()
    ref, ref_pool = old_pipeline()
    torch.npu.synchronize()
    print("out maxdiff", (out.float() - ref.float()).abs().max().item(),
          "pool maxdiff", (pool - ref_pool).abs().max().item(),
          "pool mean_rel", ((pool - ref_pool).abs() / (ref_pool.abs() + 1e-6)).mean().item(),
          "nan", out.isnan().any().item(), flush=True)
    ms_new = timed(new_pipeline)
    ms_old = timed(old_pipeline)
    print(f"per tensor old={ms_old:.3f} ms new={ms_new:.3f} ms save={ms_old-ms_new:.3f} ms", flush=True)
    # gate no-pool variant
    def new_gate():
        gt = src.index_select(1, full_index)
        out, _ = hfl.transpose_pad_pool(gt, block_sizes, nb, 64, False, out_blocks=nb)
        return out
    ms_ng = timed(new_gate)
    print(f"gate new (gather+transpose+pad) per tensor {ms_ng:.3f} ms", flush=True)
