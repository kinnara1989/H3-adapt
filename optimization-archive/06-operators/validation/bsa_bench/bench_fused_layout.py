import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch, torch_npu
import h3_fused_layout as hfl

torch.npu.set_device(0)
dev = torch.device("npu:0")
print("device", torch.npu.get_device_name(0), flush=True)


def timed(fn, warm=3, rep=10):
    for _ in range(warm):
        out = fn()
    torch.npu.synchronize()
    s = torch.npu.Event(enable_timing=True)
    e = torch.npu.Event(enable_timing=True)
    s.record()
    for _ in range(rep):
        out = fn()
    e.record()
    torch.npu.synchronize()
    return s.elapsed_time(e) / rep, out


def make_case(B=1, S=109599, H=14, D=128, T=115840, n_pad=6241):
    # emulate tiled layout: T rows, some source rows are pad (-1), others map into S
    g = torch.Generator(device="cpu").manual_seed(0)
    # partition indices: random permutation of the first S-n_pad tokens plus pad rows at end
    valid = T - n_pad
    perm = torch.randperm(S, generator=g)[:valid]
    idx = torch.full((T,), -1, dtype=torch.int64)
    idx[:valid] = perm.to(torch.int64)
    # zero out the last partial block for pool test? keep valid blocks full
    idx = idx.to(dev)
    x = torch.randn((B, S, H, D), device=dev, dtype=torch.bfloat16)
    return x, idx, T, valid


if __name__ == "__main__":
    B, S, H, D = 1, 109599, 14, 128
    T = 115840
    x, idx, T, valid = make_case(B, S, H, D, T, T - 109599 + 100)
    nb = T // 64
    # reference for q/k/v style (with pool)
    ms, (out, pool) = timed(lambda: hfl.gather_transpose_pool(x, idx, nb, 64, True))
    # torch reference
    valid_mask = idx >= 0
    safe_idx = idx.clamp_min(0)
    ref_tiled = torch.where(valid_mask[:, None, None], x[:, safe_idx], torch.zeros((), device=dev, dtype=x.dtype))
    ref = ref_tiled.permute(0, 2, 1, 3).contiguous()
    ref_pool = ref.view(B, H, nb, 64, D).to(torch.float32).sum(dim=3)
    d_out = (out.float() - ref.float()).abs().max().item()
    d_pool = (pool - ref_pool).abs().max().item()
    rel_pool = ((pool - ref_pool).abs() / (ref_pool.abs() + 1e-6)).mean().item()
    print(f"pooled kernel ms={ms:.3f} out maxdiff={d_out:.6f} pool maxdiff={d_pool:.6f} mean_rel={rel_pool:.6e} nan={out.isnan().any().item()}", flush=True)
    ms2, (out2, _) = timed(lambda: hfl.gather_transpose_pool(x, idx, nb, 64, False))
    print(f"gate/no-pool kernel ms={ms2:.3f} maxdiff={(out2.float()-ref.float()).abs().max().item():.6f}", flush=True)
    # torch baseline per tensor: index_select + permute contiguous + cast/sum
    def torch_baseline():
        t = x.index_select(1, idx)
        t[:, idx < 0] = 0
        y = t.permute(0, 2, 1, 3).contiguous()
        p = y.view(B, H, nb, 64, D).to(torch.float32).sum(dim=3)
        return y, p
    msb, _ = timed(torch_baseline, warm=2, rep=5)
    print(f"torch baseline (gather+transpose+pool) per tensor ms={msb:.3f}", flush=True)
