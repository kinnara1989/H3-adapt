import os, sys, math, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch, torch_npu
import mindiesd
import mindiesd.layers.flash_attn.sparse_flash_attn  # noqa
import pair_bsa

torch.npu.set_device(0)
dev = torch.device("npu:0")
print("device", torch.npu.get_device_name(0), flush=True)


def timed(fn, warm=2, rep=4):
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


def call_precise(precise):
    return pair_bsa._call_bsa(q, k, v, mask, 64, 64, scale, 0, precise)


def paired_parallel(q, k, v, mask, scale):
    """Launch the independent shared/exclusive BSA passes on two NPU streams."""
    shared, excl, empty = pair_bsa.build_pair_masks(mask)
    s_shared = torch.npu.Stream()
    s_excl = torch.npu.Stream()
    with torch.npu.stream(s_shared):
        o_s, lse_s = pair_bsa._call_bsa(q, k, v, shared, 128, 64, scale, 1)
        ev_s = torch.npu.Event()
        ev_s.record(s_shared)
    with torch.npu.stream(s_excl):
        o_e, lse_e = pair_bsa._call_bsa(q, k, v, excl, 64, 64, scale, 1)
        ev_e = torch.npu.Event()
        ev_e.record(s_excl)
    # The current stream waits only after both branches have been queued.
    ev_s.wait()
    ev_e.wait()
    return pair_bsa.pair_combine(o_s, o_e, lse_s, lse_e, empty)


if __name__ == "__main__":
    mask = torch.load(
        os.path.join(os.path.dirname(__file__), "..", "real_masks", "mask_dev0_0.pt")
    ).to(dev).contiguous()
    H = mask.shape[1]
    S = 115840
    q = torch.randn((1, H, S, 128), device=dev, dtype=torch.bfloat16) * 0.5
    k = torch.randn((1, H, S, 128), device=dev, dtype=torch.bfloat16) * 0.5
    v = torch.randn_like(k)
    scale = 128 ** -0.5

    ms_base, base_t = timed(lambda: pair_bsa._call_bsa(q, k, v, mask, 64, 64, scale, 0), warm=1, rep=4)
    base = base_t[0]
    print(f"baseline [64,64] ms={ms_base:.3f}", flush=True)
    for precise in [0, 1, 2, 3, 4]:
        try:
            ms_p, out_p = timed(lambda p=precise: call_precise(p), warm=1, rep=3)
            dp = (out_p[0].float() - base.float()).abs()
            print(f"inner_precise={precise} ms={ms_p:.3f} max_abs={dp.max().item():.6f} mean={dp.mean().item():.6f} nan={out_p[0].isnan().any().item()}", flush=True)
        except Exception as ex:
            print(f"inner_precise={precise} FAILED {repr(ex)[:200]}", flush=True)

    ms_build, (shared, excl, empty) = timed(lambda: pair_bsa.build_pair_masks(mask), warm=2, rep=4)
    print(f"build_pair_masks ms={ms_build:.3f}", flush=True)
    ms_s, (o_s, ls) = timed(lambda: pair_bsa._call_bsa(q, k, v, shared, 128, 64, scale, 1), warm=1, rep=4)
    ms_e, (o_e, le) = timed(lambda: pair_bsa._call_bsa(q, k, v, excl, 64, 64, scale, 1), warm=1, rep=4)
    print(f"shared={ms_s:.3f} excl={ms_e:.3f}", flush=True)
    for br in [32, 64, 128, 256]:
        try:
            ms_c, comb = timed(lambda: pair_bsa.pair_combine(o_s, o_e, ls, le, empty, block_r=br), warm=2, rep=4)
            d = (comb.float() - base.float()).abs()
            print(f"combine BR={br} ms={ms_c:.3f} max_abs={d.max().item():.6f} mean={d.mean().item():.6f} nan={comb.isnan().any().item()}", flush=True)
        except Exception as ex:
            print(f"combine BR={br} FAILED {repr(ex)[:200]}", flush=True)
    ms_full, out = timed(
        lambda: pair_bsa.paired_block_sparse_attention(q, k, v, mask, 64, scale), warm=1, rep=4)
    d = (out.float() - base.float()).abs()
    cos = torch.nn.functional.cosine_similarity(out.float().flatten(), base.float().flatten(), dim=0).item()
    print(f"full paired ms={ms_full:.3f} speedup={ms_base/ms_full:.3f} max_abs={d.max().item():.6f} "
          f"mean_abs={d.mean().item():.6f} cos={cos:.7f} nan={out.isnan().any().item()}", flush=True)
    ms_par, out_par = timed(
        lambda: paired_parallel(q, k, v, mask, scale), warm=1, rep=4)
    dp = (out_par.float() - base.float()).abs()
    print(f"parallel paired ms={ms_par:.3f} speedup={ms_base/ms_par:.3f} max_abs={dp.max().item():.6f} "
          f"mean_abs={dp.mean().item():.6f} cos={torch.nn.functional.cosine_similarity(out_par.float().flatten(), base.float().flatten(), dim=0).item():.7f} nan={out_par.isnan().any().item()}", flush=True)
