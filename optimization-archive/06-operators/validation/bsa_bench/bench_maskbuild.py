import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch, torch_npu
import pair_bsa as pb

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


mask = torch.load(
    os.path.join(os.path.dirname(__file__), "..", "real_masks", "mask_dev0_0.pt")
).to(dev).contiguous()
s_ref, e_ref, em_ref = pb.build_pair_masks(mask)
for bk in [256, 512, 1024, 2048]:
    try:
        s, e, em = pb.build_pair_masks_triton(mask, block_k=bk)
        torch.npu.synchronize()
        eq_s = torch.equal(s, s_ref)
        eq_e = torch.equal(e, e_ref)
        eq_em = torch.equal(em, em_ref)
        ms, _ = timed(lambda: pb.build_pair_masks_triton(mask, block_k=bk))
        print(f"triton BK={bk} ms={ms:.3f} equal shared={eq_s} excl={eq_e} empty={eq_em}", flush=True)
    except Exception as ex:
        print(f"triton BK={bk} FAILED {repr(ex)[:300]}", flush=True)
ms_t, _ = timed(lambda: pb.build_pair_masks(mask))
print(f"torch build_pair_masks ms={ms_t:.3f}", flush=True)
