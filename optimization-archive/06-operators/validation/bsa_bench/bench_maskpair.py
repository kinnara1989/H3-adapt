import os, sys, time
import torch, torch_npu
torch.npu.set_device(0)
dev = torch.device("npu:0")
print("device", torch.npu.get_device_name(0), flush=True)
mask = torch.load("/mnt/nvme3n1/w00889129/H3-case/bsa_op_dev/real_masks/mask_dev0_0.pt").to(dev).contiguous()


def v1(mask):
    H = mask.shape[1]; qb = mask.shape[2]
    m0 = mask[:, :, 0::2, :]; m1 = mask[:, :, 1::2, :]
    shared = m0 & m1
    e0 = m0 & (1 - shared); e1 = m1 & (1 - shared)
    excl = torch.stack((e0, e1), dim=3).reshape(mask.shape).contiguous()
    empty = excl.sum(dim=-1) == 0
    if bool(empty.any()):
        excl[..., 0][empty] = 1
    return shared.contiguous(), excl, empty


def v2(mask, empty_mode="sum"):
    B, H, qb, kb = mask.shape
    m0 = mask[:, :, 0::2, :]; m1 = mask[:, :, 1::2, :]
    shared = (m0 & m1).contiguous()
    excl = torch.empty_like(mask)
    ev = excl.view(B, H, qb // 2, 2, kb)
    ev[:, :, :, 0, :] = m0 - shared
    ev[:, :, :, 1, :] = m1 - shared
    if empty_mode == "sum":
        empty = excl.sum(dim=-1) == 0
    elif empty_mode == "any":
        empty = ~torch.any(excl, dim=-1)
    else:
        empty = excl.amax(dim=-1) == 0
    excl[..., 0] = excl[..., 0] | empty.to(torch.int8)
    return shared, excl, empty


def timed(fn, warm=3, rep=10):
    for _ in range(warm):
        fn()
    torch.npu.synchronize()
    s = torch.npu.Event(enable_timing=True); e = torch.npu.Event(enable_timing=True)
    s.record()
    for _ in range(rep):
        fn()
    e.record(); torch.npu.synchronize()
    return s.elapsed_time(e) / rep


s1, e1, em1 = v1(mask)
for mode in ["sum", "any", "amax"]:
    s2, e2, em2 = v2(mask, mode)
    torch.npu.synchronize()
    print(mode, "eq shared", torch.equal(s1, s2), "excl", torch.equal(e1, e2), "empty", torch.equal(em1, em2))
for name, fn in [("v1", lambda: v1(mask)), ("v2_sum", lambda: v2(mask, "sum")),
                 ("v2_any", lambda: v2(mask, "any")), ("v2_amax", lambda: v2(mask, "amax"))]:
    try:
        print(name, f"{timed(fn):.3f} ms")
    except Exception as ex:
        print(name, "FAILED", repr(ex)[:150])
