"""Opt-in Ascend950DT, single-batch Omni BNSD attention (valid Q rows only)."""
import ctypes
import functools
import os

import numpy as np
import torch


@functools.lru_cache(None)
def _queue():
    lib_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lib")
    enqueue = ctypes.CDLL(os.path.join(lib_dir, "queue.so")).enqueue
    enqueue.argtypes = [ctypes.c_void_p] * 11
    enqueue.restype = ctypes.c_int
    return enqueue


@functools.lru_cache(8)
def _schedule(sizes, prefix, keep, n, heads, stream):
    # The identity of each selected KV changes, the count does not.
    rows = (sizes.cpu().numpy().astype(np.int32) + 31) // 32 * 32
    counts = np.full(n, prefix + keep, dtype=np.int32)
    counts[:prefix] = len(rows)
    if len(rows) < n:
        rows = np.append(rows, np.int32(32))
        counts[-1] = 1
    assert len(rows) == n and 0 < rows.min() <= rows.max() <= 128
    total = n * heads
    order = np.argsort(-np.tile(rows * counts, heads), kind='stable').astype(np.int32)
    for i in range(28, total, 56):
        order[i:i+28] = order[i:i+28][::-1]
    words = (total*n + 127)//128*128
    avg = (total+55)//56
    cfg = np.array([1,heads,heads,128,total,total,128,128,0,n,n,avg,(total+avg-1)//avg,
                    128,256,1,1,words*4,n*128,n*128,128,256,128,128,128,128,256,256,1,2,2,3], np.int32)
    cfg.view(np.float32)[8] = 128**-0.5
    return (*(torch.from_numpy(x).to(sizes.device) for x in (order, rows, cfg)), words+total+128)


def qtrim(q, k, v, mask, sizes, prefix, keep):
    _, heads, seq, dim = q.shape
    n = seq // 128
    assert q.shape == k.shape == v.shape == (1, heads, n * 128, 128)
    assert mask.shape == (1, heads, n, n) and mask.dtype == torch.int8
    assert all(t.dtype == torch.bfloat16 and t.is_contiguous() for t in (q,k,v))
    stream = torch.npu.current_stream().npu_stream
    order, rows, cfg, words = _schedule(sizes, prefix, keep, n, heads, stream)
    out = torch.empty_like(q)
    ws = torch.empty(words, dtype=torch.int32, device=q.device)
    lse = torch.empty(heads*seq, dtype=torch.float32, device=q.device)
    args = (q,k,v,order,rows,out,ws,lse,cfg,mask.contiguous())
    if _queue()(stream, *(t.data_ptr() for t in args)):
        raise RuntimeError('H3QTrim enqueue failed')
    return out
