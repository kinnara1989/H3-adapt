import os, sys
import torch
import torch.distributed as dist
if os.environ.get("TEST_BACKEND", "hccl") == "hccl":
    import torch_npu

def main():
    backend = os.environ.get("TEST_BACKEND", "hccl")
    dist.init_process_group(backend)
    rank = dist.get_rank(); world = dist.get_world_size()
    if backend == "hccl":
        torch.npu.set_device(rank)
        dev = torch.device(f"npu:{rank}")
    else:
        dev = torch.device("cpu")
    counts = [int(x) for x in os.environ.get("TEST_COUNTS", "14,15,13,14").split(",")]
    h_total = sum(counts)
    s_local, dim = 128, 64
    starts = []; cur = 0
    for c in counts:
        starts.append(cur); cur += c
    h_r = counts[rank]
    # forward source: [s_local, h_total, dim]
    tok = torch.arange(s_local, device=dev, dtype=torch.float32)
    heads = torch.arange(h_total, device=dev, dtype=torch.float32)
    src = (rank * 100000.0 + tok[:, None, None] * 1000.0 + heads[None, :, None]) + torch.zeros(dim, device=dev)
    send = torch.empty((s_local * h_total, dim), device=dev, dtype=torch.float32)
    off = 0
    for d, c in enumerate(counts):
        st = starts[d]
        n = s_local * c
        send[off:off+n].view(s_local, c, dim).copy_(src[:, st:st+c, :])
        off += n
    recv = torch.empty((world * s_local * h_r, dim), device=dev, dtype=torch.float32)
    dist.all_to_all_single(recv, send, output_split_sizes=[s_local * h_r] * world,
                           input_split_sizes=[s_local * c for c in counts])
    rq = recv.view(world * s_local, h_r, dim)
    st_r = starts[rank]
    # check token from sender s, local token t, head offset j -> expected
    exp_tok = (torch.arange(world * s_local, device=dev) // s_local) * 100000.0 + (torch.arange(world * s_local, device=dev) % s_local) * 1000.0
    exp = exp_tok[:, None, None] + (st_r + torch.arange(h_r, device=dev, dtype=torch.float32))[None, :, None] + torch.zeros(dim, device=dev)
    ok_fwd = torch.equal(rq, exp)
    # reverse: out [world*s_local, h_r, dim] encoded with head values
    out = torch.arange(world * s_local, device=dev, dtype=torch.float32)[:, None, None] * 10000.0 + \
          (st_r + torch.arange(h_r, device=dev, dtype=torch.float32))[None, :, None] + torch.zeros(dim, device=dev)
    rev_in = out.reshape(-1, dim).contiguous()
    rev_out = torch.empty((s_local * h_total, dim), device=dev, dtype=torch.float32)
    dist.all_to_all_single(rev_out, rev_in, output_split_sizes=[s_local * c for c in counts],
                           input_split_sizes=[s_local * h_r] * world)
    # assemble and verify each chunk from sender r has heads starts[r]:starts[r]+counts[r] and token range rank*s_local...
    ok_rev = True
    off = 0
    for r, c in enumerate(counts):
        n = s_local * c
        chunk = rev_out[off:off+n].view(s_local, c, dim)
        # token global indices for this rank: rank*s_local + t; out value row global token g, head start_r_of_sender_r + j
        g = torch.arange(rank * s_local, (rank + 1) * s_local, device=dev, dtype=torch.float32)
        exp_chunk = g[:, None, None] * 10000.0 + (starts[r] + torch.arange(c, device=dev, dtype=torch.float32))[None, :, None] + torch.zeros(dim, device=dev)
        if not torch.equal(chunk, exp_chunk):
            ok_rev = False
        off += n
    print(f"rank {rank} h_r {h_r} fwd_ok={ok_fwd} rev_ok={ok_rev}", flush=True)
    dist.destroy_process_group()

if __name__ == "__main__":
    main()
