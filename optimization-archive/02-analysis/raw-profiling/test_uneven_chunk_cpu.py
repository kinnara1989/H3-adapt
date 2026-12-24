import os, torch, torch.distributed as dist
import torch.multiprocessing as mp

counts = [14, 15, 12, 15]
world = 4
s_local = 5
dim = 3
h_total = 56
starts = []
cur = 0
for c in counts:
    starts.append(cur); cur += c
c0 = [c // 2 for c in counts]
c1 = [counts[i] - c0[i] for i in range(world)]
chunk_sizes = (c0, c1)

def worker(rank, init_file):
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world)
    # unique values per (rank, token, head, dim)
    x = torch.zeros(1, s_local, h_total, dim, dtype=torch.float32)
    for t in range(s_local):
        for h in range(h_total):
            for d in range(dim):
                x[0, t, h, d] = rank * 100000 + t * 1000 + h * 10 + d
    outs = []
    for ci in range(2):
        own_c = chunk_sizes[ci][rank]
        rows = s_local * sum(chunk_sizes[ci][d] for d in range(world))
        send = torch.zeros(rows, dim, dtype=torch.float32)
        off = 0
        for d in range(world):
            cd = chunk_sizes[ci][d]
            if cd <= 0: continue
            h0 = starts[d] + (0 if ci == 0 else chunk_sizes[0][d])
            dst = send[off:off + s_local * cd].view(s_local, cd, dim)
            dst.copy_(x[0, :, h0:h0+cd, :])
            off += s_local * cd
        in_splits = [s_local * chunk_sizes[ci][d] for d in range(world)]
        out_splits = [s_local * own_c] * world
        recv = torch.zeros(world * s_local * own_c, dim, dtype=torch.float32)
        dist.all_to_all_single(recv, send, output_split_sizes=out_splits, input_split_sizes=in_splits)
        rq = recv.view(1, world * s_local, own_c, dim)
        # verify rq: row global token g = s*s_local+t, head = starts[rank]+off+h
        hbase = starts[rank] + (0 if ci == 0 else chunk_sizes[0][rank])
        for g in range(world * s_local):
            s, t = divmod(g, s_local)
            for h in range(own_c):
                for d in range(dim):
                    exp = s * 100000 + t * 1000 + (hbase + h) * 10 + d
                    assert rq[0, g, h, d].item() == exp, (rank, ci, g, h, d, rq[0,g,h,d].item(), exp)
        out_c = rq * 2.0
        # reverse
        in_flat = out_c.reshape(-1, dim)
        r_in_splits = [s_local * own_c] * world
        r_out_splits = [s_local * chunk_sizes[ci][s] for s in range(world)]
        rrecv = torch.zeros(sum(r_out_splits), dim, dtype=torch.float32)
        dist.all_to_all_single(rrecv, in_flat, output_split_sizes=r_out_splits, input_split_sizes=r_in_splits)
        out_view = torch.zeros(1, s_local, h_total, dim, dtype=torch.float32)
        off = 0
        for s in range(world):
            cs = chunk_sizes[ci][s]
            if cs <= 0: continue
            h0 = starts[s] + (0 if ci == 0 else chunk_sizes[0][s])
            block = rrecv[off:off + s_local * cs].view(s_local, cs, dim)
            out_view[0, :, h0:h0+cs, :].copy_(block)
            off += s_local * cs
        outs.append(out_view)
    full = outs[0] + outs[1]
    expected = x * 2.0
    assert torch.equal(full, expected), (rank, (full - expected).abs().max().item())
    print(f"rank {rank} OK", flush=True)
    dist.destroy_process_group()

if __name__ == "__main__":
    init_file = "/tmp/uneven_chunk_cpu_init"
    try: os.unlink(init_file)
    except FileNotFoundError: pass
    mp.spawn(worker, args=(init_file,), nprocs=world, join=True)
