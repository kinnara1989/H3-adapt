import os, sys, torch, torch_npu
sys.path.insert(0, "/mnt/nvme3n1/w00889129/H3-case/profiling_20261216/optimizations")
import h3_head_chunk_overlap as hc

torch.npu.set_device(0)
dev = torch.device("npu:0")
world = 4
S = 21488
D = 128

def bench(fn, iters=10):
    fn(); torch.npu.synchronize()
    ts = []
    for _ in range(iters):
        s = torch.npu.Event(enable_timing=True); e = torch.npu.Event(enable_timing=True)
        s.record(); fn(); e.record(); torch.npu.synchronize(); ts.append(s.elapsed_time(e))
    ts.sort(); return ts[len(ts) // 2]

qkv = torch.randn((S, 21504), device=dev, dtype=torch.bfloat16)
q4 = qkv[:, :7168].view(1, S, 56, D)
gate4 = torch.randn((1, S, 56, D), device=dev, dtype=torch.bfloat16)

ok_all = True
for counts_raw in ("14,14,14,14", "14,15,12,15"):
    os.environ["FASTH3_UNEVEN_HEADS"] = counts_raw
    counts, starts, chunk_sizes = hc._resolve_uneven_plan(world, 56)
    print(f"=== counts={counts} chunks={chunk_sizes}", flush=True)
    for name, src in (("qkv_view", q4), ("contig", gate4)):
        for ci in (0, 1):
            rows = S * sum(chunk_sizes[ci][d] for d in range(world))
            send = torch.empty((rows, D), device=dev, dtype=torch.bfloat16)
            # reference via fallback
            os.environ["FASTH3_UNEVEN_COPY"] = "0"
            hc._uneven_copy_to_send(src, send, starts, chunk_sizes, ci, world, S, D)
            torch.npu.synchronize()
            ref = send.clone()
            os.environ["FASTH3_UNEVEN_COPY"] = "1"
            send.zero_()
            hc._uneven_copy_to_send(src, send, starts, chunk_sizes, ci, world, S, D)
            torch.npu.synchronize()
            ok = torch.equal(send, ref)
            ok_all = ok_all and ok
            fn = lambda src=src, send=send, ci=ci: hc._uneven_copy_to_send(src, send, starts, chunk_sizes, ci, world, S, D)
            print(f"copy_to_send {name} chunk{ci} rows={rows} ms={bench(fn):.4f} equal={ok}", flush=True)
            # time fallback for comparison
            os.environ["FASTH3_UNEVEN_COPY"] = "0"
            print(f"  fallback ms={bench(fn):.4f}", flush=True)
            os.environ["FASTH3_UNEVEN_COPY"] = "1"

    for ci in (0, 1):
        rows = S * sum(chunk_sizes[ci][d] for d in range(world))
        recv = torch.randn((rows, D), device=dev, dtype=torch.bfloat16)
        out_view = torch.zeros((1, S, 56, D), device=dev, dtype=torch.bfloat16)
        os.environ["FASTH3_UNEVEN_COPY"] = "0"
        hc._uneven_materialize(recv, out_view, starts, chunk_sizes, ci, world, S, D)
        torch.npu.synchronize()
        ref = out_view.clone()
        os.environ["FASTH3_UNEVEN_COPY"] = "1"
        out_view.zero_()
        hc._uneven_materialize(recv, out_view, starts, chunk_sizes, ci, world, S, D)
        torch.npu.synchronize()
        ok = torch.equal(out_view, ref)
        ok_all = ok_all and ok
        fn = lambda recv=recv, out_view=out_view, ci=ci: hc._uneven_materialize(recv, out_view, starts, chunk_sizes, ci, world, S, D)
        print(f"materialize chunk{ci} ms={bench(fn):.4f} equal={ok}", flush=True)
        os.environ["FASTH3_UNEVEN_COPY"] = "0"
        print(f"  fallback ms={bench(fn):.4f}", flush=True)
        os.environ["FASTH3_UNEVEN_COPY"] = "1"

print("ALL_OK" if ok_all else "MISMATCH", flush=True)
