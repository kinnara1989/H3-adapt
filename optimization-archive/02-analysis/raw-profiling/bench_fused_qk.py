import os, sys, torch, torch_npu
sys.path.insert(0, "/mnt/nvme3n1/w00889129/H3-case/profiling_20261216/optimizations")
import triton
import h3_head_chunk_overlap as hc
from h3_fused_qk_norm_rope import _norm_rope_one

torch.npu.set_device(0)
dev = torch.device("npu:0")
world = 4
S = 21488
D = 128
eps = 1e-5

def bench(fn, iters=10):
    fn(); torch.npu.synchronize()
    ts = []
    for _ in range(iters):
        s = torch.npu.Event(enable_timing=True); e = torch.npu.Event(enable_timing=True)
        s.record(); fn(); e.record(); torch.npu.synchronize(); ts.append(s.elapsed_time(e))
    ts.sort(); return ts[len(ts) // 2]

qkv = torch.randn((S, 21504), device=dev, dtype=torch.bfloat16)
q = qkv[:, :7168].view(S, 56, D)
k = qkv[:, 7168:14336].view(S, 56, D)
qw = torch.randn((128,), device=dev, dtype=torch.bfloat16)
kw = torch.randn((128,), device=dev, dtype=torch.bfloat16)
rope = torch.randn((S, 96), device=dev, dtype=torch.bfloat16)

ok_all = True
for counts_raw in ("14,14,14,14", "14,15,12,15"):
    os.environ["FASTH3_UNEVEN_HEADS"] = counts_raw
    counts, starts, chunk_sizes = hc._resolve_uneven_plan(world, 56)
    # reference normed q/k
    qref = _norm_rope_one(q, qw, rope, eps, 64, 2)
    kref = _norm_rope_one(k, kw, rope, eps, 64, 2)
    ref_sends = {}
    for ci in (0, 1):
        rows = S * sum(chunk_sizes[ci][d] for d in range(world))
        for kind, tref in (("q", qref), ("k", kref)):
            send = torch.empty((rows, D), device=dev, dtype=torch.bfloat16)
            os.environ["FASTH3_UNEVEN_COPY"] = "0"
            hc._uneven_copy_to_send(tref.unsqueeze(0), send, starts, chunk_sizes, ci, world, S, D)
            ref_sends[(kind, ci)] = send
    torch.npu.synchronize()

    # fused kernels
    fused_sends = {}
    for ci in (0, 1):
        rows = S * sum(chunk_sizes[ci][d] for d in range(world))
        meta = hc._uneven_meta(dev, S, starts, chunk_sizes, ci, world)
        max_cp = triton.next_power_of_2(max(int(v) for v in chunk_sizes[ci]))
        grid = (world, triton.cdiv(S, 4))
        for kind, tensor, weight in (("q", q, qw), ("k", k, kw)):
            send = torch.empty((rows, D), device=dev, dtype=torch.bfloat16)
            hc._ragged_norm_rope_kernel[grid](
                tensor, weight, rope, send, meta, S,
                int(tensor.stride(0)), int(tensor.stride(1)), int(rope.stride(0)),
                EPS=eps, D=128, ROT_HALF=48, BT=4, MAX_CP=max_cp,
            )
            fused_sends[(kind, ci)] = send
    torch.npu.synchronize()
    for key in ref_sends:
        eq = torch.equal(fused_sends[key], ref_sends[key])
        diff = (fused_sends[key].float() - ref_sends[key].float()).abs().max().item()
        print(f"counts={counts_raw} fused {key} equal={eq} maxdiff={diff:.6g}", flush=True)
        ok_all = ok_all and eq

    def run_fused():
        for ci in (0, 1):
            rows = S * sum(chunk_sizes[ci][d] for d in range(world))
            meta = hc._uneven_meta(dev, S, starts, chunk_sizes, ci, world)
            max_cp = triton.next_power_of_2(max(int(v) for v in chunk_sizes[ci]))
            grid = (world, triton.cdiv(S, 4))
            for kind, tensor, weight in (("q", q, qw), ("k", k, kw)):
                send = fused_sends[(kind, ci)]
                hc._ragged_norm_rope_kernel[grid](
                    tensor, weight, rope, send, meta, S,
                    int(tensor.stride(0)), int(tensor.stride(1)), int(rope.stride(0)),
                    EPS=eps, D=128, ROT_HALF=48, BT=4, MAX_CP=max_cp,
                )
    def run_ref():
        qn = _norm_rope_one(q, qw, rope, eps, 64, 2)
        kn = _norm_rope_one(k, kw, rope, eps, 64, 2)
        os.environ["FASTH3_UNEVEN_COPY"] = "1"
        for ci in (0, 1):
            rows = S * sum(chunk_sizes[ci][d] for d in range(world))
            sendq = ref_sends[("q", ci)]
            sendk = ref_sends[("k", ci)]
            hc._uneven_copy_to_send(qn.unsqueeze(0), sendq, starts, chunk_sizes, ci, world, S, D)
            hc._uneven_copy_to_send(kn.unsqueeze(0), sendk, starts, chunk_sizes, ci, world, S, D)
    print(f"counts={counts_raw} fused_qk_ms={bench(run_fused):.4f} ref_norm+copy_ms={bench(run_ref):.4f}", flush=True)

print("ALL_OK" if ok_all else "MISMATCH", flush=True)
