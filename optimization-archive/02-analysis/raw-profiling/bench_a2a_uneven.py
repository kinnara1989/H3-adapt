import os, time
import torch
import torch_npu
import torch.distributed as dist

def bench(fn, iters=20):
    fn(); torch.npu.synchronize()
    ts=[]
    for _ in range(iters):
        s=torch.npu.Event(enable_timing=True); e=torch.npu.Event(enable_timing=True)
        s.record(); fn(); e.record(); torch.npu.synchronize(); ts.append(s.elapsed_time(e))
    ts.sort(); return ts[len(ts)//2]

def main():
    dist.init_process_group("hccl")
    rank=dist.get_rank(); world=dist.get_world_size()
    torch.npu.set_device(rank); dev=torch.device(f"npu:{rank}")
    s_local=int(os.environ.get("TEST_SLOCAL","12576"))
    h_total=56; dim=128
    counts=[14,15,13,14]
    h_r=counts[rank]
    # equal path: each rank local 14 heads
    eq_h=h_total//world
    x_eq=torch.empty((world*s_local, 1, eq_h, dim), device=dev, dtype=torch.bfloat16)
    out_eq=torch.empty_like(x_eq)
    def run_eq():
        dist.all_to_all_single(out_eq, x_eq, group=dist.group.WORLD)
    print(f"rank {rank} equal a2a ms {bench(run_eq):.4f}", flush=True)
    # split_sizes path: input [s_local*56, dim] -> output [world*s_local*h_r, dim]
    send=torch.empty((s_local*h_total, dim), device=dev, dtype=torch.bfloat16)
    recv=torch.empty((world*s_local*h_r, dim), device=dev, dtype=torch.bfloat16)
    in_splits=[s_local*c for c in counts]
    out_splits=[s_local*h_r]*world
    def run_split():
        dist.all_to_all_single(recv, send, output_split_sizes=out_splits, input_split_sizes=in_splits, group=dist.group.WORLD)
    print(f"rank {rank} split a2a ms {bench(run_split):.4f}", flush=True)
    # also test larger img10 shape
    s_local2=int(os.environ.get("TEST_SLOCAL2","21568"))
    if s_local2 != s_local:
        x2=torch.empty((world*s_local2,1,eq_h,dim),device=dev,dtype=torch.bfloat16)
        o2=torch.empty_like(x2)
        def run_eq2():
            dist.all_to_all_single(o2,x2,group=dist.group.WORLD)
        print(f"rank {rank} equal2 ms {bench(run_eq2,10):.4f}", flush=True)
        send2=torch.empty((s_local2*h_total,dim),device=dev,dtype=torch.bfloat16)
        recv2=torch.empty((world*s_local2*h_r,dim),device=dev,dtype=torch.bfloat16)
        ins=[s_local2*c for c in counts]; outs=[s_local2*h_r]*world
        def run_split2():
            dist.all_to_all_single(recv2,send2,output_split_sizes=outs,input_split_sizes=ins,group=dist.group.WORLD)
        print(f"rank {rank} split2 ms {bench(run_split2,10):.4f}", flush=True)
    dist.destroy_process_group()

if __name__ == "__main__":
    main()
