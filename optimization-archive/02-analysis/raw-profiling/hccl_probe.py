"""Run on four visible NPUs. ABBA paired compute/collective interference probe."""
import os, time, csv, re, subprocess, threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import multiprocessing as mp

ROOT = Path(__file__).resolve().parent


def sample(card):
    start = time.time_ns()
    text = subprocess.check_output(['npu-smi','info','-t','common','-i',str(card)],text=True)
    values = dict(re.findall(r'^\s*(.+?)\s*:\s*([0-9.]+)',text,re.M))
    return [card,start,time.time_ns(),*[values[k] for k in ('Aicore curFreq(MHZ)','NPU Real-time Power(W)','Temperature(C)','Aicore Usage Rate(%)')]]


def monitor(stop,folder):
    with ThreadPoolExecutor(4) as pool, (folder/'power.csv').open('w') as f:
        w = csv.writer(f)
        w.writerow(['device','start','end','mhz','watts','temp','util'])
        while not stop.is_set():
            w.writerows(pool.map(sample,range(4,8)))
            f.flush()
            stop.wait(.15)


def worker(rank,barrier,folder):
    import torch, torch_npu, torch.distributed as dist
    import mindiesd.layers.flash_attn.sparse_flash_attn
    torch.set_num_threads(2)
    torch.npu.set_device(rank)
    dist.init_process_group('hccl',rank=rank,world_size=4,init_method='tcp://127.0.0.1:29681')
    torch.manual_seed(48)
    stream = torch.npu.Stream()
    def rand(*shape):
        return torch.randn(*shape,dtype=torch.bfloat16).npu()
    with (folder/f'card{rank+4}.csv').open('w') as f:
        writer = csv.writer(f)
        writer.writerow(['device','tile','op','mode','round','start','end','ms','comm_ms','joint_ms','overlap_ms','exact'])
        for tile,nb,m in [(128,464,12576),(64,1810,27408)]:
            q,k,v = [rand(1,14,nb*tile,128) for _ in range(3)]
            x,w = rand(m,5376),rand(21504,5376)
            if tile==64:
                mask=torch.load(ROOT.parents[1]/'bsa_op_dev/real_masks/mask_dev0_0.pt',map_location='cpu',weights_only=True)
            else:
                mask=torch.zeros(1,14,464,464,dtype=torch.int8)
                mask[:,:,:103,:463]=1
                mask[:,:,:463,:103]=1
                mask[:,:,-1,0]=1
                mask[:,:,103:463].scatter_(-1,103+torch.rand(1,14,360,360).topk(36).indices,1)
            mask=mask.to(torch.int8).npu()
            def bsa():
                return torch.ops.mindiesd.block_sparse_attention(query=q,key=k,value=v,block_sparse_mask=mask,
                    block_shape=[tile,tile],q_input_layout='BNSD',kv_input_layout='BNSD',num_key_value_heads=14,
                    scale_value=128**-.5,inner_precise=4)[0]
            def qkv():
                return torch.nn.functional.linear(x,w)
            # One gate-sized AllToAll or the local shard of a QKV weight AllGather.
            send = torch.full((m*7168,),rank,dtype=torch.bfloat16,device='npu')
            recv = torch.empty_like(send)
            shard = w.flatten()[:w.numel()//4]
            gathered = torch.empty(w.numel(),device='npu',dtype=w.dtype)
            for op,fn,n,comm in [('bsa',bsa,24,lambda:dist.all_to_all_single(recv,send)),
                                  ('qkv',qkv,72,lambda:dist.all_gather_into_tensor(gathered,shard))]:
                ref=fn()
                torch.npu.synchronize()
                with torch.npu.stream(stream):
                    comm()
                torch.npu.synchronize()
                if os.getenv('H3_ALIGNED') == '1':
                    aligned(fn,comm,ref,stream,barrier,rank,tile,op,writer,torch)
                    f.flush()
                    continue
                for i,mode in enumerate(('solo','both','both','solo','solo','both','both','solo')):
                    a,b,c,d=[torch.npu.Event(enable_timing=True) for _ in range(4)]
                    barrier.wait()
                    start=time.time_ns()
                    a.record()
                    for j in range(n):
                        out=fn()
                        if mode=='both':
                            with torch.npu.stream(stream):
                                if j==0: c.record()
                                comm()
                                if j==n-1: d.record()
                    b.record()
                    torch.npu.synchronize()
                    end=time.time_ns()
                    elapsed=a.elapsed_time(b)/n
                    span=c.elapsed_time(d)/n if mode=='both' else 0
                    joint=max(elapsed,a.elapsed_time(d)/n) if mode=='both' else elapsed
                    exact=torch.equal(ref,out)
                    writer.writerow([rank+4,tile,op,mode,i,start,end,elapsed,span,joint,elapsed+span-joint,exact])
                    f.flush()
                    assert exact
                print(rank,tile,op,'exact',flush=True)
    dist.destroy_process_group()


def aligned(fn,comm,ref,stream,barrier,rank,tile,op,writer,torch):
    from itertools import permutations
    from statistics import median
    samples = {m:[] for m in ('solo','serial','both')}
    for i,order in enumerate(list(permutations(samples))*4):
        for mode in order:
            a,b,c,d = [torch.npu.Event(enable_timing=True) for _ in range(4)]
            barrier.wait()
            start=time.time_ns()
            a.record()
            out=fn()
            b.record()
            if mode!='solo':
                with torch.npu.stream(stream):
                    stream.wait_event(b if mode=='serial' else a)
                    c.record()
                    comm()
                    d.record()
            torch.npu.synchronize()
            end=time.time_ns()
            ms=a.elapsed_time(b)
            span=c.elapsed_time(d) if mode!='solo' else 0
            joint=max(ms,a.elapsed_time(d)) if mode!='solo' else ms
            overlap=max(0,min(ms,a.elapsed_time(d))-a.elapsed_time(c)) if mode=='both' else 0
            exact=torch.equal(ref,out)
            assert exact
            writer.writerow([rank+4,tile,op,mode,i,start,end,ms,span,joint,overlap,exact])
            samples[mode].append((ms,joint,overlap))
    print(rank+4,tile,op,{m:[round(median(col),3) for col in zip(*vals)] for m,vals in samples.items()},flush=True)


if __name__=='__main__':
    assert os.environ['ASCEND_RT_VISIBLE_DEVICES']=='4,5,6,7'
    folder=ROOT/time.strftime('hccl_%Y%m%d_%H%M%S')
    folder.mkdir()
    print(folder,flush=True)
    ctx=mp.get_context('spawn')
    barrier=ctx.Barrier(4,timeout=90)
    stop=threading.Event()
    monitor_thread=threading.Thread(target=monitor,args=(stop,folder))
    processes=[ctx.Process(target=worker,args=(i,barrier,folder)) for i in range(4)]
    for p in processes: p.start()
    monitor_thread.start()
    for p in processes: p.join()
    stop.set()
    monitor_thread.join()
    assert all(p.exitcode==0 for p in processes)
