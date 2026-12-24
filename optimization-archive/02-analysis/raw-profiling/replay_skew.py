"""Four simultaneous local replays, no collectives. Run with visible devices 4–7."""
import os
import multiprocessing as mp
from pathlib import Path
from statistics import median


def worker(rank, barrier):
    import torch, torch_npu
    import mindiesd.layers.flash_attn.sparse_flash_attn
    torch.set_num_threads(2)
    torch.npu.set_device(rank)
    device = f'npu:{rank}'
    torch.manual_seed(48)

    def measure(fn):
        events = [torch.npu.Event(enable_timing=True) for _ in range(2)]
        barrier.wait()
        events[0].record()
        for _ in range(10):
            out = fn()
        events[1].record()
        torch.npu.synchronize()
        return events[0].elapsed_time(events[1])/10, out

    for tile, blocks, m in [(128,464,12576),(64,1810,27408)]:
        def tensor(*shape):
            return torch.randn(*shape,dtype=torch.bfloat16).to(device)
        q,k,v = [tensor(1,14,blocks*tile,128) for _ in range(3)]
        x,w = tensor(m,5376),tensor(21504,5376)
        masks = []
        for i in range(4):
            if tile == 64:
                path = Path(__file__).resolve().parents[2]/'bsa_op_dev/real_masks'/f'mask_dev{i}_0.pt'
                mask = torch.load(path, map_location='cpu', weights_only=True)
            else:
                mask = torch.zeros(1,14,464,464,dtype=torch.int8)
                mask[:,:,:103,:463] = 1
                mask[:,:,:463,:103] = 1
                mask[:,:,-1,0] = 1
                ids = torch.rand(1,14,360,360).topk(36,sorted=False).indices + 103
                mask[:,:,103:463].scatter_(-1,ids,1)
            masks.append(mask.to(device,dtype=torch.int8).contiguous())
        def bsa():
            return torch.ops.mindiesd.block_sparse_attention(query=q,key=k,value=v,block_sparse_mask=masks[idx],
                block_shape=[tile,tile],q_input_layout='BNSD',kv_input_layout='BNSD',num_key_value_heads=14,
                scale_value=128**-0.5,inner_precise=4)[0]
        def mm():
            return torch.nn.functional.linear(x,w)
        idx = 0
        for _ in range(3):
            bsa(); mm()
        torch.npu.synchronize()
        for phase in ('same','rotate'):
            times,projections,checks = [],[],{}
            for rep in range(8):
                idx = 0 if phase=='same' else (rank+rep)%4
                t,y = measure(bsa)
                times.append(t)
                checks[idx] = round(y[0,0,20000:20128].float().sum().item(),4)
                t,_ = measure(mm)
                projections.append(t)
            print(f'{tile=} {phase} device={rank+4} bsa_ms={median(times):.3f} qkv_ms={median(projections):.3f} sample={sorted(checks.items())}',flush=True)


if __name__ == '__main__':
    assert os.environ['ASCEND_RT_VISIBLE_DEVICES']=='4,5,6,7'
    ctx = mp.get_context('spawn')
    barrier = ctx.Barrier(4,timeout=180)
    processes = [ctx.Process(target=worker,args=(i,barrier)) for i in range(4)]
    for p in processes:
        p.start()
    for p in processes:
        p.join()
    assert all(p.exitcode==0 for p in processes)
