"""Test NPU autocast / selective precision for H3 video VAE encoder."""
import sys, time, subprocess
import numpy as np
import torch, torch_npu

sys.path.insert(0, '/workspace/h3_omni_opt.9H2nDc7e')
from vllm_omni.diffusion.models.minimax_h3.vae import (
    _load_video_vae_encoder,
    _load_component_config,
)

torch.npu.set_device(0)
dev = torch.device('npu:0')
comp = '/mnt/nvme3n1/models/FastH3-Omni-8-Step-Fused/Ref2VA/video_vae'
config = _load_component_config(comp)
t0 = time.time()
remote = _load_video_vae_encoder(comp, config)
model = remote.model.eval().to(dev)
print('loaded', round(time.time()-t0,2), flush=True)

vf = 'fps=24,scale=1344:768:flags=lanczos,setsar=1'
cmd = ['ffmpeg','-loglevel','error','-threads','0','-i',
       '/mnt/nvme3n1/w00889129/H3-case/bench_20261215/inputs/reference_video.mp4',
       '-map','0:v:0','-an','-vf',vf,'-t','6.041667','-f','rawvideo','-pix_fmt','rgb24','pipe:1']
raw = subprocess.run(cmd, check=True, capture_output=True).stdout
frames = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 768, 1344, 3)
clip_length = model.clip_length
transform = model.processor.transform
mean, std = transform.mean, transform.std
mean_t = torch.as_tensor(mean, dtype=torch.float32, device=dev).view(3,1,1,1)
std_t = torch.as_tensor(std, dtype=torch.float32, device=dev).view(3,1,1,1)

def prep(dtype=torch.float32):
    out = torch.empty((3, frames.shape[0], 768, 1344), dtype=dtype, device=dev)
    for s in range(0, frames.shape[0], clip_length):
        e = min(s + clip_length, frames.shape[0])
        ch = torch.from_numpy(frames[s:e]).to(device=dev).permute(3,0,1,2).to(torch.float32).div_(255.0)
        ch = ch.sub_(mean_t).div_(std_t)
        out[:, s:e].copy_(ch.to(dtype))
    return out

def run(name, x, autocast=None):
    torch.npu.synchronize()
    t = time.time()
    with torch.inference_mode():
        if autocast is None:
            lat = model.encode_videos([x], use_fp16_latent=True)[0]
        else:
            with torch.autocast(device_type='npu', dtype=autocast):
                lat = model.encode_videos([x], use_fp16_latent=True)[0]
    torch.npu.synchronize()
    dt = time.time() - t
    print(name, round(dt,3), tuple(lat.shape), flush=True)
    return lat.float().cpu()

x32 = prep(torch.float32)
lat32 = run('fp32', x32)
lat32b = run('fp32b', x32)
for name, dt in [('autocast_fp16', torch.float16), ('autocast_bf16', torch.bfloat16)]:
    try:
        lat = run(name, x32, dt)
        d = (lat - lat32).abs()
        cos = torch.nn.functional.cosine_similarity(lat.flatten(), lat32.flatten(), dim=0).item()
        print(name, 'max', d.max().item(), 'mean', d.mean().item(), 'cos', cos, 'nan', lat.isnan().any().item(), flush=True)
    except Exception as e:
        print(name, 'FAILED', type(e).__name__, str(e)[:300], flush=True)
