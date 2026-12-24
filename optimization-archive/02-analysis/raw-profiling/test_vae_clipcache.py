"""Verify per-clip video VAE moment cache is bitwise equivalent on 124->145 frames."""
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
remote = _load_video_vae_encoder(comp, config)
model = remote.model.eval().to(dev)
print('loaded', flush=True)

vf = 'fps=24,scale=1344:768:flags=lanczos,setsar=1'
cmd = ['ffmpeg','-loglevel','error','-threads','0','-i',
       '/mnt/nvme3n1/w00889129/H3-case/bench_20261215/inputs/reference_video.mp4',
       '-map','0:v:0','-an','-vf',vf,'-t','6.041667','-f','rawvideo','-pix_fmt','rgb24','pipe:1']
raw = subprocess.run(cmd, check=True, capture_output=True).stdout
all_frames = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 768, 1344, 3)
print('all_frames', all_frames.shape, flush=True)
clip_length = model.clip_length
transform = model.processor.transform
mean, std = transform.mean, transform.std
mean_t = torch.as_tensor(mean, dtype=torch.float32, device=dev).view(3,1,1,1)
std_t = torch.as_tensor(std, dtype=torch.float32, device=dev).view(3,1,1,1)

def prep(frames):
    out = torch.empty((3, frames.shape[0], 768, 1344), dtype=torch.float32, device=dev)
    for s in range(0, frames.shape[0], clip_length):
        e = min(s + clip_length, frames.shape[0])
        ch = torch.from_numpy(frames[s:e]).to(device=dev).permute(3,0,1,2).to(torch.float32).div_(255.0)
        ch = ch.sub_(mean_t).div_(std_t)
        out[:, s:e].copy_(ch)
    return out

def num_chunks_for(n, offset=0):
    if n % clip_length != offset:
        pad_size = (offset - n) % clip_length
        total = n + pad_size
    else:
        total = n
    return (total - offset) // clip_length

cache = {}
def encode(frames, source_key, use_cache=True):
    n1 = frames.shape[0]
    num_chunks = num_chunks_for(n1)
    keys = []
    for i in range(num_chunks):
        start = i * clip_length
        real_count = max(0, min(clip_length, n1 - start))
        keys.append(("h3clip_v2", source_key, tuple(int(v) for v in frames.shape[1:]), i, clip_length, real_count, "torch.float32"))
    x = prep(frames)
    torch.default_generator.manual_seed(42)
    torch.npu.manual_seed(42)
    orig = model._adaptive_encode
    it = iter(keys)
    stats = [0,0]
    def wrapped(clip):
        try:
            key = next(it)
        except StopIteration:
            return orig(clip)
        if use_cache and key in cache:
            stats[0] += 1
            return cache[key].to(device=clip.device, dtype=clip.dtype)
        out = orig(clip)
        if use_cache:
            cache[key] = out.detach().to(device='cpu', copy=True)
        stats[1] += 1
        return out
    model._adaptive_encode = wrapped
    try:
        with torch.inference_mode():
            lat = model.encode_videos([x], use_fp16_latent=True)[0]
    finally:
        del model._adaptive_encode
    torch.npu.synchronize()
    print('encode', source_key, frames.shape[0], 'chunks', num_chunks, 'hits', stats[0], 'misses', stats[1], flush=True)
    return lat.float().cpu()

f124 = all_frames[:124]
f145 = all_frames[:145]
t=time.time(); lat124 = encode(f124, 'src145'); print('124 time', round(time.time()-t,2), flush=True)
t=time.time(); lat145c = encode(f145, 'src145'); print('145 cached time', round(time.time()-t,2), flush=True)
t=time.time(); lat145r = encode(f145, 'ref_nocache', use_cache=False); print('145 ref time', round(time.time()-t,2), flush=True)
d = (lat145c - lat145r).abs()
print('maxdiff', d.max().item(), 'mean', d.mean().item(), 'bitwise', torch.equal(lat145c, lat145r), flush=True)
print('lat shapes', tuple(lat145c.shape), tuple(lat145r.shape), flush=True)
