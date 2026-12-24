"""Standalone benchmark of H3 video VAE encoder precision on one NPU."""
import sys, time, subprocess, statistics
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
model = remote.model
model.eval()
model.to(dev)
print('loaded', time.time() - t0, 's', flush=True)

# Decode 145 frames like the reference path.
vf = 'fps=24,scale=1344:768:flags=lanczos,setsar=1'
cmd = ['ffmpeg','-loglevel','error','-threads','0','-i',
       '/mnt/nvme3n1/w00889129/H3-case/bench_20261215/inputs/reference_video.mp4',
       '-map','0:v:0','-an','-vf',vf,'-t','6.041667','-f','rawvideo','-pix_fmt','rgb24','pipe:1']
raw = subprocess.run(cmd, check=True, capture_output=True).stdout
frames = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 768, 1344, 3)
print('frames', frames.shape, flush=True)

# Reproduce _stream_prepare_video_tensor metadata.
clip_length = model.clip_length
transform = model.processor.transform
mean, std = transform.mean, transform.std
processor = model.processor
tail = int(getattr(processor, 'frame_overlap', 0) or 0)
if bool(getattr(processor, 'isolated_last_frame', False)):
    tail += 1
isolated_first = bool(getattr(model, 'isolated_first_frame', False))
frame_pre_padding = int(getattr(model, 'frame_pre_padding', 0) or 0)
offset = 1 if isolated_first and frame_pre_padding == 0 else 0
n = frames.shape[0]
pad = 0
if tail % clip_length == offset:
    align = getattr(processor, 'align_video_length', None)
    if callable(align):
        pad = max(0, int(align(n, mode='pad', granularity='chunk')))
    else:
        chunks = -(-(n - tail) // clip_length)
        pad = max(max(chunks, 1) * clip_length + tail - n, 0)
print('clip', clip_length, 'pad', pad, 'tail', tail, 'mean', mean, 'std', std, flush=True)
if pad:
    frames_pad = np.concatenate([frames, np.repeat(frames[-1:], pad, axis=0)])
else:
    frames_pad = frames
mean_t = torch.as_tensor(mean, dtype=torch.float32, device=dev).view(3,1,1,1)
std_t = torch.as_tensor(std, dtype=torch.float32, device=dev).view(3,1,1,1)

def prep(dtype):
    out = torch.empty((3, frames_pad.shape[0], 768, 1344), dtype=dtype, device=dev)
    for s in range(0, frames_pad.shape[0], clip_length):
        e = min(s + clip_length, frames_pad.shape[0])
        ch = torch.from_numpy(frames_pad[s:e]).to(device=dev)
        ch = ch.permute(3,0,1,2).to(torch.float32).div_(255.0)
        ch = ch.sub_(mean_t).div_(std_t)
        out[:, s:e].copy_(ch.to(dtype))
    return out

def run(dtype, cast_model):
    if cast_model:
        model.to(dtype=dtype)
    x = prep(dtype)
    torch.npu.synchronize()
    t = time.time()
    with torch.inference_mode():
        lat = model.encode_videos([x], use_fp16_latent=True)[0]
    torch.npu.synchronize()
    dt = time.time() - t
    print(dtype, 'cast_model', cast_model, 'time', round(dt,3), 'lat shape', tuple(lat.shape), flush=True)
    return lat.float().cpu(), dt

# warm up fp32 once? Do timing twice.
lat32, t32 = run(torch.float32, False)
lat32b, t32b = run(torch.float32, False)
print('fp32 second', round(t32b,3), flush=True)
lat16, t16 = run(torch.float16, True)
latbf, tbf = run(torch.bfloat16, True)
for name, lat in [('fp16', lat16), ('bf16', latbf)]:
    d = (lat - lat32).abs()
    cos = torch.nn.functional.cosine_similarity(lat.flatten(), lat32.flatten(), dim=0).item()
    print(name, 'max', d.max().item(), 'mean', d.mean().item(), 'cos', cos, 'nan', lat.isnan().any().item(), flush=True)
