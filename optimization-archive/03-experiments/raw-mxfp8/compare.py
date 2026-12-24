"""Compare a completed experiment with A10, using decoded video frames."""
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

os.chdir(Path(__file__).resolve().parent)
number = f'{int(sys.argv[1]):02}'
prefix = 'MXFP8-20261217-' + number
reference = '../outputs/v1_t2va_f360_4card_a10_run1.body'
times = []
for run in ['warmup', 'run1', 'run2', 'run3']:
    name = f'{prefix}_{run}'
    header = Path(f'../headers/{name}.hdr').read_text().splitlines()
    fields = dict(line.split(': ', 1) for line in header if ': ' in line)
    stages = json.loads(fields['x-stage-durations'])
    values = [stages['MiniMaxH3Pipeline.' + s] for s in
              ['diffuse', 'video_vae.decode_latent', 'audio_vae.decode_latent']]
    print(run, *map(lambda x: round(x, 4), values), fields['x-inference-time-s'], fields['x-peak-memory-mb'])
    if run != 'warmup':
        times.append(values[0])
        streams = json.loads(Path(f'{number}_{run}.json').read_text())['streams']
        video = next(s for s in streams if s['codec_type'] == 'video')
        assert (video['width'], video['height'], video['nb_frames'], video['avg_frame_rate']) == (1344, 768, '362', '24/1')
print('median DiT', statistics.median(times))
candidate = f'../outputs/{prefix}_run1.body'
cmd = ['ffmpeg', '-hide_banner', '-y', '-i', reference, '-i', candidate]
for metric in ['ssim', 'psnr']:
    log = Path(f'{number}_{metric}.log')
    result = subprocess.run(cmd + ['-lavfi', f'[0:v][1:v]{metric}=stats_file={log}', '-an', '-f', 'null', '-'],
                            capture_output=True, text=True, check=True)
    print(result.stderr.splitlines()[-1])
    assert len(log.read_text().splitlines()) == 362
frames = '0 66 107 108 150 180 215 240 300 361'.split()
select = '+'.join(f'eq(n,{f})' for f in frames)
subprocess.run(cmd + ['-v', 'error', '-filter_complex',
               f"[0:v][1:v]hstack,select='{select}',scale=672:192,tile=1x10",
               '-frames:v', '1', f'{number}_compare.jpg'], check=True)
