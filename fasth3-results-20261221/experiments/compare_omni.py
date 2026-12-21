"""Compare two saved Ref2VA runs; derive quality only from the paired files."""
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys


def metrics(folder, name, frames):
    video = folder / 'outputs' / f'{name}.mp4'
    headers = (folder / 'headers' / f'{name}.hdr').read_text()
    h = {k.lower(): v for k, v in re.findall(r'^([\w-]+): (.+)$', headers, re.M)}
    if '200 OK' not in headers or int(h['content-length']) != video.stat().st_size:
        raise ValueError(f'incomplete response: {name}')
    probe = subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
        '-show_entries', 'stream=width,height,nb_frames,r_frame_rate', '-of', 'json', video])
    stream = json.loads(probe)['streams'][0]
    if stream != dict(width=1344, height=768, nb_frames=str(frames), r_frame_rate='24/1'):
        raise ValueError(f'{video}: {stream}')
    dit = json.loads(h['x-stage-durations'])['MiniMaxH3Pipeline.diffuse']
    return video, (dit, float(h['x-inference-time-s']), float(h['x-peak-memory-mb']),
                   hashlib.md5(video.read_bytes()).hexdigest())


def score(a, b):
    proc = subprocess.run(['ffmpeg', '-nostdin', '-hide_banner', '-nostats', '-xerror',
        '-i', a, '-i', b, '-filter_complex',
        '[0:v]split[a][b];[1:v]split[c][d];[a][c]ssim;[b][d]psnr', '-an', '-f', 'null', '-'],
        capture_output=True, text=True, check=True)
    return [re.search(key + r':([\d.]+|inf)', proc.stderr).group(1) for key in ('All', 'average')]


def report(root, variant='pool3', scope='full'):
    if scope not in ('quick', 'full'):
        raise ValueError(scope)
    t2va = variant in ('v1', 'v2')
    a, b = root / 'control', root / ('optimized' if t2va else variant)
    if (a/'inputs.sha256').read_bytes() != (b/'inputs.sha256').read_bytes():
        raise ValueError('inputs differ')
    writer = csv.writer(sys.stdout)
    fields = ['dit_s', 'total_s', 'peak_mb', 'md5']
    writer.writerow(['case', *['base_'+k for k in fields], *fields, 'dit_reduction_pct', 'ssim', 'psnr_db'])
    kinds = ('t2va',) if t2va else ('omni_opt_va', 'omni_opt_img')
    for frames in ((124,) if scope == 'quick' else (124, 243, 362)):
        for kind in (kinds[:1] if scope == 'quick' else kinds):
            name = f'{kind}_f{frames}'
            src, base = metrics(a, name, frames)
            dst, new = metrics(b, name, frames)
            writer.writerow([name, *base, *new, round(100*(1-new[0]/base[0]), 3), *score(src, dst)])
            sys.stdout.flush()


if __name__ == '__main__':
    report(Path(sys.argv[1]), *sys.argv[2:])
