"""Inspect the 124-frame Omni pair, including worst-frame and audio diagnostics."""
import json
import re
import subprocess
import sys
from pathlib import Path

from compare_omni import metrics


def inspect(root):
    paths = [metrics(root / phase, 'omni_opt_va_f124', 124)[0].resolve()
             for phase in ('control', 'mxfp8')]
    dest = root / 'quality'
    dest.mkdir(exist_ok=True)

    def ff(*args):
        return subprocess.run(['ffmpeg', '-nostdin', '-hide_banner', '-nostats', '-xerror', '-y',
                               *args], cwd=dest, check=True, capture_output=True, text=True).stderr

    ff('-i', paths[0], '-i', paths[1], '-filter_complex',
       '[0:v][1:v]ssim=stats_file=ssim.log', '-an', '-f', 'null', '-')
    scores = [float(x) for x in re.findall(r'All:([-\d.]+)', (dest / 'ssim.log').read_text())]
    assert len(scores) == 124
    worst = min(range(len(scores)), key=scores.__getitem__)
    frames = sorted({0, 31, 62, 93, 123, worst})
    select = '+'.join(f'eq(n\\,{i})' for i in frames)
    ff('-i', paths[0], '-i', paths[1], '-filter_complex',
       f'[0:v][1:v]hstack,select={select},scale=1344:384,tile=1x{len(frames)}',
       '-frames:v', '1', '-q:v', '2', 'frames.jpg')
    report = dict(worst_frame=worst, seconds=worst/24, min_ssim=scores[worst],
                  median_ssim=(sorted(scores)[61]+sorted(scores)[62])/2, frames=frames)
    for path in paths:
        log = ff('-i', path, '-map', '0:a:0', '-af', 'volumedetect,silencedetect=n=-50dB:d=0.5',
                 '-f', 'null', '-')
        report[path.parents[1].name] = dict(peak_db=re.search(r'max_volume: (\S+) dB', log)[1],
                                           silence_starts=re.findall(r'silence_start: (\S+)', log))
    (dest / 'report.json').write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == '__main__':
    inspect(Path(sys.argv[1]))
