#!/usr/bin/env python3
import json, re, hashlib
from pathlib import Path

ROOT = Path('/mnt/nvme3n1/w00889129/H3-case/bench_20261215/cleanup_8card_20261223')
OUT = ROOT / 'report'
OUT.mkdir(parents=True, exist_ok=True)

phases = [
    ('default_v1', 'default', 'V1', 4, {'t2va': 't2va', 'fl2va': 'fl2va'}),
    ('fastest_v1', 'fastest', 'V1', 4, {'t2va': 't2va', 'fl2va': 'fl2va'}),
    ('default_omni', 'default', 'Omni', 8, {'img_base': 'Omni（3图）', 'va_base': 'Omni（视频+音频）'}),
    ('fastest_omni', 'fastest', 'Omni', 8, {'img_base': 'Omni（3图）', 'va_base': 'Omni（视频+音频）'}),
]

def parse_hdr(path):
    txt = path.read_text(errors='ignore')
    def g(name):
        m = re.search(rf'^{name}:\s*(.+?)\s*$', txt, re.M)
        return m.group(1) if m else None
    e2e = g('x-inference-time-s')
    peak = g('x-peak-memory-mb')
    st = g('x-stage-durations')
    stages = {}
    if st:
        try:
            stages = json.loads(st)
        except Exception:
            pass
    return e2e, peak, stages

rows = []
details = []
for dirname, profile, model, steps, scen_map in phases:
    d = ROOT / dirname
    if not d.exists():
        continue
    for h in sorted((d / 'headers').glob('*.hdr')):
        if h.name.startswith('warmup_'):
            continue
        name = h.stem
        # name = <scenario>_<dur>s
        m = re.match(r'(.+)_(5|10|15)s$', name)
        if not m:
            continue
        scen, dur = m.group(1), int(m.group(2)) + 0
        task = scen_map.get(scen)
        if not task:
            continue
        e2e_s = float(re.search(r'x-inference-time-s:\s*([0-9.]+)', h.read_text(errors='ignore')).group(1))
        _, peak, stages = parse_hdr(h)
        diffuse = float(stages.get('MiniMaxH3Pipeline.diffuse', 0.0))
        encode_prompt = float(stages.get('MiniMaxH3Pipeline.encode_prompt', 0.0))
        visual_cond = float(stages.get('MiniMaxH3Pipeline._encode_local_media', 0.0))
        vd = stages.get('MiniMaxH3Pipeline.video_vae.decode_latent')
        if vd is None:
            video_decode_s = 'N/A'
            vd_val = 0.0
        else:
            vd_val = float(vd)
            video_decode_s = f'{vd_val:.3f}'
        audio_other = e2e_s - diffuse - encode_prompt - visual_cond - vd_val
        step_s = diffuse / steps
        weight = model
        rows.append({
            'profile': profile,
            'task': task,
            'steps': steps,
            'duration': f'{dur}s',
            '权重': weight,
            'resolution': '1344x768',
            'step_s': f'{step_s:.3f}',
            'diffuse_s': f'{diffuse:.3f}',
            'encode_prompt_s': f'{encode_prompt:.3f}',
            'visual_cond_s': f'{visual_cond:.3f}',
            'video_decode_s': video_decode_s,
            'audio_other_s': f'{audio_other:.3f}',
            'e2e_s': f'{e2e_s:.3f}',
        })
        out = d / 'outputs' / f'{name}.mp4'
        md5 = hashlib.md5(out.read_bytes()).hexdigest() if out.exists() else ''
        details.append({
            'profile': profile, 'task': task, 'scenario': scen, 'duration': f'{dur}s',
            'frames': {'5s':124,'10s':243,'15s':362}.get(f'{dur}s'),
            'e2e_s': f'{e2e_s:.3f}', 'peak_memory_mb': peak or '',
            'md5': md5, 'size_bytes': out.stat().st_size if out.exists() else 0,
            'stages': stages,
        })

cols = ['task','steps','duration','权重','resolution','step_s','diffuse_s','encode_prompt_s','visual_cond_s','video_decode_s','audio_other_s','e2e_s']
# write per profile TSV
for profile in ['default','fastest']:
    pr = [r for r in rows if r['profile'] == profile]
    with open(OUT / f'performance_{profile}.tsv', 'w') as f:
        f.write('\t'.join(cols) + '\n')
        for r in pr:
            f.write('\t'.join(str(r[c]) for c in cols) + '\n')
with open(OUT / 'performance_all.tsv', 'w') as f:
    f.write('profile\t' + '\t'.join(cols) + '\n')
    for r in rows:
        f.write(r['profile'] + '\t' + '\t'.join(str(r[c]) for c in cols) + '\n')
with open(OUT / 'details.json', 'w') as f:
    json.dump(details, f, ensure_ascii=False, indent=2)
print('wrote', OUT, 'rows', len(rows))
