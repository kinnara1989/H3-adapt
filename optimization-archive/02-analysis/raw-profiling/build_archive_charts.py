#!/usr/bin/env python3
from pathlib import Path
import csv, html

OUT = Path('H3-adapt/optimization-archive/02-analysis/figures')
OUT.mkdir(parents=True, exist_ok=True)

def svg_start(w=900, h=420, title=''):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
            '<style>text{font-family:Arial,sans-serif;font-size:12px;fill:#222}.title{font-size:16px;font-weight:bold}.axis{stroke:#333;stroke-width:1}.grid{stroke:#ddd;stroke-width:1}.bar{stroke:#333;stroke-width:0.5}</style>',
            f'<rect width="{w}" height="{h}" fill="white"/>',
            f'<text x="20" y="25" class="title">{html.escape(title)}</text>']

def save(name, parts):
    parts.append('</svg>')
    (OUT/name).write_text('\n'.join(parts))

def bar_chart(name, title, labels, values, y_label='', fmt='{:.2f}', unit='', color='#4e79a7', w=900, h=420, ymax=None):
    parts=svg_start(w,h,title)
    left,top,bottom,right=70,50,60,25
    pw,ph=w-left-right,h-top-bottom
    vmax=ymax or max(values)*1.15
    # y grid
    for i in range(6):
        y=top+ph - ph*i/5
        val=vmax*i/5
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{w-right}" y2="{y:.1f}" class="grid"/>')
        parts.append(f'<text x="{left-8}" y="{y+4:.1f}" text-anchor="end">{fmt.format(val)}</text>')
    parts.append(f'<line x1="{left}" y1="{top+ph}" x2="{w-right}" y2="{top+ph}" class="axis"/>')
    parts.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top+ph}" class="axis"/>')
    n=len(values); slot=pw/n; bw=slot*0.6
    for i,(lab,v) in enumerate(zip(labels,values)):
        x=left+slot*i+(slot-bw)/2
        bh=ph*v/vmax
        y=top+ph-bh
        parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{bh:.1f}" fill="{color}" class="bar"/>')
        parts.append(f'<text x="{x+bw/2:.1f}" y="{y-5:.1f}" text-anchor="middle">{fmt.format(v)}{unit}</text>')
        parts.append(f'<text x="{x+bw/2:.1f}" y="{top+ph+18:.1f}" text-anchor="middle">{html.escape(str(lab))}</text>')
    save(name,parts)

def stacked_chart(name, title, categories, series, colors, ymax=None, w=1000, h=460):
    # series: list of (name, [values])
    parts=svg_start(w,h,title)
    left,top,bottom,right=70,70,95,25
    pw,ph=w-left-right,h-top-bottom
    totals=[sum(vals[i] for _,vals in series) for i in range(len(categories))]
    vmax=ymax or max(totals)*1.12
    for i in range(6):
        y=top+ph-ph*i/5; val=vmax*i/5
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{w-right}" y2="{y:.1f}" class="grid"/>')
        parts.append(f'<text x="{left-8}" y="{y+4:.1f}" text-anchor="end">{val:.0f}</text>')
    parts.append(f'<line x1="{left}" y1="{top+ph}" x2="{w-right}" y2="{top+ph}" class="axis"/>')
    parts.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top+ph}" class="axis"/>')
    n=len(categories); slot=pw/n; bw=slot*0.55
    for i,cat in enumerate(categories):
        x=left+slot*i+(slot-bw)/2; y=top+ph
        for si,(sname,vals) in enumerate(series):
            v=vals[i]; bh=ph*v/vmax
            y-=bh
            parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{bh:.1f}" fill="{colors[si]}" class="bar"/>')
            if bh>12:
                parts.append(f'<text x="{x+bw/2:.1f}" y="{y+bh/2+4:.1f}" text-anchor="middle" fill="white" font-size="10">{v:.1f}</text>')
        parts.append(f'<text x="{x+bw/2:.1f}" y="{top+ph+16:.1f}" text-anchor="middle" font-size="10">{html.escape(cat)}</text>')
    # legend
    lx=left; ly=top+ph+35
    for si,(sname,_) in enumerate(series):
        ff=colors[si]
        parts.append(f'<rect x="{lx}" y="{ly}" width="12" height="12" fill="{ff}"/>')
        parts.append(f'<text x="{lx+16}" y="{ly+10}">{html.escape(sname)}</text>')
        lx += 130
        if lx > w-150:
            lx=left; ly+=18
    save(name,parts)

# 1 baseline stage breakdown
cats=['va_5s','va_10s','va_15s','img_5s','img_10s','img_15s']
# values from results.md
bars={
 'diffuse':[53.317,91.344,128.771,34.333,62.448,100.060],
 'encode_prompt':[1.135,1.222,1.191,1.285,1.254,1.251],
 'visual_cond':[7.237,8.051,8.053,1.316,1.310,1.305],
 'video_vae':[2.723,5.198,7.786,2.733,5.198,7.728],
 'audio_vae':[0.909,2.025,3.006,0.909,2.021,3.004],
}
tot=[71.891,115.342,156.682,42.884,75.062,116.880]
other=[max(0,tot[i]-sum(v[i] for v in bars.values())) for i in range(6)]
series=list(bars.items())+[('other/decode_pack',other)]
colors=['#4e79a7','#f28e2b','#e15759','#76b7b2','#59a14f','#9c755f']
stacked_chart('baseline_omni_stage_breakdown.svg','Omni Ref2VA 4-card BF16 baseline: stage breakdown (s)',cats,series,colors)

# 2 V1 DiT progress
bar_chart('v1_dit_progress.svg','V1 4-card DiT diffuse progress (seconds)',['baseline','A4-topk','A5-pair','A6-fusedlayout'],[32.4357,31.5948,29.7932,29.3777],y_label='DiT s',fmt='{:.3f}',unit='s',color='#59a14f',ymax=36)

# 3 MXFP8 vs BF16
bar_chart('mxfp8_omni_dit.svg','Omni 5s ref2va: BF16 vs MXFP8 DiT (s)',['BF16 control','MXFP8'],[50.916,42.178],fmt='{:.3f}',unit='s',color='#f28e2b',ymax=60)

# 4 stage/flow compare from h3_flow.csv
flow_rows=[]
with open('H3-case/profiling_20261216/analysis/h3_flow.csv') as f:
    for r in csv.DictReader(f):
        if r['rank']=='0': flow_rows.append(r)
selected=[]
for r in flow_rows:
    if r['case'] in ('V1_base362','V1_A123_362','Omni_pool3_img124'):
        selected.append(r)
if selected:
    cats=[r['case'] for r in selected]
    keys=['qkv','gate','bsa','out','up','down','other']
    series=[]
    for k in keys:
        series.append((k,[float(r[k]) for r in selected]))
    residual=[]
    for r in selected:
        used=sum(float(r[k]) for k in keys)
        residual.append(max(0.0,float(r['window'])-used))
    series.append(('comm/gap/etc',residual))
    colors=['#4e79a7','#f28e2b','#e15759','#76b7b2','#59a14f','#b07aa1','#9c755f','#bab0ac']
    stacked_chart('h3_flow_phase_compare.svg','Trace window composition: V1 base vs V1 A123 vs Omni pool3 (ms)',cats,series,colors)

# 5 latest 4/8 card fastest e2e
# read performance_all TSVs
import re
def read_perf(path):
    rows=[]
    with open(path) as f:
        rd=[line.rstrip('\n').split('\t') for line in f if line.strip()]
    hdr=rd[0]
    for line in rd[1:]:
        rows.append(dict(zip(hdr,line)))
    return rows
p4=read_perf('H3-adapt/deliver/test_results/performance_all.tsv')
p8=read_perf('H3-adapt/deliver/test_results/performance_8card_all.tsv')
def label(r):
    w={'V1':'V1','Omni':'Omni'}.get(r['权重'],r['权重'])
    return f"{r['profile'][:3]}-{w}-{r['task']}-{r['duration']}"
# use fastest only and group by scenario config in stable sorted order from files
for fname,title,profile in [('cleanup_fastest_4_8_e2e.svg','Fastest config E2E: 4-card vs 8-card (s)','fastest')]:
    r4=[r for r in p4 if r['profile']==profile]
    r8=[r for r in p8 if r['profile']==profile]
    # sort same order using task/duration/weights
    def key(r):
        task=r['task']; dur=int(r['duration'].rstrip('s'))
        rank={'t2va':0,'fl2va':1,'Omni（3图）':2,'Omni（视频+音频）':3}.get(task,9)
        return (rank,dur)
    r4=sorted(r4,key=key); r8=sorted(r8,key=key)
    cats=[f"{r['task']}-{r['duration']}" for r in r4]
    v4=[float(r['e2e_s']) for r in r4]; v8=[float(r['e2e_s']) for r in r8]
    # grouped bars manual via stacked? create stacked with values not stacked? use simple grouped chart function
    parts=svg_start(1000,460,title)
    left,top,bottom,right=70,70,95,25; pw=1000-left-right; ph=460-top-bottom; vmax=max(v4+v8)*1.12
    for i in range(6):
        y=top+ph-ph*i/5; val=vmax*i/5
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="1000-{right}" y2="{y:.1f}" class="grid"/>')
        parts.append(f'<text x="{left-8}" y="{y+4:.1f}" text-anchor="end">{val:.0f}</text>')
    parts.append(f'<line x1="{left}" y1="{top+ph}" x2="1000-{right}" y2="{top+ph}" class="axis"/>')
    n=len(cats); slot=pw/n; bw=slot*0.25
    for i,cat in enumerate(cats):
        for j,(v,color) in enumerate([(v4[i],'#4e79a7'),(v8[i],'#59a14f')]):
            x=left+slot*i+slot*0.18 + j*bw
            bh=ph*v/vmax; y=top+ph-bh
            parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{bh:.1f}" fill="{color}" class="bar"/>')
            parts.append(f'<text x="{x+bw/2:.1f}" y="{y-3:.1f}" text-anchor="middle" font-size="9">{v:.1f}</text>')
        parts.append(f'<text x="{left+slot*i+slot/2:.1f}" y="{top+ph+20:.1f}" text-anchor="middle" font-size="9">{html.escape(cat)}</text>')
    parts.append(f'<rect x="{left}" y="{top+ph+40}" width="12" height="12" fill="#4e79a7"/><text x="{left+18}" y="{top+ph+50}">4-card</text>')
    parts.append(f'<rect x="{left+120}" y="{top+ph+40}" width="12" height="12" fill="#59a14f"/><text x="{left+138}" y="{top+ph+50}">8-card</text>')
    save(fname,parts)
print('charts generated')

# additional charts
# Omni stack1 before/after e2e (from omni_ref2va_latest_20261222.md)
import math
cats=['img_5s','img_10s','img_15s','va_5s','va_10s','va_15s']
base=[42.884,75.062,116.880,71.891,115.342,156.682]
latest=[24.992,47.878,75.155,37.651,70.517,95.845]
target=[25.730,45.037,70.128,43.135,69.205,94.009]
# grouped bar with 3 series
parts=svg_start(1000,460,'Omni Ref2VA 4-card E2E: baseline vs stack1 vs 40% target (s)')
left,top,bottom,right=70,70,95,25; pw=1000-left-right; ph=460-top-bottom; vmax=max(base+latest+target)*1.12
for i in range(6):
    y=top+ph-ph*i/5; val=vmax*i/5
    parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{1000-right}" y2="{y:.1f}" class="grid"/>')
    parts.append(f'<text x="{left-8}" y="{y+4:.1f}" text-anchor="end">{val:.0f}</text>')
parts.append(f'<line x1="{left}" y1="{top+ph}" x2="{1000-right}" y2="{top+ph}" class="axis"/>')
n=len(cats); slot=pw/n; bw=slot*0.2
series=[('baseline',base,'#4e79a7'),('stack1',latest,'#59a14f'),('target',target,'#e15759')]
for i,cat in enumerate(cats):
    for j,(nm,vals,color) in enumerate(series):
        v=vals[i]; bh=ph*v/vmax; x=left+slot*i+slot*0.12+j*bw; y=top+ph-bh
        parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{bh:.1f}" fill="{color}" class="bar"/>')
        parts.append(f'<text x="{x+bw/2:.1f}" y="{y-3:.1f}" text-anchor="middle" font-size="8">{v:.1f}</text>')
    parts.append(f'<text x="{left+slot*i+slot/2:.1f}" y="{top+ph+20:.1f}" text-anchor="middle" font-size="10">{cat}</text>')
lx=left; ly=top+ph+40
for j,(nm,_,color) in enumerate(series):
    parts.append(f'<rect x="{lx}" y="{ly}" width="12" height="12" fill="{color}"/><text x="{lx+18}" y="{ly+10}">{nm}</text>'); lx+=140
save('omni_stack1_before_after.svg',parts)

# 4/8 card default e2e too maybe already fastest; create default chart
for fname,title,profile in [('cleanup_default_4_8_e2e.svg','Default config E2E: 4-card vs 8-card (s)','default')]:
    p4=read_perf('H3-adapt/deliver/test_results/performance_all.tsv')
    p8=read_perf('H3-adapt/deliver/test_results/performance_8card_all.tsv')
    r4=sorted([r for r in p4 if r['profile']==profile],key=key)
    r8=sorted([r for r in p8 if r['profile']==profile],key=key)
    cats=[f"{r['task']}-{r['duration']}" for r in r4]
    v4=[float(r['e2e_s']) for r in r4]; v8=[float(r['e2e_s']) for r in r8]
    parts=svg_start(1000,460,title)
    left,top,bottom,right=70,70,95,25; pw=1000-left-right; ph=460-top-bottom; vmax=max(v4+v8)*1.12
    for i in range(6):
        y=top+ph-ph*i/5; val=vmax*i/5
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{1000-right}" y2="{y:.1f}" class="grid"/>')
        parts.append(f'<text x="{left-8}" y="{y+4:.1f}" text-anchor="end">{val:.0f}</text>')
    parts.append(f'<line x1="{left}" y1="{top+ph}" x2="{1000-right}" y2="{top+ph}" class="axis"/>')
    n=len(cats); slot=pw/n; bw=slot*0.25
    for i,cat in enumerate(cats):
        for j,(v,color) in enumerate([(v4[i],'#4e79a7'),(v8[i],'#59a14f')]):
            x=left+slot*i+slot*0.18+j*bw; bh=ph*v/vmax; y=top+ph-bh
            parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{bh:.1f}" fill="{color}" class="bar"/>')
            parts.append(f'<text x="{x+bw/2:.1f}" y="{y-3:.1f}" text-anchor="middle" font-size="9">{v:.1f}</text>')
        parts.append(f'<text x="{left+slot*i+slot/2:.1f}" y="{top+ph+20:.1f}" text-anchor="middle" font-size="9">{html.escape(cat)}</text>')
    parts.append(f'<rect x="{left}" y="{top+ph+40}" width="12" height="12" fill="#4e79a7"/><text x="{left+18}" y="{top+ph+50}">4-card</text>')
    parts.append(f'<rect x="{left+120}" y="{top+ph+40}" width="12" height="12" fill="#59a14f"/><text x="{left+138}" y="{top+ph+50}">8-card</text>')
    save(fname,parts)

# qtrim microbench chart
bar_chart('qtrim_microbench.svg','QTrim microbenchmark: kv / order variants (ms)',['kv=128','kv=256','snake','seq','greedy','sorted_rr'],[43.76,32.87,31.93,34.71,34.30,34.82],fmt='{:.2f}',unit='ms',color='#b07aa1',ymax=50)

# vae lossy audio_other chart
cats2=['T2VA-5s','T2VA-10s','T2VA-15s','Omni3img-5s','Omni3img-10s','Omni3img-15s']
def4=[3.625,7.273,10.780,3.753,7.647,11.258]
fast4=[1.028,1.901,2.851,1.173,2.281,3.274]
parts=svg_start(1000,460,'4-card audio_other_s: default vs fastest (H3_LOSSY_OPT)')
left,top,bottom,right=70,70,95,25; pw=1000-left-right; ph=460-top-bottom; vmax=max(def4+fast4)*1.15
for i in range(6):
    y=top+ph-ph*i/5; val=vmax*i/5
    parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{1000-right}" y2="{y:.1f}" class="grid"/>')
    parts.append(f'<text x="{left-8}" y="{y+4:.1f}" text-anchor="end">{val:.0f}</text>')
parts.append(f'<line x1="{left}" y1="{top+ph}" x2="{1000-right}" y2="{top+ph}" class="axis"/>')
n=len(cats2); slot=pw/n; bw=slot*0.25
for i,cat in enumerate(cats2):
    for j,(v,color) in enumerate([(def4[i],'#4e79a7'),(fast4[i],'#e15759')]):
        x=left+slot*i+slot*0.18+j*bw; bh=ph*v/vmax; y=top+ph-bh
        parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{bh:.1f}" fill="{color}" class="bar"/>')
        parts.append(f'<text x="{x+bw/2:.1f}" y="{y-3:.1f}" text-anchor="middle" font-size="9">{v:.2f}</text>')
    parts.append(f'<text x="{left+slot*i+slot/2:.1f}" y="{top+ph+20:.1f}" text-anchor="middle" font-size="9">{cat}</text>')
parts.append(f'<rect x="{left}" y="{top+ph+40}" width="12" height="12" fill="#4e79a7"/><text x="{left+18}" y="{top+ph+50}">default</text>')
parts.append(f'<rect x="{left+120}" y="{top+ph+40}" width="12" height="12" fill="#e15759"/><text x="{left+138}" y="{top+ph+50}">fastest (LOSSY_OPT=1)</text>')
save('vae_lossy_audio.svg',parts)
