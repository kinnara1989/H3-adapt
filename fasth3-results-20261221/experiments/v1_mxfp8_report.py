import csv,hashlib,json,re,subprocess,sys
from pathlib import Path

def metric(folder,name,frames):
    p=folder/'outputs'/f'{name}.mp4'; h=(folder/'headers'/f'{name}.hdr').read_text()
    x={k.lower():v for k,v in re.findall(r'^([\w-]+): (.+)$',h,re.M)}
    assert '200 OK' in h and p.stat().st_size==int(x['content-length'])
    dit=json.loads(x['x-stage-durations'])['MiniMaxH3Pipeline.diffuse']
    return p,(dit,float(x['x-inference-time-s']),float(x['x-peak-memory-mb']),hashlib.md5(p.read_bytes()).hexdigest())

def score(a,b):
    p=subprocess.run(['ffmpeg','-nostdin','-hide_banner','-nostats','-xerror','-i',a,'-i',b,'-filter_complex','[0:v][1:v]ssim;[0:v][1:v]psnr','-an','-f','null','-'],capture_output=True,text=True,check=True)
    return re.findall(r'(?:All|average):([\d.]+|inf)',p.stderr)[-2:]

root=Path(sys.argv[1]); rows=[]
for run in ('run1','run2','run3'):
    a,base=metric(root/'control',f't2va_f362_{run}',362); b,new=metric(root/'mxfp8',f't2va_f362_{run}',362)
    rows.append([run,*base,*new,100*(1-new[0]/base[0]),*score(a,b)])
print('run,base_dit,base_total,base_peak,base_md5,mxfp8_dit,mxfp8_total,mxfp8_peak,mxfp8_md5,dit_reduction_pct,ssim,psnr')
for row in rows: print(','.join(map(str,row)))
for j,label in ((1,'base_dit'),(2,'base_total'),(3,'base_peak'),(5,'mxfp8_dit'),(6,'mxfp8_total'),(7,'mxfp8_peak'),(9,'reduction')):
    vals=sorted(float(r[j]) for r in rows); print(f'median_{label}={vals[1]}')
