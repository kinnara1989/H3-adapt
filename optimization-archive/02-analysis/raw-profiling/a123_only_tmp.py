import glob,pandas as pd,numpy as np,pathlib
ROOT=pathlib.Path(__file__).resolve().parent.parent
def load(root):
 p=sorted(glob.glob(str(ROOT/root/'NRE-*/ASCEND_PROFILER_OUTPUT/kernel_details.csv')))[0]
 df=pd.read_csv(p, low_memory=False)
 for c in ['Start Time(us)','Duration(us)']: df[c]=pd.to_numeric(df[c],errors='coerce')
 df=df[df['Start Time(us)'].notna()&df['Duration(us)'].notna()].copy()
 t0=df['Start Time(us)'].min()
 df['rel']=(df['Start Time(us)']-t0)/1e6; df['end']=df['rel']+df['Duration(us)']/1e6
 return df
def merge(iv):
 iv=sorted((float(a),float(b)) for a,b in iv if b>a); m=[]
 for a,b in iv:
  if m and a<=m[-1][1]+1e-9: m[-1][1]=max(m[-1][1],b)
  else: m.append([a,b])
 return m
def prep_m(merged):
 return np.array([a for a,b in merged]), np.array([b for a,b in merged])
def overlap_iv(merged, queries):
 # total overlap length of merged intervals with list of query intervals
 if len(merged)==0 or len(queries)==0: return 0.0
 starts=np.array([a for a,b in merged]); ends=np.array([b for a,b in merged])
 pref=np.concatenate([[0.0],np.cumsum(ends-starts)])
 tot=0.0
 for qa,qb in queries:
  if qb<=qa: continue
  i=int(np.searchsorted(ends, qa, side='right')) # first end > qa? ends sorted
  # need i where end > qa
  while i<len(ends) and ends[i]<=qa: i+=1
  j=int(np.searchsorted(starts, qb, side='left')) # first start >= qb
  if i>=j: continue
  pieces_lo=np.maximum(starts[i:j],qa); pieces_hi=np.minimum(ends[i:j],qb)
  tot+=float(np.maximum(0,pieces_hi-pieces_lo).sum())
 return tot
def interval_union_len(iv): return sum(b-a for a,b in merge(iv))
def sub_intervals(gap, sub_merged):
 # length of gap not covered by sub_merged (single gap)
 return (gap[1]-gap[0]) - overlap_iv(sub_merged,[gap])

def cls(n,shape):
 if 'BlockSparseAttention' in n: return 'bsa'
 if n.startswith('aclnnMatmul_MatMulV3Common') or n.startswith('aclnnAddmm_MatMulV3Common'):
  return 'matmul_big' if shape in BIG else 'matmul_other'
 if 'BatchMatMulV3' in n or n.startswith('aclnnMatmul_BatchMatMulV3'): return 'bmm'
 if 'FlashAttentionScore' in n: return 'flash_attention'
 return 'vector'
BIG=['"27408,5376;28672,5376"','"27408,5376;21504,5376"','"27408,14336;5376,14336"','"27408,5376;7168,5376"','"27408,7168;5376,7168"']
for tag,root in [('a123','traces_4card_a123/diffusion_rank0')]:
 print('loading',root,flush=True); df=load(root); print('loaded',len(df),flush=True)
 cs=df[(df['Stream ID']==61)&(df['Accelerator Core']!='COMMUNICATION')].sort_values('rel')
 ref=cs[cs['Name'].str.contains('MatMulV3',na=False)&(cs['Input Shapes']=='"537,5376;21504,5376"')]
 rs=ref['rel'].values
 dit_start=cs[(cs.rel>=rs[0]-0.05)&(cs.rel<=rs[0])].rel.min()
 s=cs.sort_values('rel').reset_index(drop=True); gap=s['rel'].shift(-1)-s['end']; idx=s.index[(gap>0.5)&(s['rel']>25)][0]; dit_end=s.loc[idx,'end']
 print('\n===',tag,'window',round(dit_start,4),round(dit_end,4),round(dit_end-dit_start,3),'steps', [round(x,3) for x in np.diff(list(rs)+[dit_end])])
 cs=df[(df['Stream ID']==61)&(df['Accelerator Core']!='COMMUNICATION')&(df.rel>=dit_start)&(df.end<=dit_end+1e-3)].copy()
 gs=df[(df['Stream ID']==49)&(df['Accelerator Core']!='COMMUNICATION')&(df.rel>=dit_start)&(df.end<=dit_end+1e-3)].copy()
 comm=df[(df['Accelerator Core']=='COMMUNICATION')&(df.rel>=dit_start)&(df.rel<=dit_end)].copy()
 main_iv=list(zip(cs.rel,cs.end)); gate_iv=list(zip(gs.rel,gs.end))
 main_m=merge(main_iv); gate_m=merge(gate_iv); comm_m=merge(list(zip(comm.rel,comm.end)))
 print('main n',len(cs),'sum',round((cs.end-cs.rel).sum(),3),'union',round(sum(b-a for a,b in main_m),3))
 print('gate n',len(gs),'sum',round((gs.end-gs.rel).sum(),3),'union',round(sum(b-a for a,b in gate_m),3),'overlap_main',round(overlap_iv(main_m,gate_iv),3))
 print('union main+gate',round(interval_union_len(main_iv+gate_iv),3))
 cs['cat']=[cls(n,sh) for n,sh in zip(cs['Name'],cs['Input Shapes'])]
 for cat,g in cs.groupby('cat'):
  print(f"  {cat:14s} n={len(g):6d} sum={(g.end-g.rel).sum():7.3f} union={interval_union_len(list(zip(g.rel,g.end))):7.3f}")
 if len(gs): print('gate names',gs['Name'].value_counts().head(3).to_dict(),'avg ms',round((gs.end-gs.rel).mean()*1e3,3),'tshape',gs['Input Shapes'].iloc[0])
 comm['kind']=comm['Name'].map(lambda n:'alltoall' if 'alltoall' in n else ('allgather' if 'allGather' in n else ('aiv' if n=='AivKernel' else ('allreduce' if 'allReduce' in n else ('broadcast' if 'broadcast' in n else 'other')))))
 print('comm sums:')
 for k,g in comm.groupby('kind'):
  iv=list(zip(g.rel,g.end)); ul=interval_union_len(iv); ov=overlap_iv(main_m,iv); gm=merge(iv)
  print(f"  {k:10s} n={len(g):5d} sum={(g.end-g.rel).sum():6.3f} union={ul:6.3f} overlap_compute={ov:6.3f} nonoverlap={ul-ov:6.3f}")
 b=cs[cs['cat']=='bsa']; print('BSA n',len(b),'sum',round((b.end-b.rel).sum(),3),'avg ms',round((b.end-b.rel).mean()*1e3,3))
 # bubbles of main stream, and after allowing gate stream fill
 print('before gaps',flush=True); gaps=[]
 for i in range(len(main_m)-1):
  if main_m[i+1][0]-main_m[i][1]>1e-7: gaps.append((main_m[i][1],main_m[i+1][0]))
 if main_m[0][0]>dit_start+1e-7: gaps.insert(0,(dit_start,main_m[0][0]))
 if dit_end>main_m[-1][1]+1e-7: gaps.append((main_m[-1][1],dit_end))
 gates_ng=[g for g in gaps if sub_intervals(g,gate_m)>1e-7]
 print('bubbles main total',round(sum(b-a for a,b in gaps),3),'after gate fill',round(sum(sub_intervals(g,gate_m) for g in gaps),3))
 for k in ['alltoall','allgather','aiv','allreduce','broadcast']:
  kiv=[(g.rel,g.end) for _,g in comm[comm.kind==k].iterrows()]
  km=merge(kiv); ov=sum(overlap_iv(km,[g]) for g in gaps)
  print(f"  gap overlap {k}: {ov:.3f}")
 ov=sum(overlap_iv(comm_m,[g]) for g in gaps)
 print('  gap no-comm',round(sum(b-a for a,b in gaps)-ov,3))
 # gate overlap with main categories
 for cat,g in cs.groupby('cat'):
  print(f"  gate overlaps {cat}: {overlap_iv(gate_m,list(zip(g.rel,g.end))):.3f}")
 # new bubbles after gate fill overlap by class
 tot_after=0; after_comm={k:0.0 for k in ['alltoall','allgather','aiv','allreduce','broadcast','other','nocomm']}
 # compute uncovered gap pieces by sweeping minute segments? sample via intervals differences using event endpoints
 for ga,gb in gaps:
  # boundaries from gap and intersected gate intervals
  pts=[ga,gb]
  for a,b in gate_m:
   if b>ga and a<gb: pts += [max(ga,a),min(gb,b)]
  pts=sorted(set(pts))
  for a,b in zip(pts[:-1],pts[1:]):
   if b-a<1e-7: continue
   mid=(a+b)/2
   if overlap_iv(gate_m,[(a,b)]) > (b-a)*0.999: continue
   tot_after+=b-a
   # classify comm cover
   found=None
   for k in ['alltoall','allgather','aiv','allreduce','broadcast']:
    km=merge([(x.rel,x.end) for _,x in comm[comm.kind==k].iterrows()])
    if overlap_iv(km,[(a,b)])>(b-a)*0.5: found=k; break
   if found is None and overlap_iv(comm_m,[(a,b)])>(b-a)*0.5: found='other'
   after_comm[found or 'nocomm']+=b-a
 print('bubble after gate by class',{k:round(v,3) for k,v in after_comm.items() if v>0},'total',round(tot_after,3))
