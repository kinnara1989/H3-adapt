import torch, torch_npu
torch.npu.set_device(0); dev=torch.device("npu:0")
torch.manual_seed(0)
def qmm(xq,xs,w,s,outdtype=torch.bfloat16):
    return torch_npu.npu_quant_matmul(xq,w,s,scale_dtype=torch_npu.float8_e8m0fnu,pertoken_scale=xs,pertoken_scale_dtype=torch_npu.float8_e8m0fnu,output_dtype=outdtype,group_sizes=[1,1,32])
def bench(fn,iters=15):
    fn(); torch.npu.synchronize(); ts=[]
    for _ in range(iters):
        st=torch.npu.Event(enable_timing=True); en=torch.npu.Event(enable_timing=True)
        st.record(); fn(); en.record(); torch.npu.synchronize(); ts.append(st.elapsed_time(en))
    ts.sort(); return ts[len(ts)//2]
# QKV split N: full N=21504 vs chunks N=10752 (x2), M=21568? use 12576 to save memory maybe 21568
M,K=21568,5376
w=torch.randn(21504,K,dtype=torch.bfloat16,device=dev)*0.02
x=torch.randn(M,K,dtype=torch.bfloat16,device=dev)
wq,ws=torch_npu.npu_dynamic_mx_quant(w,dst_type=torch_npu.float8_e4m3fn)
wc=wq.transpose(0,1).contiguous(); sc=ws.transpose(0,1).contiguous()
xq,xs=torch_npu.npu_dynamic_mx_quant(x,dst_type=torch_npu.float8_e4m3fn)
full=qmm(xq,xs,wc,sc)
# contiguous head split columns: Q0 0:3584,K0 7168:10752,V0 14336:17920 etc
cols0=list(range(0,3584))+list(range(7168,10752))+list(range(14336,17920))
cols1=list(range(3584,7168))+list(range(10752,14336))+list(range(17920,21504))
idx0=torch.tensor(cols0,device=dev); idx1=torch.tensor(cols1,device=dev)
def sel(t,idx):
    try: return t.index_select(1,idx).contiguous()
    except Exception: return t.view(torch.uint8).index_select(1,idx).contiguous().view(t.dtype)
w0=sel(wc,idx0); s0=sel(sc,idx0)
w1=sel(wc,idx1); s1=sel(sc,idx1)
y0=qmm(xq,xs,w0,s0); y1=qmm(xq,xs,w1,s1)
print("qkv chunk exact",torch.equal(y0,full[:,idx0]),torch.equal(y1,full[:,idx1]))
print("full",round(bench(lambda: qmm(xq,xs,wc,sc)),4),"split2",round(bench(lambda:(qmm(xq,xs,w0,s0),qmm(xq,xs,w1,s1))),4))
# M split qmm bitwise: N=5376,K=7168 (out_proj shape), M=21568
K2,N2=7168,5376
w2=torch.randn(N2,K2,dtype=torch.bfloat16,device=dev)*0.02
x2=torch.randn(M,K2,dtype=torch.bfloat16,device=dev)
wq2,ws2=torch_npu.npu_dynamic_mx_quant(w2,dst_type=torch_npu.float8_e4m3fn)
wc2=wq2.transpose(0,1).contiguous(); sc2=ws2.transpose(0,1).contiguous()
xq2,xs2=torch_npu.npu_dynamic_mx_quant(x2,dst_type=torch_npu.float8_e4m3fn)
full2=qmm(xq2,xs2,wc2,sc2)
t0=((M//2)//128)*128
q_a,s_a=torch_npu.npu_dynamic_mx_quant(x2[:t0].contiguous(),dst_type=torch_npu.float8_e4m3fn)
q_b,s_b=torch_npu.npu_dynamic_mx_quant(x2[t0:].contiguous(),dst_type=torch_npu.float8_e4m3fn)
print("quant M split eq",torch.equal(q_a.view(torch.uint8),xq2[:t0].contiguous().view(torch.uint8)),torch.equal(s_a.view(torch.uint8),xs2[:t0].contiguous().view(torch.uint8)),torch.equal(q_b.view(torch.uint8),xq2[t0:].contiguous().view(torch.uint8)),torch.equal(s_b.view(torch.uint8),xs2[t0:].contiguous().view(torch.uint8)))
ya=qmm(q_a,s_a,wc2,sc2); yb=qmm(q_b,s_b,wc2,sc2)
print("qmm M split exact",torch.equal(ya,full2[:t0]),torch.equal(yb,full2[t0:]))
print("full2",round(bench(lambda: qmm(xq2,xs2,wc2,sc2)),4),"splitM2",round(bench(lambda:(qmm(xq2[:t0].contiguous(),xs2[:t0].contiguous(),wc2,sc2),qmm(xq2[t0:].contiguous(),xs2[t0:].contiguous(),wc2,sc2))),4))
