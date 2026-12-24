import torch, torch_npu
torch.npu.set_device(0); dev=torch.device("npu:0")
torch.manual_seed(0)
M,K,N=21568,7168,5376
w=torch.randn(N,K,dtype=torch.bfloat16,device=dev)*0.02
x=torch.randn(M,K,dtype=torch.bfloat16,device=dev)
wq,ws=torch_npu.npu_dynamic_mx_quant(w,dst_type=torch_npu.float8_e4m3fn)
wcanon=wq.transpose(0,1).contiguous(); scanon=ws.transpose(0,1).contiguous()
xq,xs=torch_npu.npu_dynamic_mx_quant(x,dst_type=torch_npu.float8_e4m3fn)
def qmm(xq,xs,w,s,outdtype=torch.bfloat16):
    return torch_npu.npu_quant_matmul(xq,w,s,scale_dtype=torch_npu.float8_e8m0fnu,pertoken_scale=xs,pertoken_scale_dtype=torch_npu.float8_e8m0fnu,output_dtype=outdtype,group_sizes=[1,1,32])
full=qmm(xq,xs,wcanon,scanon)
h=K//2
w0=wcanon[:h].contiguous(); w1=wcanon[h:].contiguous()
s0=scanon[:h//64].contiguous(); s1=scanon[h//64:].contiguous()
xs0=xs[:,:h//64,:].contiguous(); xs1=xs[:,h//64:,:].contiguous()
xq0=xq[:,:h].contiguous(); xq1=xq[:,h:].contiguous()
def split_f32():
    y0=qmm(xq0,xs0,w0,s0,torch.float32); y1=qmm(xq1,xs1,w1,s1,torch.float32); return (y0+y1).to(torch.bfloat16)
def split_bf16():
    y0=qmm(xq0,xs0,w0,s0); y1=qmm(xq1,xs1,w1,s1); return y0+y1
for name,fn in (("split_bf16",split_bf16),("split_f32",split_f32)):
    y=fn(); torch.npu.synchronize(); d=(y.float()-full.float()).abs()
    print(name,"maxdiff",d.max().item(),"nonzero",int((d>0).sum().item()))
def bench(fn,iters=20):
    fn(); torch.npu.synchronize(); ts=[]
    for _ in range(iters):
        st=torch.npu.Event(enable_timing=True); en=torch.npu.Event(enable_timing=True)
        st.record(); fn(); en.record(); torch.npu.synchronize(); ts.append(st.elapsed_time(en))
    ts.sort(); return ts[len(ts)//2]
def full_q():
    q,s=torch_npu.npu_dynamic_mx_quant(x,dst_type=torch_npu.float8_e4m3fn); return qmm(q,s,wcanon,scanon)
def full_gemm_only(): return qmm(xq,xs,wcanon,scanon)
def half_f32_only(): return qmm(xq0,xs0,w0,s0,torch.float32)
def half_bf16_only(): return qmm(xq0,xs0,w0,s0)
def split_f32_preq():
    y0=qmm(xq0,xs0,w0,s0,torch.float32); y1=qmm(xq1,xs1,w1,s1,torch.float32); return (y0+y1).to(torch.bfloat16)
def split_f32_seqonly():
    y0=qmm(xq0,xs0,w0,s0,torch.float32); y1=qmm(xq1,xs1,w1,s1,torch.float32); return y0+y1
def quant_only():
    q,s=torch_npu.npu_dynamic_mx_quant(x,dst_type=torch_npu.float8_e4m3fn); return q
def addcast(y0,y1): return (y0+y1).to(torch.bfloat16)
y0=qmm(xq0,xs0,w0,s0,torch.float32); y1=qmm(xq1,xs1,w1,s1,torch.float32)
for name,fn in (("full_q",full_q),("full_gemm_only",full_gemm_only),("half_f32_only",half_f32_only),("half_bf16_only",half_bf16_only),("split_bf16_preq",lambda: qmm(xq0,xs0,w0,s0)+qmm(xq1,xs1,w1,s1)),("split_f32_preq",split_f32_preq),("addcast_only",lambda: addcast(y0,y1)),("quant_only",quant_only)):
    print(name, round(bench(fn),4),"ms")
