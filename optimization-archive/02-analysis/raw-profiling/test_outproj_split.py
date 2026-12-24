import torch, torch_npu
torch.npu.set_device(0); dev=torch.device("npu:0")
torch.manual_seed(0)
M,K,N=21568,7168,7168
w=torch.randn(N,K,dtype=torch.bfloat16,device=dev)*0.02
x=torch.randn(M,K,dtype=torch.bfloat16,device=dev)
wq,ws=torch_npu.npu_dynamic_mx_quant(w,dst_type=torch_npu.float8_e4m3fn)
wcanon=wq.transpose(0,1).contiguous()
scanon=ws.transpose(0,1).contiguous()
xq,xs=torch_npu.npu_dynamic_mx_quant(x,dst_type=torch_npu.float8_e4m3fn)
def qmm(xq,xs,w,s,outdtype=torch.bfloat16):
    return torch_npu.npu_quant_matmul(xq,w,s,scale_dtype=torch_npu.float8_e8m0fnu,pertoken_scale=xs,pertoken_scale_dtype=torch_npu.float8_e8m0fnu,output_dtype=outdtype,group_sizes=[1,1,32])
full=qmm(xq,xs,wcanon,scanon)
h=K//2
w0=wcanon[:h].contiguous(); w1=wcanon[h:].contiguous()
s0=scanon[:h//64].contiguous(); s1=scanon[h//64:].contiguous()
xs0=xs[:,:h//64,:].contiguous(); xs1=xs[:,h//64:,:].contiguous()
xq0=xq[:,:h].contiguous(); xq1=xq[:,h:].contiguous()
# separate activation quant per chunk
q0,s0a=torch_npu.npu_dynamic_mx_quant(x[:,:h].contiguous(),dst_type=torch_npu.float8_e4m3fn)
q1,s1a=torch_npu.npu_dynamic_mx_quant(x[:,h:].contiguous(),dst_type=torch_npu.float8_e4m3fn)
def eqfp(a,b): return torch.equal(a.view(torch.uint8),b.view(torch.uint8))
print("quant split eq",eqfp(q0,xq0),eqfp(q1,xq1),torch.equal(s0a.view(torch.uint8),xs0.view(torch.uint8)),torch.equal(s1a.view(torch.uint8),xs1.view(torch.uint8)))
def split_bf16():
    y0=qmm(xq0,xs0,w0,s0); y1=qmm(xq1,xs1,w1,s1); return y0+y1
def split_f32():
    y0=qmm(xq0,xs0,w0,s0,torch.float32); y1=qmm(xq1,xs1,w1,s1,torch.float32); return (y0+y1).to(torch.bfloat16)
for name,fn in (("split_bf16",split_bf16),("split_f32",split_f32)):
    y=fn(); torch.npu.synchronize()
    d=(y.float()-full.float()).abs()
    print(name,"equal",torch.equal(y,full),"maxdiff",d.max().item(),"meandiff",d.mean().item(),"nonzero",int((d>0).sum().item()))
# also QKV split at 7168/14336 exact
N2=21504; w2=torch.randn(N2,K,dtype=torch.bfloat16,device=dev)*0.02
wq2,ws2=torch_npu.npu_dynamic_mx_quant(w2,dst_type=torch_npu.float8_e4m3fn)
wc2=wq2.transpose(0,1).contiguous(); sc2=ws2.transpose(0,1).contiguous()
f2=qmm(xq,xs,wc2,sc2)
qsize=7168
qpart=qmm(xq,xs,wc2[:,:qsize].contiguous(),sc2[:,:qsize,:].contiguous())
kvpart=qmm(xq,xs,wc2[:,qsize:].contiguous(),sc2[:,qsize:,:].contiguous())
print("qkv split exact",torch.equal(qpart,f2[:,:qsize]),torch.equal(kvpart,f2[:,qsize:]))
def bench(fn,iters=15):
    fn(); torch.npu.synchronize(); ts=[]
    for _ in range(iters):
        st=torch.npu.Event(enable_timing=True); en=torch.npu.Event(enable_timing=True)
        st.record(); fn(); en.record(); torch.npu.synchronize(); ts.append(st.elapsed_time(en))
    ts.sort(); return ts[len(ts)//2]
def full_q():
    q,s=torch_npu.npu_dynamic_mx_quant(x,dst_type=torch_npu.float8_e4m3fn)
    return qmm(q,s,wcanon,scanon)
def split_bf16_q():
    q,s=torch_npu.npu_dynamic_mx_quant(x,dst_type=torch_npu.float8_e4m3fn)
    return qmm(q[:,:h].contiguous(),s[:,:h//64,:].contiguous(),w0,s0)+qmm(q[:,h:].contiguous(),s[:,h//64:,:].contiguous(),w1,s1)
def split_f32_q():
    q,s=torch_npu.npu_dynamic_mx_quant(x,dst_type=torch_npu.float8_e4m3fn)
    return (qmm(q[:,:h].contiguous(),s[:,:h//64,:].contiguous(),w0,s0,torch.float32)+qmm(q[:,h:].contiguous(),s[:,h//64:,:].contiguous(),w1,s1,torch.float32)).to(torch.bfloat16)
def split_f32_preq():
    y0=qmm(xq0,xs0,w0,s0,torch.float32); y1=qmm(xq1,xs1,w1,s1,torch.float32); return (y0+y1).to(torch.bfloat16)
for name,fn in (("full_q",full_q),("split_bf16_q",split_bf16_q),("split_f32_q",split_f32_q),("split_f32_preq",split_f32_preq)):
    print(name, round(bench(fn),4),"ms")
