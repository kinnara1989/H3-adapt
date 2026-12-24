import torch, torch_npu
torch.npu.set_device(0); dev=torch.device("npu:0")
torch.manual_seed(0)
M,K,N=1024,5376,21504
w=torch.randn(N,K,dtype=torch.bfloat16,device=dev)*0.02
x=torch.randn(M,K,dtype=torch.bfloat16,device=dev)
wq,ws=torch_npu.npu_dynamic_mx_quant(w,dst_type=torch_npu.float8_e4m3fn)
print("wq",wq.shape,wq.dtype,"ws",ws.shape,ws.dtype)
print("ws raw", ws.shape, ws.dtype)
wcanon=wq.transpose(0,1).contiguous()
if ws.ndim==2:
    scanon=ws.reshape(N,-1,2).transpose(0,1).contiguous()
else:
    scanon=ws.transpose(0,1).contiguous()
print("canon",wcanon.shape,scanon.shape,scanon.dtype)
xq,xs=torch_npu.npu_dynamic_mx_quant(x,dst_type=torch_npu.float8_e4m3fn)
print("xq",xq.shape,xq.dtype,"xs",xs.shape,xs.dtype)
def qmm(xq,xs,w,s,outdtype=torch.bfloat16):
    return torch_npu.npu_quant_matmul(xq,w,s,scale_dtype=torch_npu.float8_e8m0fnu,pertoken_scale=xs,pertoken_scale_dtype=torch_npu.float8_e8m0fnu,output_dtype=outdtype,group_sizes=[1,1,32])
full=qmm(xq,xs,wcanon,scanon)
qsize=14336
for outd in (torch.bfloat16,torch.float32):
    try:
        y=qmm(xq,xs,wcanon[:,:qsize].contiguous(),scanon[:,:qsize,:].contiguous(),outd)
        y2=qmm(xq,xs,wcanon[:,qsize:].contiguous(),scanon[:,qsize:,:].contiguous(),outd)
        print("outdtype",outd,"y",y.shape,y.dtype,"eqfull",torch.equal(y,full[:,:qsize]),"eq2",torch.equal(y2,full[:,qsize:]))
        if outd==torch.float32:
            ysum=(y+y2).to(torch.bfloat16)
            print("f32 sum eq",torch.equal(ysum,full),"maxdiff",(ysum.float()-full.float()).abs().max().item())
    except Exception as e:
        print("outdtype",outd,"FAILED",type(e).__name__,str(e)[:200])
