import torch
import triton
import triton.language as tl

@triton.jit
def _slots(TABLE,REQ,LENS,OUT,L:tl.constexpr,S0:tl.constexpr,S1:tl.constexpr,R:tl.constexpr,BLOCK:tl.constexpr):
    row=tl.program_id(0)
    pos=tl.program_id(1)*BLOCK+tl.arange(0,BLOCK)
    end=tl.load(LENS+row)
    req=tl.load(REQ+row).to(tl.int64)
    value=tl.load(TABLE+req*S0+pos*R*S1,(pos<L)&(pos<end),other=0).to(tl.int64)
    tl.store(OUT+row*L+pos,value//R,pos<L)

def slots(table,req,lens,length,ratio):
    req=req.contiguous()
    lens=lens.contiguous()
    out=torch.empty((req.numel(),length),device=req.device,dtype=torch.int64)
    if out.numel():
        _slots[(req.numel(),triton.cdiv(length,512))](table,req,lens,out,length,*table.stride(),ratio,512)
    return out
