"""Decode paged FP4 Indexer K directly into BF16 without int64 intermediates."""
import torch
import triton
import triton.language as tl

@triton.jit
def _dequant(Buf,Slots,Table,Out,N,P:tl.constexpr,Stride:tl.constexpr,R:tl.constexpr):
    rows=tl.program_id(0)*R+tl.arange(0,R)
    dims=tl.arange(0,128)
    slots=tl.load(Slots+rows,rows<N,other=0)
    page=slots//P;off=slots%P
    raw=tl.load(Buf+page[:,None]*Stride+off[:,None]*64+dims[None,:]//2,rows[:,None]<N,other=0).to(tl.int32)&255
    codes=(raw>>((dims[None,:]%2)*4))&15
    vals=tl.load(Table+codes)
    exps=tl.load(Buf+page[:,None]*Stride+P*64+off[:,None]*4+dims[None,:]//32,rows[:,None]<N,other=127).to(tl.int32)&255
    # exp2(e-127): e=0 is a Float32 subnormal; e=255 overflows to infinity.
    bits=tl.where(exps==0,0x00400000,exps<<23)
    scale=bits.to(tl.float32,bitcast=True)
    tl.store(Out+rows[:,None]*128+dims[None,:],vals*scale,rows[:,None]<N)

def dequant(buf,slots,page_size,table):
    assert buf.dtype in (torch.int8,torch.uint8) and buf.stride(-1)==1
    if slots is None:raise ValueError('Caller must provide explicit Indexer slots')
    slots=slots.to(torch.int64).contiguous()
    out=torch.empty((slots.numel(),128),device=buf.device,dtype=torch.bfloat16)
    if slots.numel():
        _dequant[(triton.cdiv(slots.numel(),32),)](buf,slots,table.to(buf.device),out,slots.numel(),page_size,buf.stride(0),32,num_warps=4)
    return out
