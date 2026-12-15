import triton
import triton.language as tl
@triton.jit
def _weighted_six(x,w,y,positions,B:tl.constexpr,FACTOR:tl.constexpr):
    r=tl.program_id(1)
    col=tl.program_id(0)*B+tl.arange(0,B)
    acc=tl.full((B,),0,tl.float32)
    for j in tl.static_range(6):
        dest=tl.load(positions+r*6+j).to(tl.int64)
        valid=dest>=0
        weight=tl.load(w+r*6+j,mask=valid,other=0.)
        acc+=tl.load(x+tl.maximum(dest,0)*5120+col,(col<5120)&valid,0).to(tl.float32)*weight
    tl.store(y+r*5120+col,acc*FACTOR,col<5120)
