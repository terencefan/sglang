import ctypes
import os
import torch

_layouts = {}
_project = None
_seen=set()

def prepare_layer(layer):
    if os.environ.get('PD_ROLE', '').lower() == 'prefill' or not os.environ.get('C550_EXPERT_LIBRARY'):
        return
    w13,w2=layer.w13_weight,layer.w2_weight
    if prepared(w13): return
    experts=w13.shape[0]
    if tuple(w13.shape)!=(experts,576,2560) or tuple(w2.shape)!=(experts,5120,144):
        return
    for weight,scales in ((w13,layer.w13_weight_scale_inv),(w2,layer.w2_weight_scale_inv)):
        _,n,half=weight.shape
        k=2*half
        if weight.dtype!=torch.int8 or scales.dtype!=torch.uint8 or scales.shape!=(experts,k//32,n):
            raise ValueError('Unexpected C550 FP4 checkpoint layout')
        lut=torch.arange(256,device=weight.device)
        hi,lo=lut>>4,lut&15
        lut=(((hi^((hi&7)<2).int())<<4)|(lo^((lo&7)<2).int())).byte()
        # Replace each expert in place, so temporary conversion storage is bounded.
        for e in range(experts):
            packed=lut[weight[e].view(torch.uint8).long()]
            ab,cd=packed[...,::2],packed[...,1::2]
            encoded=torch.stack([(ab&15)|((cd&15)<<4),(ab>>4)|(cd&240)],-1).flatten(-2)
            sc=scales[e].T
            chunks,tail=divmod(k,128)
            main=encoded[:,:chunks*64].reshape(n//16,16,chunks,8,4,2).permute(0,2,4,1,3,5).flatten(1)
            main_sc=sc[:,:chunks*4].reshape(n//16,16,chunks,4).transpose(1,2).flatten(1)
            if tail:
                end=encoded[:,chunks*64:].reshape(n//16,16,2,4,2).permute(0,3,1,2,4).flatten(1)
                main=torch.cat([main,end],1)
                main_sc=torch.cat([main_sc,sc[:,chunks*4:].reshape(n//16,16)],1)
            weight[e].view(torch.uint8).copy_(main.reshape_as(weight[e]))
            scales[e].copy_(main_sc.reshape_as(scales[e]))
        _layouts[weight.data_ptr()]=(weight,scales)

def prepared(weight):
    return weight.data_ptr() in _layouts

def pack_rows(hidden,ids,experts):
    idx=torch.arange(ids.numel(),device=hidden.device,dtype=torch.int32)
    ids=ids.int().contiguous()
    if (384<=ids.numel()<=2048 or
        (experts==384 and ids.ndim==2 and ids.shape[1]==6 and ids.numel() in (192,288,336))):
        lib=_online_library()
        groups=torch.full((ids.numel(),17),-1,dtype=torch.int32,device=ids.device)
        lib.make(ids.data_ptr(),groups.data_ptr(),ids.numel(),experts,torch.cuda.current_stream().cuda_stream)
        return hidden,idx.reshape_as(ids),(ids,groups)
    return hidden,idx.reshape_as(ids),ids

_online_lib=None
def _online_library():
    global _online_lib
    if _online_lib is None:
        _online_lib=ctypes.CDLL(os.environ['C550_EXPERT_LIBRARY'])
        _online_lib.make.argtypes=[ctypes.c_void_p]*2+[ctypes.c_int]*2+[ctypes.c_void_p]
        _online_lib.grouped_project.argtypes=[ctypes.c_void_p]*5+[ctypes.c_int]*3+[ctypes.c_void_p]
    return _online_lib

def project(lhs,rhs,out,tiles):
    global _project
    x=lhs[0]
    w,scale=_layouts[rhs[0].data_ptr()]
    if isinstance(tiles,tuple):
        ids,groups=tiles
        _online_library().grouped_project(*(t.data_ptr() for t in (x,w,scale,out,groups)),ids.numel(),ids.shape[1],x.shape[-1],torch.cuda.current_stream().cuda_stream)
        return
    m=tiles.numel()
    k=x.shape[-1]
    if not (x.dtype==out.dtype==torch.bfloat16 and x.is_contiguous() and out.is_contiguous()
            and tiles.ndim==2 and m==out.shape[0] and tiles.dtype==torch.int32 and tiles.is_contiguous()):
        raise ValueError('Invalid compact FP4 projection operands')
    key=(k,out.shape[1])
    if key not in _seen:
        print('C550 multitile projection',key,'device',x.device,flush=True)
        _seen.add(key)
    if _project is None:
        lib=ctypes.CDLL(os.environ['C550_EXPERT_LIBRARY'])
        _project=lib.project
        _project.argtypes=[ctypes.c_void_p]*5+[ctypes.c_int]*5+[ctypes.c_void_p]
    rc=_project(*(t.data_ptr() for t in (x,w,scale,out,tiles)),m,out.shape[1],k,w.shape[0],tiles.shape[1],torch.cuda.current_stream().cuda_stream)
    if rc:
        raise RuntimeError(f'C550 expert projection launch failed ({rc})')
