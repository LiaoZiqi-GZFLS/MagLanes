"""Complex products for batched planar demagnetization in a single GPU pass."""
import torch
import triton
import triton.language as tl


@triton.jit
def _pair(a,b):
    return a[0]*b[0]-a[1]*b[1], a[0]*b[1]+a[1]*b[0]


@triton.jit
def _read2(addr, valid):
    return tl.load(addr,valid,0.), tl.load(addr+1,valid,0.)


@triton.jit
def _specmul_kernel(X,K,Y,P,tiles,BLOCK:tl.constexpr):
    tid = tl.program_id(0)
    row = tid // tiles
    i = (tid % tiles)*BLOCK + tl.arange(0,BLOCK)
    ok = i<P
    start = 2*(3*P*row + i)
    m0 = _read2(X+start,ok)
    m1 = _read2(X+start+2*P,ok)
    m2 = _read2(X+start+4*P,ok)
    cross = _read2(K+2*(P+i),ok)
    h0 = _pair(_read2(K+2*i,ok),m0)
    h1 = _pair(_read2(K+2*(2*P+i),ok),m1)
    h2 = _pair(_read2(K+2*(3*P+i),ok),m2)
    u = _pair(cross,m1)
    v = _pair(cross,m0)
    for part in tl.static_range(2):
        tl.store(Y+start+part,h0[part]+u[part],ok)
        tl.store(Y+start+2*P+part,v[part]+h1[part],ok)
        tl.store(Y+start+4*P+part,h2[part],ok)


def mix(freq,k):
    if not freq.is_contiguous() or not k.is_contiguous():
        raise ValueError("expected contiguous spectra")
    p = freq.shape[-2]*freq.shape[-1]
    tiles = triton.cdiv(p,256)
    result = torch.empty_like(freq)
    _specmul_kernel[(tiles*freq.shape[0],)](freq.view(torch.float32),k.view(torch.float32),
            result.view(torch.float32),p,tiles,BLOCK=256,num_warps=4)
    return result
