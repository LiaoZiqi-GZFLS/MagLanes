"""Triton Philox4x32-10 thermal draw for the fused Heun stage.

Adapted from mumax3-opt b198c0c, batchsolver/philox_triton.py.
Copyright (c) 2026 Ziqi Liao (LiaoZiqi-GZFLS), MIT. See LICENSE.mumax3-opt.
"""
from __future__ import annotations

import triton
import triton.language as tl

_M0 = tl.constexpr(0xD2511F53)
_M1 = tl.constexpr(0xCD9E8D57)
_W0 = tl.constexpr(0x9E3779B9)
_W1 = tl.constexpr(0xBB67AE85)
_MASK = tl.constexpr(0xFFFFFFFF)

_TWO_PI = tl.constexpr(6.283185307179586)   # torch 侧 python float 标量（f32 转换）
_INV24 = tl.constexpr(1.0 / (1 << 24))      # 2^-24，fp32 精确


@triton.jit
def _mulhilo_u32(a, b: tl.constexpr):
    """Split a complete 32 by 32 bit product into high and low words."""
    a64 = a.to(tl.uint64)
    prod = a64 * b
    lo = (prod & _MASK).to(tl.uint32)
    hi = ((prod >> 32) & _MASK).to(tl.uint32)
    return hi, lo


@triton.jit
def _philox_core(step_ptr, k0_ptr, k1_ptr, NCELL, NTOT,
                 BLOCK: tl.constexpr):
    """Three independent normal coordinates per cell from two Box-Muller pairs."""
    pid = tl.program_id(0)
    e = pid * BLOCK + tl.arange(0, BLOCK)
    mask = e < NTOT
    b = (e // NCELL).to(tl.int64)
    cell = (e - b * NCELL).to(tl.uint32)               # 0 .. NCELL-1 (< 2^32)

    step = tl.load(step_ptr)                            # int64 标量
    c0 = tl.zeros([BLOCK], tl.uint32) + (step & _MASK).to(tl.uint32)
    c1 = tl.zeros([BLOCK], tl.uint32) \
        + ((step >> 32) & _MASK).to(tl.uint32)
    c2 = cell                                           # cell_lo
    c3 = tl.zeros_like(cell)                            # cell_hi（NCELL < 2^32 恒 0）
    k0 = (tl.load(k0_ptr + b, mask=mask, other=0) & _MASK).to(tl.uint32)
    k1 = (tl.load(k1_ptr + b, mask=mask, other=0) & _MASK).to(tl.uint32)

    for _ in range(10):                                 # Philox4x32-10
        hi0, lo0 = _mulhilo_u32(c0, _M0)
        hi1, lo1 = _mulhilo_u32(c2, _M1)
        c0, c1, c2, c3 = (hi1 ^ c1 ^ k0), lo1, (hi0 ^ c3 ^ k1), lo0
        k0 = k0 + _W0                                   # uint32 自然回绕
        k1 = k1 + _W1

    # Top 24 bits give [0,1). Clamp the two logarithm inputs away from zero.
    u1 = tl.maximum((c0 >> 8).to(tl.float32) * _INV24, 1e-12)
    u2 = (c1 >> 8).to(tl.float32) * _INV24
    u3 = tl.maximum((c2 >> 8).to(tl.float32) * _INV24, 1e-12)
    u4 = (c3 >> 8).to(tl.float32) * _INV24

    r1 = tl.sqrt_rn(-2.0 * tl.log(u1))          # sqrt_rn：与 torch 的 IEEE 精确 sqrt 逐位一致
    r2 = tl.sqrt_rn(-2.0 * tl.log(u3))
    n0 = r1 * tl.cos(_TWO_PI * u2)
    n1 = r1 * tl.sin(_TWO_PI * u2)
    n2 = r2 * tl.cos(_TWO_PI * u4)

    # (B,3,NX,NY) contiguous：c 分量平面 stride NCELL，地址 = b·3N + c·N + cell
    base = b * 3 * NCELL + (e - b * NCELL)
    return b, base, mask, n0, n1, n2
