"""Torch Philox4x32-10 streams indexed by trajectory, step and cell.

Adapted from mumax3-opt b198c0c, batchsolver/philox.py.
Copyright (c) 2026 Ziqi Liao (LiaoZiqi-GZFLS), MIT. See LICENSE.mumax3-opt.
"""
from __future__ import annotations

import math

import torch

_M0 = 0xD2511F53
_M1 = 0xCD9E8D57
_W0 = 0x9E3779B9                      # key schedule 增量（golden ratio）
_W1 = 0xBB67AE85
_MASK = 0xFFFFFFFF


def _mulhilo_const(a: torch.Tensor, b: int):
    """uint32 a*b（b 为 Python 标量）→ (hi32, lo32)，16-bit limb int64 模拟。"""
    bh, bl = b >> 16, b & 0xFFFF
    ah, al = a >> 16, a & 0xFFFF
    p0 = al * bl
    t = al * bh + ah * bl                 # < 2^33
    lo_full = p0 + (t << 16)              # < 2^49，不溢出 int64
    lo = lo_full & _MASK
    hi = (ah * bh + (lo_full >> 32)) & _MASK
    return hi, lo


class PhiloxNoise:
    """One key per row. Cell coordinates and the step index select a draw."""

    def __init__(self, seeds, nx: int, ny: int, device: str = "cuda"):
        self.nx, self.ny = nx, ny
        B = len(seeds)
        self.B = B
        dev = device
        seeds_t = torch.as_tensor(list(seeds), dtype=torch.int64, device=dev)
        # 每轨迹 key（拆成两个 uint32），形状 (B,1) 便于对 cell 维广播
        self.k0 = (seeds_t & _MASK).reshape(B, 1)
        self.k1 = ((seeds_t >> 32) & _MASK).reshape(B, 1)
        # Internal [x,y] shape, with y fastest. OVF uses x fastest on disk.
        cell = torch.arange(nx * ny, dtype=torch.int64, device=dev)
        self.c2 = (cell & _MASK).reshape(1, -1)      # (1,N)
        self.c3 = ((cell >> 32) & _MASK).reshape(1, -1)
        # 步计数器：GPU 标量张量，graph 捕获内自增（replay 时递增）
        self.step_t = torch.zeros(1, dtype=torch.int64, device=dev)
        self._rounds = 10

    def reset_step(self, step: int = 0):
        self.step_t.fill_(step)

    @torch.no_grad()
    def draw(self, out: torch.Tensor):
        """生成标准正态噪声进 out（(B,3,NX,NY)），然后步计数器 +1。"""
        c0 = (self.step_t & _MASK)                   # (1,)
        c1 = ((self.step_t >> 32) & _MASK)
        c0 = c0.reshape(1, 1).expand(self.B, self.nx * self.ny)
        c1 = c1.reshape(1, 1).expand(self.B, self.nx * self.ny)
        c2 = self.c2.expand(self.B, -1)
        c3 = self.c3.expand(self.B, -1)
        k0, k1 = self.k0, self.k1

        for _ in range(self._rounds):
            hi0, lo0 = _mulhilo_const(c0, _M0)
            hi1, lo1 = _mulhilo_const(c2, _M1)
            c0, c1, c2, c3 = (hi1 ^ c1 ^ k0), lo1, (hi0 ^ c3 ^ k1), lo0
            k0 = (k0 + _W0) & _MASK
            k1 = (k1 + _W1) & _MASK

        # Top 24 bits, clamping only the inputs to log.
        inv = 1.0 / (1 << 24)
        u1 = ((c0 >> 8).float() * inv).clamp_min(1e-12)
        u2 = (c1 >> 8).float() * inv
        u3 = ((c2 >> 8).float() * inv).clamp_min(1e-12)
        u4 = (c3 >> 8).float() * inv

        # Box-Muller ×2，取 3 个分量
        r1 = torch.sqrt(-2.0 * torch.log(u1))
        r2 = torch.sqrt(-2.0 * torch.log(u3))
        n0 = r1 * torch.cos(2.0 * math.pi * u2)
        n1 = r1 * torch.sin(2.0 * math.pi * u2)
        n2 = r2 * torch.cos(2.0 * math.pi * u4)

        out[:, 0] = n0.reshape(self.B, self.nx, self.ny)
        out[:, 1] = n1.reshape(self.B, self.nx, self.ny)
        out[:, 2] = n2.reshape(self.B, self.nx, self.ny)
        self.step_t += 1
        return out
