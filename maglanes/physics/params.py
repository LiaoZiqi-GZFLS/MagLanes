"""FP32 material coefficients for one homogeneous material per trajectory.

Adapted from mumax3-opt b198c0c, batchsolver/params.py.
Copyright (c) 2026 Ziqi Liao (LiaoZiqi-GZFLS), MIT. See LICENSE.mumax3-opt.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import torch

# --- 物理常数（mumax3-src/mag/constants.go 与 cuda/constants.h） ---
GAMMA_LL = 1.7595e11          # rad/(T·s)，engine/torque.go:25
MU0 = 4 * math.pi * 1e-7      # T·m/A
KB = 1.380650424e-23          # J/K
HBAR = 1.05457173e-34         # J·s（cuda/constants.h）
QE = 1.60217646e-19           # C


def _b1(v, B: int, device) -> torch.Tensor:
    """Scalar or (B,) to (B,1,1,1) FP32."""
    t = torch.as_tensor(v, dtype=torch.float32, device=device)
    if t.ndim == 0:
        t = t.expand(B).clone()
    return t.reshape(B, 1, 1, 1).contiguous()


def _b3(v, B: int, device) -> torch.Tensor:
    """(3,) or (B,3) to (B,3,1,1) FP32."""
    t = torch.as_tensor(v, dtype=torch.float32, device=device)
    if t.ndim == 1:
        t = t.unsqueeze(0).expand(B, 3).clone()
    return t.reshape(B, 3, 1, 1).contiguous()


@dataclass
class SimParams:
    """One uniform material per row. Scalar parameters can also be arrays of length B."""

    B: int
    NX: int
    NY: int
    cellsize: tuple[float, float, float]          # (cx, cy, cz) [m]

    msat: object = 5.8e5                          # A/m
    aex: object = 1.5e-11                         # J/m
    ku1: object = 0.0                             # J/m^3
    ku2: object = 0.0                             # J/m^3
    anisu: object = (0.0, 0.0, 1.0)               # 单轴各向异性轴（自动归一化）
    alpha: object = 0.3
    dind: object = 0.0                            # 界面 DMI [J/m^2]
    temp: object = 0.0                            # K
    b_ext: object = (0.0, 0.0, 0.0)               # Tesla

    # --- Slonczewski SOT（engine/torque.go + cuda/slonczewski2.cu） ---
    j_amp: object = 0.0                           # A/m^2（标量幅值，乘 j_mask）
    j_mask: Optional[torch.Tensor] = None         # (B,1,NX,NY) 或 (1,1,NX,NY)
    fixed_layer: object = (0.0, 0.0, 1.0)         # 固定层极化方向 p（自动归一化）
    pol: object = 1.0                             # 极化率
    sot_lambda: object = 1.0                      # Slonczewski Λ
    eps_prime: object = 0.0                       # 场状项 ε'
    free_layer_thickness: object = 0.0            # m；0 → 用网格 z 厚度（slonczewski2.cu:39-41）
    fixed_layer_position: float = 1.0             # +1 TOP / -1 BOTTOM（torque.go:138-141）

    frozenspins: Optional[torch.Tensor] = None    # (B,1,NX,NY) 1=冻结

    device: str = "cuda"

    # --- 派生量（build 时填充） ---
    derived: dict = field(default_factory=dict, init=False)

    def build(self) -> "SimParams":
        B, dev = self.B, self.device
        d = self.derived
        cx, cy, cz = self.cellsize
        d["cell"] = (cx, cy, cz)
        d["vol_cell"] = cx * cy * cz
        d["mesh_thickness"] = cz                    # Nz=1（2D 薄膜）

        d["msat"] = _b1(self.msat, B, dev)
        d["inv_msat"] = torch.where(
            d["msat"] == 0, torch.zeros_like(d["msat"]), 1.0 / d["msat"])  # amul.h: inv_Msat
        d["aex"] = _b1(self.aex, B, dev)
        d["ku1"] = _b1(self.ku1, B, dev)
        d["ku2"] = _b1(self.ku2, B, dev)
        d["alpha"] = _b1(self.alpha, B, dev)
        d["dind"] = _b1(self.dind, B, dev)
        d["temp"] = _b1(self.temp, B, dev)
        d["b_ext"] = _b3(self.b_ext, B, dev)

        u = _b3(self.anisu, B, dev)                 # cuda 里 normalized(vmul(...))
        d["anisu"] = u / u.norm(dim=1, keepdim=True).clamp_min(1e-30)

        # 交换系数：h_exch = (2A/c^2)·Σ(m_nb - m0) / Msat（exchange.cu / dmi.cu）
        d["cA_x"] = 2.0 * d["aex"] / (cx * cx)
        d["cA_y"] = 2.0 * d["aex"] / (cy * cy)
        # DMI 系数与 ghost 外推因子 q = c·0.5·D/A（dmi.cu:51-53,72-74,94-96,114-116）
        d["cD_x"] = d["dind"] / cx
        d["cD_y"] = d["dind"] / cy
        d["q_x"] = cx * 0.5 * d["dind"] / d["aex"]
        d["q_y"] = cy * 0.5 * d["dind"] / d["aex"]

        # LL 阻尼系数
        d["gilb"] = -1.0 / (1.0 + d["alpha"] ** 2)  # lltorque2.cu:20
        d["gilb_stt"] = 1.0 / (1.0 + d["alpha"] ** 2)

        # 热噪声幅度系数：std = sqrt(2·Kb·α·T/(γLL·V·dt·Msat))
        # （temperature.go:101 k2_VgammaDt，temperature2.cu:17 缩放）
        d["thermal_c"] = 2.0 * KB * d["alpha"] * d["temp"] * d["inv_msat"] / (
            GAMMA_LL * d["vol_cell"])               # 还需再 /sqrt(dt)，stepper 里做

        # SOT 派生（slonczewski2.cu）
        d["j_amp"] = _b1(self.j_amp, B, dev)
        if self.j_mask is None:
            d["j_mask"] = torch.ones(B, 1, self.NX, self.NY, device=dev)
        else:
            m = self.j_mask.to(device=dev, dtype=torch.float32)
            d["j_mask"] = m.expand(B, 1, self.NX, self.NY).contiguous()
        p = _b3(self.fixed_layer, B, dev)
        d["fixed_p"] = p / p.norm(dim=1, keepdim=True).clamp_min(1e-30)  # normalized()
        d["pol"] = _b1(self.pol, B, dev)
        d["sot_lambda"] = _b1(self.sot_lambda, B, dev)
        d["eps_prime"] = _b1(self.eps_prime, B, dev)
        th = _b1(self.free_layer_thickness, B, dev)
        th = torch.where(th == 0, torch.full_like(th, d["mesh_thickness"]), th)
        d["sot_thickness"] = th * float(self.fixed_layer_position)  # slonczewski2.cu:42
        d["lambda2"] = d["sot_lambda"] ** 2
        d["hbar_qe"] = HBAR / QE

        if self.frozenspins is not None:
            d["frozenspins"] = self.frozenspins.to(device=dev, dtype=torch.float32)
        # 固化为 Python bool：热循环里禁止 .any() 等 GPU→CPU 同步
        #（CUDA Graph 捕获期任何同步都会使捕获失效）
        d["has_temp"] = bool((d["temp"] > 0).any().item())
        d["has_j"] = bool((d["j_amp"] != 0).any().item())
        d["has_aniso"] = bool(((d["ku1"] != 0) | (d["ku2"] != 0)).any().item())
        # dataclass 字段会遮蔽派生张量：直接用张量覆盖同名属性
        for k, v in d.items():
            if hasattr(self, k):
                setattr(self, k, v)
        return self

    def __getattr__(self, name):
        # 便捷访问派生张量
        derived = self.__dict__.get("derived")
        if derived and name in derived:
            return derived[name]
        raise AttributeError(name)
