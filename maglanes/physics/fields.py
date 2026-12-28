"""Unfused planar tensors. A full rectangle uses the same free-boundary operator as a disk."""
import math

import torch

from .params import MU0


class Fields:
    """A binary support, with material and applied fields chosen per lane."""
    def __init__(self, p, demag, *, mask=None, fused=False):
        if fused:
            raise ValueError("use the CUDA pulse API for specialization")
        if mask is None:
            mask = torch.ones((p.NX,p.NY), dtype=torch.bool, device=p.device)
        if not p.derived or p.msat.dtype != torch.float32:
            raise ValueError("supply built FP32 SimParams")
        if not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool or (
                mask.shape != (p.NX, p.NY) or not mask.any()):
            raise ValueError("require one nonempty binary (NX, NY) magnetic mask")
        if (getattr(demag, "NX", None), getattr(demag, "NY", None)) != (p.NX, p.NY):
            raise ValueError("magnet requires a matching demagnetization grid")
        if p.frozenspins is not None:
            raise ValueError("frozen spins not supported by the planar adapter")
        if p.fixed_layer_position not in (-1., 1.):
            raise ValueError("expected top (+1) or bottom (-1) fixed layer")
        if not all(math.isfinite(c) and c > 0 for c in p.cellsize):
            raise ValueError("positive cell dimensions required")
        if not (torch.isfinite(p.aex) & (p.aex > 0) &
                torch.isfinite(p.msat) & (p.msat > 0)).all():
            raise ValueError("magnet requires finite positive exchange and saturation")
        self.p = p
        self.fused = False
        self.philox = None
        self.demag = demag
        if tuple(demag.cellsize) != tuple(p.cellsize):
            raise ValueError("inconsistent cell sizes")
        self.b_eff = torch.zeros((p.B,3,p.NX,p.NY), device=p.device, dtype=torch.float32)
        self.b_therm = torch.zeros_like(self.b_eff)
        self.pad_buf = self.b_eff.new_zeros((p.B,3,2*p.NX,2*p.NY))
        self.mpad = self.b_eff.new_zeros((p.B,3,p.NX+2,p.NY+2))
        self.active_mask = mask.to(self.b_eff.device).clone()[None, None]
        self._empty = ~self.active_mask
        self.volume_m3 = int(mask.sum().item()) * p.vol_cell
        # Ghost cells occur on *all* missing bonds, including the
        # staircase in the interior of the FFT grid.
        padded = torch.nn.functional.pad(self.active_mask, (1, 1, 1, 1))
        self._bonds = []
        for axis, pitch in enumerate(p.cellsize[:2]):
            h = p.aex.new_tensor(pitch)
            k = torch.where(p.dind == 0, p.aex * (2 / pitch**2), 2*p.aex / h.square())
            d = p.dind / h
            q = h * (0.5*p.dind / p.aex)
            for side in (-1, 1):
                slices = [slice(1, -1), slice(1, -1)]
                slices[axis] = slice(0, -2) if side == -1 else slice(2, None)
                index = (slice(None), slice(None), *slices)
                self._bonds.append((axis, index, padded[index], k, side*d, side*q))

    def add_exchange_dmi(self, m, B_eff):
        """Accumulate exchange plus interfacial DMI on occupied cells only."""
        self.mpad[:, :, 1:-1, 1:-1].copy_(m)
        total = torch.zeros_like(m)
        mz = m[:, 2:3]
        for axis, index, present, k, signed_d, signed_q in self._bonds:
            # Extrapolate along the outward normal without normalizing the
            # ghost. With D=0 the missing neighbour equals the central spin.
            in_plane = slice(axis, axis + 1)
            ghost = m.clone()
            ghost[:, in_plane].addcmul_(signed_q, mz, value=-1)
            ghost[:, 2:3].addcmul_(signed_q, m[:, in_plane])
            nb = torch.where(present, self.mpad[index], ghost)
            total.addcmul_(k, nb - m)
            total[:, in_plane].addcmul_(signed_d, nb[:, 2:3])
            total[:, 2:3].addcmul_(signed_d, nb[:, in_plane], value=-1)
        total.masked_fill_(self._empty, 0.)
        B_eff.addcmul_(total, self.p.inv_msat)

    def effective_field(self, m):
        # Removing only the applied current outside the disk would leave
        # fictitious demagnetizing sources and exchange bonds.
        src = m.masked_fill(self._empty, 0.)
        self.b_therm.masked_fill_(self._empty, 0.)
        self.demag.apply(src, self.p.msat * MU0, self.pad_buf, self.b_eff)
        self.add_exchange_dmi(src, self.b_eff)
        self.add_anisotropy(src, self.b_eff)
        self.b_eff.add_(self.p.b_ext).add_(self.b_therm)
        # Return the field acting on spins. The ambient stray field may be
        # nonzero, and can be inspected separately using demag.apply.
        return self.b_eff.masked_fill_(self._empty, 0.)


    def draw_thermal_noise(self, step, dt_si, force=False):
        if self.p.has_temp:
            raise ValueError("use HeunBatch with keyed streams, or supply a FieldReplay")
        self.b_therm.zero_()

    def add_anisotropy(self, m, field):
        p = self.p
        if p.has_aniso:
            projection = torch.sum(m*p.anisu, dim=1, keepdim=True)
            field.add_((2*p.ku1*p.inv_msat*projection +
                       4*p.ku2*p.inv_msat*projection.pow(3))*p.anisu)

    def add_slonczewski(self, m, torque):
        p = self.p
        polarization = p.fixed_p.expand_as(m)
        pxm = torch.linalg.cross(polarization, m, dim=1)
        prefactor = p.hbar_qe*(p.j_amp*p.j_mask)/(p.sot_thickness*p.msat)
        projected = torch.sum(polarization*m, dim=1, keepdim=True)
        efficiency = p.pol*p.lambda2 / (1+p.lambda2 + (p.lambda2-1)*projected)
        a, b = prefactor*efficiency, prefactor*p.eps_prime
        parallel = p.gilb_stt*(a + p.alpha*b)
        transverse = p.gilb_stt*(b - p.alpha*a)
        torque.add_(parallel*torch.linalg.cross(m, pxm, dim=1) + transverse*pxm)

    def torque(self, m, out):
        precession = torch.linalg.cross(m, self.effective_field(m), dim=1)
        damping = self.p.alpha*torch.linalg.cross(m, precession, dim=1)
        torch.add(precession, damping, out=out)
        out.mul_(self.p.gilb)
        if self.p.has_j:
            self.add_slonczewski(m, out)
        return out.masked_fill_(self._empty, 0.)
