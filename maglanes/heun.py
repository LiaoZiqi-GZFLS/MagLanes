"""Reference integrator for the packaged planar physics backend.

Each active row has its own stage key and next local step. Rebuild the batch
with a new row order at an accepted step. This path is deliberately unfused.
"""
import math
import torch

from .plan import validate
from .update import check_state, stock_heun_


def _check_fields(p):
    """Backend-specific restrictions for the homogeneous film adapter."""
    d = p.derived
    if not all(math.isfinite(c) and c > 0 for c in p.cellsize):
        raise ValueError("positive cell dimensions required")
    # The pinned boundary stencil evaluates D/(2A) even when D=0.
    if not (d["aex"] > 0).all():
        raise ValueError("this backend requires positive exchange A")
    checks = [torch.isfinite(v).all() for v in d.values() if isinstance(v, torch.Tensor)]
    if not torch.stack(checks).all():
        raise ValueError("non-finite backend coefficient")
    if not ((d["temp"] >= 0) & (d["alpha"] >= 0) & (d["msat"] > 0)).all():
        raise ValueError("invalid film temperature, damping or saturation")
    active = d["j_amp"] != 0
    polarized = d["fixed_p"].norm(dim=1, keepdim=True).sub(1).abs() <= 2e-6
    if (active & (~polarized | (d["sot_thickness"] == 0) | (d["sot_lambda"] <= 0))).any():
        raise ValueError("nonzero current requires a polarizer, thickness and positive lambda")


class HeunBatch:
    """Advance a fixed active set. Supply an already normalized FP32 state.

    fields.p, state and completed follow the given job order. Rebuild all
    three in the same order after a schedule change. No default-generator
    mode, graph capture or implicit normalization of restored states.
    """

    def __init__(self, fields, jobs, study, *, completed=None, update_rule="stock"):
        from .physics.params import GAMMA_LL
        from .physics.philox import PhiloxNoise

        jobs = validate(jobs, study)
        if update_rule not in ("original", "stock"):
            raise ValueError("update_rule must be original or stock")
        self.update_rule = update_rule
        p = fields.p
        if p.B != len(jobs) or fields.fused or fields.philox is not None:
            raise ValueError("supply matching, fresh, unfused Fields without a prebound RNG")
        _check_fields(p)
        if completed is None:
            completed = (0,) * len(jobs)
        completed = tuple(completed)
        if len(completed) != len(jobs) or any(
                type(i) is not int or not 0 <= i < t.steps for i, t in zip(completed, jobs)):
            raise ValueError("expected one in-range next step for each active row")
        # Match the reference convention: scalar seconds per lane, then FP32
        # multiplication. Vectorized division changes a last bit on some GPUs.
        seconds = [t.dt_as / 1000 * 1e-15 for t in jobs]
        self._dtg = torch.tensor([s * GAMMA_LL for s in seconds], device=p.device,
                                 dtype=torch.float32).view(-1, 1, 1, 1)
        self._sigma = torch.cat([torch.sqrt(p.thermal_c[i:i+1] / s)
                                 for i, s in enumerate(seconds)])
        if not (torch.isfinite(self._sigma).all()
                and torch.isfinite(self._dtg).all() and (self._dtg > 0).all()):
            raise ValueError("invalid thermal scaling or time step")
        self.jobs = jobs
        self.fields = fields
        self._start = completed
        self._rounds = 0
        self._dirty = False
        self._limit = min(t.steps - i for i, t in zip(completed, jobs))
        self.keys = tuple(t.key(study) for t in jobs)
        self._noise = []
        for key, offset in zip(self.keys, completed):
            rng = PhiloxNoise([key], p.NX, p.NY, device=p.device)
            rng.reset_step(offset)
            self._noise.append(rng)
        self._u = torch.empty_like(fields.b_therm)
        self._v = torch.empty_like(fields.b_therm)

    @property
    def completed(self):
        """Next zero-based step in each stage, in the current row order."""
        return tuple(i + self._rounds for i in self._start)

    @torch.no_grad()
    def step(self, m):
        """Advance in place. After a failed draw or torque discard this batch
        and its possibly changed state. Rebuild from a saved accepted step.
        """
        if self._dirty:
            raise RuntimeError("interrupted step, rebuild from saved state and counters")
        if self._rounds >= self._limit:
            raise ValueError("at least one stage has ended, repack active rows")
        noise = self.fields.b_therm
        if m.shape != noise.shape or m.dtype != noise.dtype or m.device != noise.device:
            raise ValueError("state layout does not match fields")
        if self._rounds == 0:
            check_state(m, self.fields)
        # Draw advances the backend counter before either torque completes.
        # Never retry on this object if a partial step raises an exception.
        self._dirty = True
        for row, rng in enumerate(self._noise):
            rng.draw(noise[row:row+1])
        noise.mul_(self._sigma)
        if hasattr(self.fields, "active_mask"):
            noise.masked_fill_(~self.fields.active_mask, 0)
        u, v, dtg = self._u, self._v, self._dtg
        if self.update_rule == "stock":
            stock_heun_(m, self.fields, u, v, dtg)
        else:
            self._original(m, u, v, dtg)
        self._rounds += 1
        self._dirty = False
        return m

    def _original(self, m, u, v, dtg):
        mask = getattr(self.fields, "active_mask", None)
        self.fields.torque(m, u)
        m.addcmul_(u, dtg)
        if mask is not None:
            m.masked_fill_(~mask, 0)
        self.fields.torque(m, v)
        m.addcmul_(v, dtg * 0.5)
        m.addcmul_(u, dtg * -0.5)
        if mask is not None:
            m.masked_fill_(~mask, 0)
        norm = m.norm(dim=1, keepdim=True)
        if mask is not None:
            norm.masked_fill_(~mask, 1)
        if not (torch.isfinite(norm) & (norm >= 1e-30)).all():
            raise FloatingPointError("invalid Heun result, restore the last accepted state")
        m.div_(norm)
