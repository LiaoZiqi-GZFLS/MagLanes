"""Prescribed FP32 thermal fields (tesla). No global RNG or DLL loading."""
import math
import torch

from .update import check_state, stock_heun_


def stock_sigma(*, dt_s, cell_m, alpha, temperature_K, ms_A_m):
    """Uniform MuMax3 scale in tesla, with the stock FP32 rounding order."""
    import numpy as np
    positive = (dt_s, *cell_m, ms_A_m)
    if (len(cell_m) != 3 or any(isinstance(x, bool) or not math.isfinite(x)
            for x in (*positive, alpha, temperature_K)) or min(positive) <= 0
            or min(alpha, temperature_K) < 0):
        raise ValueError("invalid thermal parameters")
    f = np.float32
    k = f(2 * 1.380650424e-23 / (1.7595e11 * math.prod(cell_m) * dt_s))
    sigma = np.sqrt(k * f(alpha) * f(temperature_K) * (f(1) / f(ms_A_m)))
    if not math.isfinite(sigma):
        raise ValueError("non-finite thermal scale")
    return float(sigma)


def verify_probe(actual, expected, *, label="thermal field"):
    """Compare full FP32 tensors, including vacuum. Call before masking."""
    if (actual.shape != expected.shape or actual.dtype != torch.float32
            or expected.dtype != torch.float32 or actual.device != expected.device):
        raise ValueError(f"{label}: expected identical FP32 layouts")
    if not torch.isfinite(expected).all() or not torch.equal(actual, expected):
        raise ValueError(f"{label}: values differ or are non-finite")


class FieldReplay:
    """One fixed step size per batch. Supply all three field planes per step.

    index is the zero-based input index, ids are immutable trajectory labels.
    This drives the stock-order update without advancing any Philox counter.
    """
    def __init__(self, fields, ids, dt_as, *, start=0):
        ids = tuple(ids)
        b = fields.b_therm
        if (not ids or not all(isinstance(i, str) and i for i in ids)
                or len(set(ids)) != len(ids) or len(ids) != b.shape[0]):
            raise ValueError("one unique nonempty string id required per row")
        if type(start) is not int or start < 0 or type(dt_as) is not int or dt_as <= 0:
            raise ValueError("expected nonnegative start and positive integer dt_as")
        if b.dtype != torch.float32 or b.ndim != 4 or b.shape[1] != 3:
            raise ValueError("expected FP32 [batch,3,nx,ny] backend")
        if getattr(fields, "philox", None) is not None:
            raise ValueError("supply fields with no bound RNG")
        self.fields = fields
        self.ids = ids
        self.index = start
        self.dt_as = dt_as
        self._dirty = False
        self._dtg = b.new_full((len(ids), 1, 1, 1), dt_as / 1000 * 1e-15 * 1.7595e11)
        self._u = torch.empty_like(b)
        self._v = torch.empty_like(b)

    @torch.no_grad()
    def step(self, m, field_T, *, index, ids):
        """Checked in-place update. On interrupted integration discard this object."""
        if self._dirty:
            raise RuntimeError("interrupted update, restore the last accepted state")
        if type(index) is not int or index != self.index or tuple(ids) != self.ids:
            raise ValueError("field index or row order mismatch")
        check_state(m, self.fields)
        b = self.fields.b_therm
        if (field_T.shape != b.shape or field_T.dtype != b.dtype or field_T.device != b.device
                or not torch.isfinite(field_T).all()):
            raise ValueError("expected finite FP32 field in tesla with state layout")
        if len({t.untyped_storage().data_ptr() for t in (field_T, m, b)}) != 3:
            raise ValueError("state, input field and backend scratch must not alias")
        self._dirty = True
        self._apply(m, field_T, True)
        self.index += 1
        self._dirty = False
        return m

    def _apply(self, m, field_T, validate):
        b = self.fields.b_therm
        b.copy_(field_T)
        mask = getattr(self.fields, "active_mask", None)
        if mask is not None:
            b.masked_fill_(~mask, 0)
        return stock_heun_(m, self.fields, self._u, self._v, self._dtg, validate=validate)

    @torch.no_grad()
    def graph_step_(self, m, field_T):
        """Unchecked graph primitive. Caller owns offsets, validation and state.

        Does not advance self.index. Do not mix with step on the same replay.
        """
        return self._apply(m, field_T, False)
