"""FP32 Heun arithmetic for the MuMax3 comparison. No RNG or scheduler here."""
import torch


def check_state(m, fields):
    """Validate a full film or a unit magnetization on a binary support."""
    b = fields.b_therm
    if m.shape != b.shape or m.dtype != b.dtype or m.device != b.device:
        raise ValueError("state layout does not match fields")
    valid = m.norm(dim=1, keepdim=True).sub(1).abs() <= 2e-6
    mask = getattr(fields, "active_mask", None)
    if mask is not None:
        valid = torch.where(mask, valid, (m == 0).all(dim=1, keepdim=True))
    if not valid.all():
        raise ValueError("initial or resumed state must be finite and normalized, zero outside magnet")


@torch.no_grad()
def stock_heun_(m, fields, u, v, dtg, *, validate=True):
    """One reference-style update using the thermal field already in fields.

    dtg is a scalar or FP32 (B,1,1,1) dt * gamma. Both stages use the
    supplied field. Buffers u and v must be distinct work arrays.
    validate=False is for graph replay with external finite/norm tests.
    The order here matters: regrouping mathematically equal sums changes
    FP32 rounding at every step. No promise of bit-level MuMax3 identity.
    """
    mask = getattr(fields, "active_mask", None)
    fields.torque(m, u)
    m.add_(u * dtg)
    if mask is not None:
        m.masked_fill_(~mask, 0)
    fields.torque(m, v)
    half = dtg * 0.5
    correction = u * (-half)
    if isinstance(half, torch.Tensor):
        correction.addcmul_(v, half)
    else:
        correction.add_(v, alpha=half)
    m.add_(correction)
    if mask is not None:
        m.masked_fill_(~mask, 0)
    x, y, z = m.unbind(1)
    norm = torch.addcmul(y * y, x, x).addcmul_(z, z).sqrt_()
    if mask is not None:
        norm.masked_fill_(~mask[:, 0], 1)
    if validate and not (torch.isfinite(norm) & (norm >= 1e-30)).all():
        raise FloatingPointError("invalid Heun result, restore the last accepted state")
    m.mul_(norm.clamp_min_(1e-30).reciprocal_().unsqueeze(1))
    return m
