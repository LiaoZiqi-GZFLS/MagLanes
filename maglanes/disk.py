"""Cell-centred single-layer magnetic disks with binary occupancy.

The magnetic support, the applied current density and the readout region
are distinct. This adapter implements free interfacial-DMI boundaries with
the MuMax3 convention (OpenBC=false), no PBC and no partial cells.
"""
import math

import torch
from .physics.fields import Fields


def disk_mask(nx, ny, cellsize, diameter_m, *, device="cpu"):
    """Return the (NX, NY) magnetic support, including centres on the circle."""
    if any(type(n) is not int or n <= 0 for n in (nx, ny)):
        raise ValueError("positive integer disk dimensions required")
    if (not isinstance(cellsize, (tuple, list)) or len(cellsize) != 3 or
            any(isinstance(v, bool) or not isinstance(v, (int, float))
                or not math.isfinite(v) or v <= 0 for v in (*cellsize, diameter_m))):
        raise ValueError("disk diameter and three cell dimensions must be finite and positive")
    dx, dy, _ = cellsize
    if diameter_m > math.nextafter(min(nx*dx, ny*dy), math.inf):
        raise ValueError("disk exceeds the simulation box")
    x = (torch.arange(nx, dtype=torch.float64) - (nx-1)/2) * dx / diameter_m
    y = (torch.arange(ny, dtype=torch.float64) - (ny-1)/2) * dy / diameter_m
    mask = x[:, None].square() + y[None, :].square() <= 0.25
    if not mask.any():
        raise ValueError("disk contains no cell centres")
    return mask.to(device)


class DiskFields(Fields):
    """Unfused Fields adapter for a shared binary support and per-row materials.

    Supply a matching open-boundary demagnetization operator and built
    SimParams. Magnetization is zero off the support, including in the
    predictor. Each occupied cell has its full mesh volume. Keep the same
    Philox coordinates on the entire grid even for cells in vacuum.
    """
    def __init__(self, p, demag, mask):
        if mask is None:
            raise ValueError("explicit disk mask required")
        super().__init__(p, demag, mask=mask)
