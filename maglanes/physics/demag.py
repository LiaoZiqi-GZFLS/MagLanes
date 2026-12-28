"""Open-boundary magnetostatics for a single layer of rectangular cells.

For a unit magnetization along axis k the only charges are on the two
faces normal to k. Integrate r / (4 pi |r|^3) against the *distribution
of separations*, using product midpoint quadrature. Repeated separations
in the two tangential directions are collapsed into integer weights.
See BACKEND.md for the discretization and independent checks.
"""
import math
import numpy as np
import torch

_PLANES = ("xx", "xy", "yy", "zz")


def _separations(n, normal):
    """Offsets in cell widths, and signed weights with unit face area."""
    if normal:
        d = (np.arange(n, dtype=np.float64) + .5) / n
        return np.r_[-d, d], np.repeat([1. / n, -1. / n], n)
    # Observation spacing 1/n, face spacing 1/(2*n). This discrete
    # correlation counts how many midpoint pairs have a given offset.
    observation = np.zeros(2*n-1)
    observation[::2] = 1.
    count = np.convolve(observation, np.ones(2*n))
    d = (np.arange(count.size) - (count.size-1)/2) / (2*n)
    return d, count / (2*n*n)


def _quadrature(counts, pitch, normal):
    axes = [_separations(n, k == normal) for k,n in enumerate(counts)]
    points = np.meshgrid(*(axis[0]*pitch[k] for k,axis in enumerate(axes)), indexing="ij")
    weights = np.einsum("i,j,k->ijk", *(axis[1] for axis in axes))
    area = math.prod(pitch) / pitch[normal]
    return [x.ravel() for x in points], weights.ravel() * (area/(4*math.pi))


def _quadrant(nx, ny, cell, accuracy):
    x,y = np.indices((nx,ny), dtype=np.int64).reshape(2,-1)
    # Separation of the cell surfaces. Coincident/touching cells share the
    # finest rule. Counts are numbers of volume midpoints per axis.
    gap = np.hypot(np.maximum(x-1, 0)*cell[0], np.maximum(y-1, 0)*cell[1])
    spacing = np.where(gap > 0., gap, min(cell)) / accuracy
    levels = np.maximum(1., np.floor(np.asarray(cell) / spacing[:,None] + .5))
    if levels.max() > 128:
        raise ValueError("aspect ratio or quadrature resolution exceeds the supported range")
    shapes, membership = np.unique(levels.astype(np.int64), axis=0, return_inverse=True)
    pitch = np.array(cell)/min(cell)
    values = np.empty((4, nx*ny), dtype=np.float64)
    for group,shape in enumerate(shapes):
        count = tuple(map(int, shape))
        if math.prod(count)*32 > 4_000_000:
            raise ValueError("quadrature would exceed the per-cell workspace limit")
        rows = np.flatnonzero(membership.ravel()==group)
        for axis,output in enumerate((0,2,3)):
            (a,b,c), w = _quadrature(count,pitch,axis)
            length = max(1, 524288//w.size)
            for offset in range(0,len(rows),length):
                s = rows[offset:offset+length]
                dx = x[s,None]*pitch[0] + a
                dy = y[s,None]*pitch[1] + b
                r2 = dx*dx + dy*dy + c*c
                factor = w / (r2 * np.sqrt(r2))
                values[output,s] = np.sum((dx,dy,c)[axis]*factor, axis=1)
                if axis == 0:
                    values[1,s] = np.sum(dy*factor, axis=1)
    values[1,(x==0)|(y==0)] = 0.
    if not np.isfinite(values).all():
        raise FloatingPointError("invalid dipolar kernel")
    return values.astype(np.float32).reshape(4,nx,ny)


def calc_demag_kernel_2d(nx, ny, cell, accuracy=6.0):
    """Four real planes. The padded Nyquist row and column stay empty."""
    if (type(nx) is not int or type(ny) is not int or min(nx,ny) < 1 or
            len(cell)!=3 or not all(math.isfinite(v) and v>0 for v in (*cell,accuracy))):
        raise ValueError("positive dimensions, finite cell widths and accuracy required")
    data = _quadrant(nx, ny, tuple(map(float, cell)), float(accuracy))
    # Reflection across either coordinate changes only the sign of Kxy.
    x, y = np.arange(1-nx,nx), np.arange(1-ny,ny)
    k = np.zeros((4,2*nx,2*ny), dtype=np.float32)
    q = data[:,np.abs(x)[:,None],np.abs(y)]
    q[1] *= np.sign(x[:,None]*y)
    k[:,x[:,None],y] = q
    return dict(zip(_PLANES,k))


class DemagFFT:
    """One spectrum per grid. The FFT always acts on space, never on lanes."""
    def __init__(self, nx, ny, cell, accuracy=6., device="cuda", *,
                 fused_mul=False, kernel_cache=None):
        if kernel_cache is not None:
            raise ValueError("disk kernel caches are not supported")
        self.NX,self.NY = nx,ny
        self.Sx,self.Sy = 2*nx,2*ny
        self.cellsize = tuple(cell)
        k = calc_demag_kernel_2d(nx, ny, cell, accuracy)
        self.spec = {key:torch.fft.rfft2(torch.from_numpy(v).to(device)) for key,v in k.items()}
        self.spec_stacked = torch.stack(tuple(self.spec.values())).contiguous()
        self.fused_mul = bool(fused_mul) and self.spec_stacked.is_cuda

    def _irfft_full(self, freq):
        b = freq.shape[0]
        field = torch.fft.irfft2(freq.flatten(0,1), s=(self.Sx,self.Sy))
        return field.view(b,3,self.Sx,self.Sy)

    def _mix(self, freq):
        if self.fused_mul:
            from .spectral import mix
            return mix(freq, self.spec_stacked)
        x,y,z = freq.unbind(1)
        xx,xy,yy,zz = self.spec_stacked.unbind(0)
        return torch.stack((xx*x+xy*y, xy*x+yy*y, zz*z),dim=1)

    def apply(self,m,mu0_msat,pad_buf,out):
        """Form the B field in tesla. Work buffers may be reused by callers."""
        if (m.ndim!=4 or m.shape[1:]!=(3,self.NX,self.NY) or m.shape!=out.shape or
                pad_buf.shape!=(len(m),3,self.Sx,self.Sy) or
                any(x.dtype!=torch.float32 for x in (m,pad_buf,out))):
            raise ValueError("expected FP32 [batch,3,nx,ny], and twice-padded workspace")
        # Scratch memory can have been recycled by PyTorch between calls.
        pad_buf.zero_()
        pad_buf[:,:,:self.NX,:self.NY].copy_(m*mu0_msat)
        freq = torch.fft.rfft2(pad_buf,dim=(-2,-1))
        field = self._irfft_full(self._mix(freq))
        return out.copy_(field[:,:,:self.NX,:self.NY])
