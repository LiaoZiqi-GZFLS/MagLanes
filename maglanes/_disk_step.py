"""CUDA-only Heun stages for the disk and local-injection film protocols."""
import triton
import triton.language as tl

from .physics.philox_triton import _philox_core


@triton.jit
def _draw(step, key0, key1, scale, CELLS: tl.constexpr, TOTAL: tl.constexpr,
          FOLD: tl.constexpr, BLOCK: tl.constexpr):
    # The coarser mesh in time consumes the same substep coordinates.
    x = tl.full((BLOCK,), 0., tl.float32)
    y = tl.full((BLOCK,), 0., tl.float32)
    z = tl.full((BLOCK,), 0., tl.float32)
    for sub in range(FOLD):
        _, _, _, a, b, c = _philox_core(step+sub, key0, key1, CELLS, TOTAL, BLOCK)
        x += a
        y += b
        z += c
    return x*scale, y*scale, z*scale


@triton.jit
def _cross(x, y, z, a, b, c):
    return y*c-z*b, z*a-x*c, x*b-y*a


@triton.jit
def _normalize(x, y, z):
    mag = tl.sqrt_rn(tl.fma(z, z, tl.fma(x, x, y*y)))
    # A singular active spin produces a nonfinite value. Never replace it
    # with an invented direction. All subsequent accepted states are checked.
    inv = tl.div_rn(tl.full(x.shape, 1., tl.float32), mag)
    return x*inv, y*inv, z*inv


@triton.jit
def _correct(a, u, v, half):
    return a + tl.fma(v, half, -half*u)


@triton.jit
def _disk_stage(X, Y, Pad, H, Params, Valid, Noise, U, Clock, K0, K1, Debug, Aperture,
                N: tl.constexpr, B: tl.constexpr, SECOND: tl.constexpr, FOLD: tl.constexpr,
                TRACE: tl.constexpr, FILM: tl.constexpr, BLOCK: tl.constexpr):
    # The supported grid areas are integer multiples of BLOCK.
    C: tl.constexpr = N*N
    lane = tl.program_id(0) // (C//BLOCK)
    site = tl.program_id(0) % (C//BLOCK) * BLOCK + tl.arange(0, BLOCK)
    i = lane*(3*C) + site
    h = lane*(12*C) + (site//N)*(2*N) + site%N
    active = tl.load(Valid+site).to(tl.int1)
    x = tl.load(X+i)
    y = tl.load(X+C+i)
    z = tl.load(X+2*C+i)
    p = Params+lane
    k = tl.load(p)
    d = tl.load(p+B)
    q = tl.load(p+2*B)
    inv_ms = tl.load(p+3*B)
    ani = tl.load(p+4*B)
    alpha = tl.load(p+5*B)
    gilb = tl.load(p+6*B)
    fac1 = tl.load(p+7*B)
    fac2 = tl.load(p+8*B)
    dtg = tl.load(p+9*B)
    mu_ms = tl.load(p+10*B)

    if SECOND or FOLD == 0:
        bx = tl.load(Noise+i)
        by = tl.load(Noise+C+i)
        bz = tl.load(Noise+2*C+i)
    else:
        bx, by, bz = _draw(Clock, K0, K1, tl.load(p+11*B), C, B*C, FOLD, BLOCK)
        tl.store(Noise+i, tl.where(active, bx, 0.))
        tl.store(Noise+C+i, tl.where(active, by, 0.))
        tl.store(Noise+2*C+i, tl.where(active, bz, 0.))

    ex = tl.full((BLOCK,), 0., tl.float32)
    ey = tl.full((BLOCK,), 0., tl.float32)
    ez = tl.full((BLOCK,), 0., tl.float32)
    for axis in tl.static_range(2):
        for side in tl.static_range(-1, 2, 2):
            if axis == 0:
                offset = side*N
                coord = site//N
            else:
                offset = side
                coord = site%N
            in_box = (coord+side >= 0) & (coord+side < N)
            present = tl.load(Valid+site+offset, mask=in_box, other=0).to(tl.int1)
            a = tl.load(X+i+offset, mask=present, other=0.)
            b = tl.load(X+C+i+offset, mask=present, other=0.)
            c = tl.load(X+2*C+i+offset, mask=present, other=0.)
            if axis == 0:
                a = tl.where(present, a, tl.fma(-side*q, z, x))
                b = tl.where(present, b, y)
                c = tl.where(present, c, tl.fma(side*q, x, z))
            else:
                a = tl.where(present, a, x)
                b = tl.where(present, b, tl.fma(-side*q, z, y))
                c = tl.where(present, c, tl.fma(side*q, y, z))
            ex = tl.fma(k, a-x, ex)
            ey = tl.fma(k, b-y, ey)
            ez = tl.fma(k, c-z, ez)
            if axis == 0:
                ex = tl.fma(side*d, c, ex)
                ez = tl.fma(-side*d, a, ez)
            else:
                ey = tl.fma(side*d, c, ey)
                ez = tl.fma(-side*d, b, ez)
    hx = tl.fma(ex, inv_ms, tl.load(H+h)) + bx
    hy = tl.fma(ey, inv_ms, tl.load(H+4*C+h)) + by
    hz = tl.fma(ez, inv_ms, tl.load(H+8*C+h)) + ani*z
    if FILM:
        hz += 0.008
    hz += bz
    cx, cy, cz = _cross(x, y, z, hx, hy, hz)
    ax, ay, az = _cross(x, y, z, cx, cy, cz)
    # Slonczewski term f1*m x (p x m) + f2*(p x m). The predictor
    # does not in general have unit norm, so retain its full length.
    if FILM:
        inject = tl.load(Aperture+site).to(tl.int1)
        tx = (cx + alpha*ax)*gilb + tl.where(inject, fac1*(-y*x)+fac2*z, 0.)
        ty = (cy + alpha*ay)*gilb + tl.where(inject, fac1*(x*x+z*z), 0.)
        tz = (cz + alpha*az)*gilb + tl.where(inject, fac1*(-y*z)-fac2*x, 0.)
    else:
        tx = (cx + alpha*ax)*gilb + (fac1*(-z*x) - fac2*y)
        ty = (cy + alpha*ay)*gilb + (fac1*(-z*y) + fac2*x)
        tz = (cz + alpha*az)*gilb + fac1*(x*x+y*y)
    if TRACE:
        tl.store(Debug+i, tl.where(active, hx, 0.))
        tl.store(Debug+C+i, tl.where(active, hy, 0.))
        tl.store(Debug+2*C+i, tl.where(active, hz, 0.))
    if SECOND:
        a1 = _correct(x, tl.load(U+i), tx, dtg*.5)
        b1 = _correct(y, tl.load(U+C+i), ty, dtg*.5)
        c1 = _correct(z, tl.load(U+2*C+i), tz, dtg*.5)
        a2, b2, c2 = _normalize(a1, b1, tl.where(active, c1, 1.))
    else:
        tl.store(U+i, tl.where(active, tx, 0.))
        tl.store(U+C+i, tl.where(active, ty, 0.))
        tl.store(U+2*C+i, tl.where(active, tz, 0.))
        a2 = x + dtg*tx
        b2 = y + dtg*ty
        c2 = z + dtg*tz
    xx = tl.where(active, a2, 0.)
    yy = tl.where(active, b2, 0.)
    zz = tl.where(active, c2, 0.)
    tl.store(Y+i, xx)
    tl.store(Y+C+i, yy)
    tl.store(Y+2*C+i, zz)
    tl.store(Pad+h, xx*mu_ms)
    tl.store(Pad+4*C+h, yy*mu_ms)
    tl.store(Pad+8*C+h, zz*mu_ms)
