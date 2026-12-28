"""Optional cuRAND plane source. Requires an explicit path and CUDA device."""
from contextlib import contextmanager
import ctypes as ct
import hashlib
import os
from pathlib import Path

import torch


class CurandPlanes:
    """Uniform-grid FP32 normals in stock [step,component,y,x] order.

    The default uses a separate call per component. Packed generation is
    enabled only for a tested chunk length on the current device.
    """
    def __init__(self, library, nx, ny):
        if any(type(n) is not int or n <= 0 for n in (nx, ny)) or (nx*ny) % 2:
            raise ValueError("each plane must have a positive even element count")
        path = Path(library)
        if not path.is_absolute() or not path.is_file():
            raise ValueError("supply an absolute path to the cuRAND library")
        path = path.resolve()
        lib = (ct.WinDLL if os.name == "nt" else ct.CDLL)(str(path))
        if os.name == "nt":
            buf = ct.create_unicode_buffer(32768)
            n = ct.windll.kernel32.GetModuleFileNameW(ct.c_void_p(lib._handle), buf, len(buf))
            if not (0 < n < len(buf) and path.samefile(buf.value)):
                raise RuntimeError("loaded a different cuRAND library")
        self._lib = lib
        self.device = torch.cuda.current_device()
        self.nx, self.ny = nx, ny
        self._packed = set()
        ptr = ct.c_void_p

        def bind(name, *args):
            fn = getattr(lib, "curand" + name)
            fn.argtypes, fn.restype = args, ct.c_int

            def call(*values):
                status = fn(*values)
                if status:
                    raise RuntimeError(f"cuRAND {name} failed with status {status}")
            return call

        version = ct.c_int()
        bind("GetVersion", ct.POINTER(ct.c_int))(ct.byref(version))
        self.version = version.value
        self.sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        self._create = bind("CreateGenerator", ct.POINTER(ptr), ct.c_int)
        self._seed = bind("SetPseudoRandomGeneratorSeed", ptr, ct.c_ulonglong)
        self._stream = bind("SetStream", ptr, ptr)
        self._normal = bind("GenerateNormal", ptr, ptr, ct.c_size_t, ct.c_float, ct.c_float)
        self._destroy = bind("DestroyGenerator", ptr)

    @contextmanager
    def generator(self, seed, *, packed=False):
        """Yield a callable that fills a contiguous (steps,3,ny,nx) tensor."""
        if type(seed) is not int or not 0 <= seed < 2**63:
            raise ValueError("expected a nonnegative signed 64-bit seed")
        if torch.cuda.current_device() != self.device:
            raise ValueError("wrong CUDA device")
        stream = torch.cuda.current_stream()
        gen = ct.c_void_p()
        self._create(ct.byref(gen), 100)  # CURAND_RNG_PSEUDO_DEFAULT
        live = True

        def fill(out):
            if (not live or torch.cuda.current_stream() != stream or out.device != stream.device
                    or out.dtype != torch.float32 or not out.is_contiguous() or out.ndim != 4
                    or out.shape[1:] != (3, self.ny, self.nx) or not len(out)):
                raise ValueError("closed generator, wrong stream or invalid cuRAND output")
            if packed:
                if len(out) not in self._packed:
                    raise ValueError("call check_chunk on this size before packing")
                self._normal(gen, out.data_ptr(), out.numel(), 0., 1.)
            else:
                for plane in out.flatten(0, 1):
                    self._normal(gen, plane.data_ptr(), plane.numel(), 0., 1.)
        try:
            self._stream(gen, stream.cuda_stream)
            self._seed(gen, seed)
            yield fill
        finally:
            live = False
            stream.synchronize()
            self._destroy(gen)

    def check_chunk(self, seed, steps, *, blocks=2):
        """Test packed calls against three calls per step at consecutive offsets.

        Verification uses fresh throwaway generators. Also check external
        solver probes for every new protocol, seed set, version and platform.
        """
        if type(steps) is not int or type(blocks) is not int or steps < 1 or blocks < 2:
            raise ValueError("positive chunk size and at least two blocks required")
        a = torch.empty((steps, 3, self.ny, self.nx), device="cuda", dtype=torch.float32)
        b = torch.empty_like(a)
        self._packed.add(steps)
        try:
            with self.generator(seed) as direct, self.generator(seed, packed=True) as fast:
                for _ in range(blocks):
                    direct(a)
                    fast(b)
                    if not torch.equal(a, b):
                        raise RuntimeError("packed stream differs, use separate planes")
        except BaseException:
            self._packed.discard(steps)
            raise
        return steps * blocks * 3 * self.nx * self.ny
