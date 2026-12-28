"""Specialized fixed-material square-film and 20 nm disk pulse integrators.

One CUDA graph covers an integer number of same-sized steps. Stage keys
and offsets are explicit. The clock counts the finest thermal intervals.
For heterogeneous loads, bucket by grid, dt, fine dt and stage length.
"""
import math
import torch
from .physics import SimParams, DemagFFT
from .physics.params import GAMMA_LL, MU0
from .physics.spectral import _specmul_kernel

from .disk import disk_mask
from ._disk_step import _disk_stage
from .common import stock_sigma


def disk_params(n, d_mJ, current, temperature=300.):
    """Fixed 20 nm disk, D in mJ/m² and signed current density in A/m²."""
    if type(n) is not int or n not in (16, 32) or len(d_mJ)!=len(current) or not len(current):
        raise ValueError("expected a 16 or 32 disk with matching nonempty inputs")
    if any(not math.isfinite(x) or abs(x)>10 for x in d_mJ) or any(
            not math.isfinite(x) or abs(x)>1e13 for x in current):
        raise ValueError("invalid DMI or current density")
    return SimParams(B=len(current), NX=n, NY=n, cellsize=(20e-9/n,20e-9/n,1e-9),
        device='cuda', msat=1.1e6, aex=13e-12, ku1=1.12e6, alpha=.01, temp=temperature,
        dind=[d*1e-3 for d in d_mJ], j_amp=current, pol=.44, fixed_layer=(0.,0.,1.),
        free_layer_thickness=1e-9, fixed_layer_position=1., sot_lambda=1., eps_prime=0.).build()


def film_params(n, d_mJ, current, aperture, temperature=300., *, device='cuda'):
    """Fixed +y polarizer, interfacial DMI and local Slonczewski current."""
    if (n not in (64,128,256) or len(current)!=len(d_mJ) or not len(current)
            or any(not math.isfinite(x) or abs(x)>10 for x in d_mJ)
            or any(not math.isfinite(x) or abs(x)>1e13 for x in current)):
        raise ValueError("unsupported film parameters")
    return SimParams(B=len(current), NX=n, NY=n, cellsize=(2e-9,2e-9,1e-9),
        device=device, msat=580e3, aex=15e-12, ku1=800e3, alpha=.3, temp=temperature,
        dind=[d*1e-3 for d in d_mJ], j_amp=current, j_mask=aperture[None,None],
        pol=.5, fixed_layer=(0.,1.,0.), b_ext=(0.,0.,.008),
        free_layer_thickness=1e-9, fixed_layer_position=1., sot_lambda=1., eps_prime=.3).build()


class _PlanarPulse:
    """Fixed grid and batch width. Reconfigure between stages with bind().

    Each accepted state is FP32 in [batch,3,x,y], zero outside the disk.
    Supply the same keys and fine_as across dt runs for common noise.
    No hidden default RNG. Does not implement general shapes or external fields.
    """
    def __init__(self, n, width, dt_as, fine_as, *, chunk=40, temperature=300.):
        if any(type(x) is not int or x<=0 for x in (n,width,dt_as,fine_as,chunk)):
            raise ValueError("positive integer dimensions and times required")
        if n not in self.grids or dt_as>5000 or dt_as%fine_as or dt_as//fine_as not in (1,2,4,8):
            raise ValueError("unsupported mesh, time step or coupling ratio")
        if (isinstance(temperature,bool) or not math.isfinite(temperature) or temperature<0
                or width>2048 or chunk>256):
            raise ValueError("invalid temperature, batch width or graph chunk")
        self.temperature=temperature
        self.n=n
        self.width=width
        self.dt_as=dt_as
        self.fine_as=fine_as
        self.fold=dt_as//fine_as
        self.chunk=chunk
        self.device=torch.cuda.current_device()
        if self.film:
            cell=(2e-9,2e-9,1e-9)
            self.support=torch.ones((n,n),dtype=torch.bool,device='cuda')
            self.aperture=disk_mask(n,n,cell,80e-9,device='cuda')
        else:
            cell=(20e-9/n,20e-9/n,1e-9)
            self.support=disk_mask(n,n,cell,20e-9,device='cuda')
            self.aperture=self.support
        self.sites=int(self.support.sum())
        self.sigma=stock_sigma(dt_s=fine_as/1000*1e-15,cell_m=cell,alpha=.3 if self.film else .01,
                               temperature_K=temperature,ms_A_m=580e3 if self.film else 1.1e6)
        self.demag=DemagFFT(n,n,cell,accuracy=6.,device='cuda')
        self.m=torch.zeros((width,3,n,n),device="cuda",dtype=torch.float32)
        self.pred=torch.empty_like(self.m)
        self.u=torch.empty_like(self.m)
        self.noise=torch.zeros_like(self.m)
        self.debug=torch.empty_like(self.m)
        self.pad=self.m.new_zeros((width,3,2*n,2*n))
        self.coeff=self.m.new_empty((12,width))
        self.k0=torch.empty(width,device="cuda",dtype=torch.int64)
        self.k1=torch.empty_like(self.k0)
        self.base=torch.arange(chunk*self.fold,device="cuda",dtype=torch.int64)
        self.clock=self.base.clone()
        self.graph=None
        self._bound=False
        self.completed=0

    def initial(self):
        v=self.m.new_tensor([.01,.01,.99])
        return ((v/v.norm())[None,:,None,None]*self.support).repeat(self.width,1,1,1)

    def _device(self):
        if self.device!=torch.cuda.current_device():
            raise RuntimeError("replay on a different device")

    def validate(self):
        """Synchronizing check for a complete Heun step and matching RNG clock."""
        if not self._bound:
            raise RuntimeError("bind before use")
        self._device()
        if not torch.equal(self.clock,self.base+self.completed*self.fold):
            raise RuntimeError("wrong thermal clock")
        norm=self.m.norm(dim=1)
        valid=torch.where(self.support, (norm-1).abs()<=2e-6,(self.m==0).all(1))
        if not valid.all():
            raise FloatingPointError("non-finite/non-unit magnetization or nonzero vacuum")
        return float((norm[:,self.support]-1).abs().max())

    @torch.no_grad()
    def bind(self, state, keys, d_mJ, current, *, completed=0):
        """Copy accepted state without renormalization. completed is stage-local."""
        self._device()
        self._bound=False
        if (type(completed) is not int or completed<0 or completed>=2**55
                or len(keys)!=self.width or len(current)!=self.width or len(set(keys))!=len(keys)
                or any(type(k) is not int or not 0<=k<2**63 for k in keys)):
            raise ValueError("invalid offset or key list")
        if state.shape!=self.m.shape or state.dtype!=self.m.dtype:
            raise ValueError("wrong initial state")
        p=(film_params(self.n,d_mJ,current,self.aperture,self.temperature) if self.film
           else disk_params(self.n,d_mJ,current,self.temperature))
        h=p.aex.new_tensor(p.cellsize[0])
        k=torch.where(p.dind==0,p.aex*(2/p.cellsize[0]**2),2*p.aex/h.square())
        q=h*(.5*p.dind/p.aex)
        beta=p.hbar_qe*p.j_amp/(p.sot_thickness*p.msat)
        a=beta*(p.pol/2)
        b=beta*p.eps_prime
        self.coeff.copy_(torch.stack([k,p.dind/h,q,p.inv_msat,2*p.ku1*p.inv_msat,
            p.alpha,p.gilb,p.gilb_stt*(a+p.alpha*b),p.gilb_stt*(b-p.alpha*a),
            torch.full_like(k,self.dt_as/1000*1e-15*GAMMA_LL),
            p.msat*MU0,torch.full_like(k,self.sigma/self.fold)]).reshape(12,self.width))
        ks=torch.tensor(keys,dtype=torch.int64,device='cuda')
        self.k0.copy_(ks & 0xffffffff)
        self.k1.copy_(ks >> 32)
        self.completed=completed
        self.clock.copy_(self.base+completed*self.fold)
        self.m.copy_(state)
        self.pad.zero_()
        self.pad[:,:,:self.n,:self.n].copy_(self.m*self.coeff[10,:,None,None,None])
        self._bound=True
        try:
            self.validate()
        except Exception:
            self._bound=False
            raise

    def _field(self):
        n,b=self.n,self.width
        freq=torch.fft.rfftn(self.pad,dim=(-2,-1))
        out=torch.empty_like(freq)
        p=2*n*(n+1)
        blocks=(p+255)//256
        _specmul_kernel[(b*blocks,)](freq.view(torch.float32),
            self.demag.spec_stacked.view(torch.float32),out.view(torch.float32),
            p,blocks,BLOCK=256,num_warps=4)
        return self.demag._irfft_full(out)

    def _stage(self, idx, second, *, forced=False, trace=False):
        field=self._field()
        x,y=(self.pred,self.m) if second else (self.m,self.pred)
        _disk_stage[(self.width*self.n**2//256,)](
            x,y,self.pad,field,self.coeff,self.support,self.noise,self.u,
            self.clock[idx*self.fold:],self.k0,self.k1,self.debug,self.aperture,
            N=self.n,B=self.width,SECOND=second,FOLD=0 if forced else self.fold,
            TRACE=trace,FILM=self.film,BLOCK=256,num_warps=4,enable_fp_fusion=False)

    def _chunk(self):
        for idx in range(self.chunk):
            self._stage(idx,False)
            self._stage(idx,True)
        self.clock.add_(self.chunk*self.fold)

    @torch.no_grad()
    def capture(self):
        """Compile and capture, restoring the incoming state and clock."""
        self.validate()
        if self.graph is not None:
            raise RuntimeError("graph already captured")
        state=self.m.clone()
        side=torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                self._stage(0,False)
                self._stage(0,True)
        torch.cuda.current_stream().wait_stream(side)
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self._chunk()
        self.m.copy_(state)
        self.pad.zero_()
        self.pad[:,:,:self.n,:self.n].copy_(self.m*self.coeff[10,:,None,None,None])
        self.clock.copy_(self.base+self.completed*self.fold)
        self.graph=graph
        self.validate()

    def advance(self, steps):
        """Replay only full chunks. Call validate() before reading a checkpoint."""
        if not self._bound or self.graph is None:
            raise RuntimeError("bind and capture before advancing")
        self._device()
        if type(steps) is not int or steps<=0 or steps%self.chunk or self.completed+steps>=2**55:
            raise ValueError("expected a positive integral multiple of chunk")
        for _ in range(steps//self.chunk):
            self.graph.replay()
        self.completed+=steps

    @torch.no_grad()
    def advance_eager(self, steps):
        """Same kernels and update order as replay, launched by the host."""
        if not self._bound:
            raise RuntimeError("bind before advancing")
        self._device()
        if type(steps) is not int or steps<=0 or self.completed+steps>=2**55:
            raise ValueError("invalid step count")
        batches,tail=divmod(steps,self.chunk)
        for _ in range(batches):
            self._chunk()
        for idx in range(tail):
            self._stage(idx,False)
            self._stage(idx,True)
        if tail:
            self.clock.add_(tail*self.fold)
        self.completed+=steps


class DiskPulse(_PlanarPulse):
    """20 nm disk, full injection, +z polarizer and zero external field."""
    film=False
    grids=(16,32)


class FilmPulse(_PlanarPulse):
    """Full square film, central 80 nm injection disk, +y polarizer, +8 mT z field."""
    film=True
    grids=(64,128,256)
