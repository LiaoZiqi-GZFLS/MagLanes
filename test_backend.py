"""Independent small-grid quadrature, open-boundary and support checks."""
import math
import unittest
from itertools import product
try:
    import torch
    import numpy as np
    from maglanes.physics import DemagFFT, Fields, SimParams
    from maglanes.physics.demag import calc_demag_kernel_2d
except ImportError as exc:
    if exc.name not in ("torch","numpy"):
        raise
    torch=None


@unittest.skipIf(torch is None,"requires the physics extra")
class Planar(unittest.TestCase):
    def test_keyed_thermal_streams(self):
        from maglanes.physics import PhiloxNoise
        keys = [17, 17 + 2**32, 2**63-1]
        generator = PhiloxNoise(keys, 5, 7, device="cpu")
        a = torch.empty(3,3,5,7)
        b = torch.empty_like(a)
        generator.reset_step(2**32+11)
        generator.draw(a)
        generator.draw(b)
        self.assertFalse(torch.equal(a[0], a[1]))
        self.assertFalse(torch.equal(a, b))
        reference = PhiloxNoise(keys[::-1], 5, 7, device="cpu")
        reference.reset_step(2**32+12)
        c = reference.draw(torch.empty_like(b))
        self.assertTrue(torch.equal(c.flip(0), b))
        generator.reset_step(11)
        self.assertFalse(torch.equal(generator.draw(c), a))

    def test_equal_uniform_rows_both_edges(self):
        cell = (2e-9,1.25e-9,1e-9)
        p = SimParams(B=2, NX=8, NY=11, cellsize=cell, device="cpu", dind=0.).build()
        f = Fields(p, DemagFFT(8,11,cell,device="cpu"))
        x = torch.zeros(2,3,8,11)
        x[:,2] = 1.
        x[1,0,5,0] = .25
        field = torch.zeros_like(x)
        f.add_exchange_dmi(x,field)
        self.assertFalse(field[0].any())
        self.assertFalse(field[1,:,:,2:].any())
        expected = .25*2*1.5e-11 / (cell[1]**2 * 5.8e5)
        self.assertAlmostEqual(float(field[1,0,5,1]),expected,delta=3e-6)

    def test_explicit_surface_charge(self):
        # Independent Cartesian sum for a 2 by 1 by 1 cell with volume
        # divisions 4,2,2. All four offsets have touching surfaces.
        pitch=(2,1,1)
        k=calc_demag_kernel_2d(3,2,pitch,accuracy=2.)
        def points(n,h):
            return [(2*i+1-n)*h/(2*n) for i in range(n)]
        volume=list(product(points(4,2),points(2,1),points(2,1)))
        for src,obs,name in [(0,0,"xx"),(0,1,"xy"),(1,1,"yy"),(2,2,"zz")]:
            face=[points(4*h,h) for h in pitch]
            face[src]=[-pitch[src]/2,pitch[src]/2]
            charges=list(product(*face))
            for i,j in [(0,0),(1,0),(0,-1),(-1,1)]:
                total=0.
                for x,y,z in volume:
                    for q in charges:
                        r=(2*i+x-q[0],j+y-q[1],z-q[2])
                        total+=math.copysign(1.,q[src])*r[obs]/math.hypot(*r)**3
                total*=math.prod(pitch)/pitch[src]/(2*math.pi*len(volume)*len(charges))
                self.assertAlmostEqual(float(k[name][i,j]),total,delta=4e-8)

    def test_reflections_and_padding(self):
        k=calc_demag_kernel_2d(7,4,(1e-9,1.25e-9,1e-9))
        for key,a in k.items():
            self.assertEqual(a.shape,(14,8))
            self.assertFalse(a[7,:].any() or a[:,4].any())
            sign=-1 if key=='xy' else 1
            self.assertTrue(np.array_equal(a,sign*a[-np.arange(14)]))
            self.assertTrue(np.array_equal(a,sign*a[:,-np.arange(8)]))
        self.assertTrue((k['xx'][0,0]<0) and (k['xy'][1,1]>0))

    def test_open_boundary_no_lane_mixing(self):
        cell=(1e-9,2e-9,1e-9)
        demag=DemagFFT(6,4,cell,device='cpu')
        k=calc_demag_kernel_2d(6,4,cell)
        m=torch.zeros(3,3,6,4)
        m[1,0,0,3]=1.
        m[2,2,5,0]=1.
        scratch=torch.full((3,3,12,8),float("nan"))
        y=demag.apply(m,torch.ones(3,1,1,1),scratch,torch.empty_like(m))
        self.assertFalse(y[0].any())
        self.assertFalse(y[1,2].any())
        for i in range(6):
            for j in range(4):
                self.assertAlmostEqual(float(y[1,0,i,j]),float(k['xx'][i,j-3]),delta=5e-8)
                self.assertAlmostEqual(float(y[1,1,i,j]),float(k['xy'][i,j-3]),delta=5e-8)
                self.assertAlmostEqual(float(y[2,2,i,j]),float(k['zz'][i-5,j]),delta=5e-8)
        scratch.fill_(float("nan"))
        v=demag.apply(m,torch.ones(3,1,1,1),scratch,torch.empty_like(m))
        self.assertTrue(torch.equal(y,v))

    def test_rectangular_upper_y(self):
        cell=(2e-9,2e-9,1e-9)
        p=SimParams(B=2,NX=7,NY=8,cellsize=cell,device='cpu').build()
        f=Fields(p,DemagFFT(7,8,cell,device='cpu'))
        m=torch.tensor([[.6,0.,.8],[0.,1.,0.]])[:,:,None,None].expand(2,3,7,8).clone()
        b=torch.zeros_like(m)
        f.add_exchange_dmi(m,b)
        self.assertFalse(b.any())
        # At an edge only the one physical bond contributes in this direction.
        m[0,0,3,-1]+=.2
        f.add_exchange_dmi(m,b)
        self.assertAlmostEqual(float(b[0,0,3,-1]),float(-.6*2*1.5e-11/((2e-9)**2*5.8e5)),delta=5.e-6)

    def test_invalid_kernel_arguments(self):
        for shape in [(-1,3,(1,1,1)),(2,3,(1,0,1)),(True,1,(1,1,1)),(2,3,(1,1,1000))]:
            with self.assertRaises(ValueError):
                calc_demag_kernel_2d(*shape)
        with self.assertRaises(ValueError):
            DemagFFT(2,2,(1,1,1),device='cpu',kernel_cache='not-used')
