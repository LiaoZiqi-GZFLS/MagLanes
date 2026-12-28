"""Binary disk controls on CPU. Skip physics if the optional backend is absent."""
import importlib.util
import unittest

backend = all(importlib.util.find_spec(k) is not None for k in ('torch', 'numpy'))
if backend:
    import torch
    from maglanes.physics import DemagFFT, SimParams
    from maglanes.disk import DiskFields, disk_mask
    from maglanes.heun import HeunBatch
    from maglanes.plan import Trajectory


@unittest.skipUnless(backend, 'requires Torch and NumPy')
class DiskTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cell = (1e-9, 1e-9, 1e-9)
        cls.mask = disk_mask(8, 8, cls.cell, 8e-9)
        cls.demag = DemagFFT(8, 8, cls.cell, device='cpu')

    def material(self, **changes):
        values = dict(B=1, NX=8, NY=8, cellsize=self.cell, msat=1.1e6,
                      aex=1.3e-11, alpha=.01, pol=.44, device='cpu')
        return SimParams(**dict(values, **changes)).build()

    def state(self, batch=1):
        m = torch.zeros(batch, 3, 8, 8)
        m[:, 2] = self.mask
        return m

    def test_default_arithmetic(self):
        f = DiskFields(self.material(B=1), self.demag, self.mask)
        job = Trajectory(0, 0, 0, 5000, 10000, (10000,))
        self.assertEqual(HeunBatch(f, [job], 903).update_rule, 'stock')

    def test_centres_and_axes(self):
        for n, count in ((16, 208), (32, 812)):
            active = disk_mask(n, n, (20e-9/n, 20e-9/n, 1e-9), 20e-9)
            self.assertEqual(active.dtype, torch.bool)
            self.assertEqual(int(active.sum()), count)
            self.assertTrue(torch.equal(active, active.T))
        active = disk_mask(5, 3, (1e-9, 2e-9, 1e-9), 4e-9)
        self.assertEqual(tuple(active.shape), (5, 3))
        self.assertTrue(active[:, 1].all() and active[2].all())
        self.assertEqual(int(active.sum()), 7)

    def test_bad_support(self):
        for diameter in (0, -1., 9e-9, 1e-12, float('nan'), True):
            with self.assertRaises(ValueError):
                disk_mask(8, 8, self.cell, diameter)
        for invalid in (self.mask.float(), self.mask[None], self.mask[:7], self.mask & False):
            with self.assertRaises(ValueError):
                DiskFields(self.material(), self.demag, invalid)
        for changes in ({'frozenspins': torch.zeros(8, 8)}, {'aex': 0.},
                        {'msat': 0.}, {'fixed_layer_position': 0}):
            with self.assertRaises(ValueError):
                DiskFields(self.material(**changes), self.demag, self.mask)
        with self.assertRaises(ValueError):
            DiskFields(self.material(), None, self.mask)

    def test_support_ownership_and_volume(self):
        mask = self.mask.clone()
        f = DiskFields(self.material(), self.demag, mask)
        mask.zero_()
        self.assertEqual(tuple(f.active_mask.shape), (1, 1, 8, 8))
        self.assertTrue(torch.equal(f.active_mask[0, 0], self.mask))
        self.assertAlmostEqual(f.volume_m3/1e-27, int(self.mask.sum()))
        self.assertFalse(f.fused)

    def test_free_boundary_sign_and_uniform_exchange(self):
        d = .003
        f = DiskFields(self.material(B=3, dind=[0, d, -d]), self.demag, self.mask)
        m = self.state(3)
        b = torch.zeros_like(m)
        f.add_exchange_dmi(m, b)
        self.assertFalse(b[0].any())
        self.assertFalse(b[:, :, ~self.mask].any())
        self.assertFalse(b[:, :, 3:5, 3:5].any())
        # For +z and one missing bond, the transverse term is
        # -D/(Ms * spacing) times the outward in-plane normal.
        for i, j, axis, sign in [(0, 3, 0, 1), (7, 3, 0, -1),
                                (3, 0, 1, 1), (3, 7, 1, -1),
                                (1, 1, 0, 1), (1, 1, 1, 1)]:
            value = sign*d/(self.cell[axis]*1.1e6)
            self.assertAlmostEqual(float(b[1, axis, i, j]), value, places=5)
            self.assertAlmostEqual(float(b[2, axis, i, j]), -value, places=5)

    def test_vacuum_is_not_a_source(self):
        f = DiskFields(self.material(dind=.003, b_ext=(.1, .2, .3)), self.demag, self.mask)
        m = self.state()
        ref = f.effective_field(m).clone()
        m[:, :, ~self.mask] = -1.
        result = f.effective_field(m)
        self.assertTrue(torch.equal(result, ref))
        self.assertFalse(result[:, :, ~self.mask].any())

    def test_aperture_and_polarity(self):
        aperture = disk_mask(8, 8, self.cell, 4e-9)
        f = DiskFields(self.material(B=2, j_amp=[-1.2e11, 1.2e11], j_mask=aperture),
                       self.demag, self.mask)
        m = self.state(2)
        m[:, 2] = 0.
        m[:, 0] = self.mask
        tau = torch.zeros_like(m)
        f.add_slonczewski(m, tau)
        self.assertTrue((tau[0, 2, aperture] < 0).all())
        self.assertTrue(torch.equal(tau[0], -tau[1]))
        self.assertFalse(tau[:, :, ~aperture].any())
        self.assertTrue(m[:, 0, self.mask & ~aperture].all())

    def test_temperature_and_replay(self):
        jobs = [Trajectory(i, 0, 0, dt, 10000, (10000,)) for i, dt in enumerate([2500, 5000])]
        for rule in ('stock', 'original'):
            def new():
                return DiskFields(self.material(B=2, temp=[0., 300.], dind=[0., .003]),
                                  self.demag, self.mask)
            f = new()
            m = self.state(2)
            with self.assertRaises(ValueError):
                f.draw_thermal_noise(0, 5e-15)
            batch = HeunBatch(f, jobs, 903, update_rule=rule)
            batch.step(m)
            mid = m.clone()
            self.assertFalse(f.b_therm[0].any())
            self.assertFalse(f.b_therm[:, :, ~self.mask].any())
            self.assertTrue(f.b_therm[1, :, self.mask].any())
            batch.step(m)
            self.assertFalse(m[:, :, ~self.mask].any())
            torch.testing.assert_close(m.norm(dim=1), self.mask.float().expand(2, -1, -1),
                                       atol=2e-6, rtol=0)
            HeunBatch(new(), jobs, 903, completed=(1, 1), update_rule=rule).step(mid)
            self.assertTrue(torch.equal(m, mid))

    def test_invalid_initial_state_rejected_before_draw(self):
        for i, bad in [(0, 1.), (3, 0.)]:
            f = DiskFields(self.material(temp=300.), self.demag, self.mask)
            job = Trajectory(0, 0, 0, 5000, 10000, (10000,))
            solver = HeunBatch(f, [job], 903, update_rule='stock')
            m = self.state()
            m[0, 2, i, i] = bad
            with self.assertRaises(ValueError):
                solver.step(m)
            self.assertEqual(solver.completed, (0,))
            self.assertFalse(f.b_therm.any())

    def test_mixed_dt_split_reorder_and_checkpoint(self):
        # Preserve the first three accepted steps, permute the active rows,
        # split across two batches, then compare the rest of the trajectories.
        jobs = [Trajectory(i+10, 0, 1, dt, 7*dt, (3*dt, 7*dt), f"prep-{i}")
                for i, dt in enumerate([2500, 5000, 5000, 2500])]
        params = dict(temp=[300., 200., 150., 300.], j_amp=[0., -1.2e11, 1.2e11, .2e11],
                      dind=[0., .003, .001, 0.])

        def advance(ids, state, offset, count):
            values = {k: [v[i] for i in ids] for k, v in params.items()}
            f = DiskFields(self.material(B=len(ids), **values), self.demag, self.mask)
            b = HeunBatch(f, [jobs[i] for i in ids], 904, completed=[offset]*len(ids),
                          update_rule="stock")
            frames, draws = [], []
            for _ in range(count):
                b.step(state)
                frames.append(state.clone())
                draws.append(f.b_therm.clone())
            self.assertEqual(b.completed, (offset+count,) * len(ids))
            return torch.stack(frames), torch.stack(draws)

        initial = self.state(4)
        expected, noise = advance([0, 1, 2, 3], initial.clone(), 0, 7)
        self.assertFalse(expected[..., ~self.mask].any())
        self.assertFalse(noise[..., ~self.mask].any())
        self.assertFalse(torch.equal(noise[:, 0], noise[:, 3]))
        for ids in ([2, 0, 3, 1], [1, 3], [2, 0], [3]):
            for offset in (0, 3):
                start = initial if not offset else expected[offset-1]
                actual, draws = advance(ids, start[ids].clone(), offset, 7-offset)
                self.assertTrue(torch.equal(draws, noise[offset:, ids]))
                if len(ids) == 4:
                    self.assertTrue(torch.equal(actual, expected[offset:, ids]))
                else:
                    torch.testing.assert_close(actual, expected[offset:, ids], atol=1e-6, rtol=0.)
