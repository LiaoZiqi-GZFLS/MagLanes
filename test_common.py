import unittest
try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "optional torch tests")
class CommonTest(unittest.TestCase):
    def setUp(self):
        from maglanes.common import FieldReplay
        self.b_therm = torch.zeros(2, 3, 2, 3)
        self.active_mask = torch.tensor([[[[1, 1, 0], [1, 1, 0]]]], dtype=torch.bool)
        self.ids = ("a", "b")
        self.m = torch.zeros_like(self.b_therm)
        self.m[:, 0, :, :2] = 1
        self.z = torch.arange(36).view_as(self.m).float()
        self.calls = []
        self.r = FieldReplay(self, self.ids, 5000, start=3)

    def torque(self, m, out):
        self.calls.append((m.clone(), self.b_therm.clone()))
        out.copy_(self.b_therm + 1)  # deliberately nonzero outside support

    def test_both_stages_same_input_and_mask(self):
        old = self.z.clone()
        self.r.step(self.m, self.z, index=3, ids=self.ids)
        self.assertEqual(self.r.index, 4)
        self.assertEqual(len(self.calls), 2)
        self.assertTrue(torch.equal(old, self.z))
        for state, field in self.calls:
            self.assertFalse(state[..., 2].any())
            self.assertTrue(torch.equal(field, old.masked_fill(~self.active_mask, 0)))
        self.assertFalse(self.m[..., 2].any())

    def test_bad_input_is_rejected_before_update(self):
        for z, step, ids in ((self.z, 2, self.ids), (self.z, 3, self.ids[::-1]),
                            (self.z.double(), 3, self.ids), (self.z.mT, 3, self.ids),
                            (self.m, 3, self.ids), (self.z * float('nan'), 3, self.ids)):
            with self.assertRaises(ValueError):
                self.r.step(self.m, z, index=step, ids=ids)
        self.assertEqual(self.r.index, 3)
        self.assertFalse(self.calls)

    def test_probe_and_physical_scale(self):
        from maglanes.common import verify_probe, stock_sigma
        from maglanes.curand import CurandPlanes
        verify_probe(self.z, self.z.clone())
        with self.assertRaises(ValueError):
            verify_probe(self.z, self.z.flip(0))
        with self.assertRaises(ValueError):
            CurandPlanes("absent", 3, 5)
        kw = dict(cell_m=(2e-9, 2e-9, 1e-9), dt_s=5e-15, alpha=.3, ms_A_m=580e3)
        self.assertAlmostEqual(stock_sigma(temperature_K=300, **kw), 34.89430236816406, places=5)
        self.assertEqual(stock_sigma(temperature_K=0, **kw), 0)
        with self.assertRaises(ValueError):
            stock_sigma(temperature_K=-1, **kw)

    def test_nonzero_exterior_and_failed_torque(self):
        self.m[..., 2] = 1.e-30
        with self.assertRaises(ValueError):
            self.r.step(self.m, self.z, index=3, ids=self.ids)
        self.m[..., 2] = 0

        def error(m, out):
            raise ArithmeticError("injected failure")
        self.torque = error
        with self.assertRaises(ArithmeticError):
            self.r.step(self.m, self.z, index=3, ids=self.ids)
        with self.assertRaises(RuntimeError):
            self.r.step(self.m, self.z, index=3, ids=self.ids)
