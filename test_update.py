"""Small arithmetic and fault controls. No GPU or solver checkout needed."""
import unittest
try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "optional tensor backend not installed")
class TestUpdate(unittest.TestCase):
    def setUp(self):
        from maglanes.update import stock_heun_
        self.run_step = stock_heun_
        self.m = torch.tensor([[[[1.]], [[0.]], [[0.]]], [[[0.]], [[1.]], [[0.]]]])
        self.u, self.v = torch.empty_like(self.m), torch.empty_like(self.m)
        self.inputs = []

    def torque(self, m, out):
        self.inputs.append(m.clone())
        out.copy_(m.roll(1, dims=1))

    def test_vector_timestep_and_predictor(self):
        old = self.m.clone()
        dt = torch.tensor([.5, .25]).view(-1, 1, 1, 1)
        self.run_step(self.m, self, self.u, self.v, dt)
        pred = old + old.roll(1, dims=1) * dt
        self.assertEqual(len(self.inputs), 2)
        self.assertTrue(torch.equal(self.inputs[0], old))
        self.assertTrue(torch.equal(self.inputs[1], pred))
        expected = old + (old.roll(1, dims=1)+pred.roll(1, dims=1)) * (.5*dt)
        expected /= expected.norm(dim=1, keepdim=True)
        torch.testing.assert_close(self.m, expected, rtol=0, atol=1e-7)

    def test_scalar_and_row_steps(self):
        other = self.m.clone()
        self.run_step(self.m, self, self.u, self.v, .125)
        self.run_step(other, self, self.u, self.v, torch.full((2,1,1,1), .125))
        self.assertTrue(torch.equal(self.m, other))

    def test_nonfinite_and_empty_state(self):
        for bad in (0., float("nan")):
            self.m.fill_(bad)
            with self.assertRaises(FloatingPointError):
                self.run_step(self.m, self, self.u, self.v, .125)
