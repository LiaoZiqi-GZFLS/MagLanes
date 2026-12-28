import unittest
try:
    import numpy as np
except ImportError:
    np=None

@unittest.skipIf(np is None, "pulse analysis requires NumPy")
class PulseEvents(unittest.TestCase):
    def event(self,z):
        from maglanes.outcomes import sampled
        return sampled(z,1,2,3)

    def test_strict_boundaries(self):
        for t in (-.7,.7):
            row=self.event([.9,-.8,-.8,t,t,t])
            self.assertTrue(row['lost_threshold'])
            self.assertTrue(row['intermediate'])
            self.assertFalse(row['back_switch'])
            self.assertIsNone(row['sustained_down_from_ps'])

    def test_reverse_then_return(self):
        row=self.event([.8,-.8,-.9,.8,-.8,-.9])
        self.assertTrue(row['any_back'])
        self.assertFalse(row['back_switch'])
        self.assertEqual(row['first_back_ps'],4)
        self.assertEqual(row['first_down_ps'],2)
        self.assertEqual(row['longest_run_ps'],2)
        self.assertEqual(row['sustained_down_from_ps'],5)

    def test_strict_reversal(self):
        row=self.event([.9,-.5,-.71,.1,.2,.8])
        self.assertTrue(row['back_switch'] and row['lost_threshold'])
        self.assertEqual(row['first_lost_after_ps'],4)
        self.assertEqual(row['first_back_ps'],6)

    def test_late(self):
        row=self.event([.8,.3,.4,-.8,-.9,-.85])
        self.assertTrue(row['late_switch'])
        self.assertFalse(row['drive_hit'])
        self.assertTrue(row['always_below_window'])
        self.assertEqual(row['sustained_down_from_ps'],4)
        self.assertEqual(row['longest_run_ps'],3)

    def test_never(self):
        row=self.event([.9]*6)
        self.assertIsNone(row['first_down_ps'])
        self.assertEqual(row['longest_run_ps'],0)
        self.assertFalse(row['window_success'])

    def test_bad_frame(self):
        for trace in ([.8]*5,[.8]*5+[np.nan],[2.]*6):
            with self.assertRaises(ValueError):self.event(trace)

    def test_identity(self):
        from maglanes.longpulse import validate_plan,keys
        p=dict(study=243,n=16,dt_as=2500,fine_as=625,interval_ps=4,durations_ps=[4,6,4],
               rows=[[3,-120,0],[0,-120,1],[3,120,1]])
        k=keys(validate_plan(p),0)
        self.assertEqual(k,keys(dict(p,dt_as=1250),0))
        self.assertEqual(k[::-1],keys(dict(p,rows=p['rows'][::-1]),0))
        self.assertEqual(len(set(k+keys(p,1)+keys(p,2)+keys(dict(p,n=32),0))),12)
        for change in [dict(rows=p['rows']*2),dict(n=64),dict(fine_as=5000),dict(dt_as=50)]:
            with self.assertRaises(ValueError):validate_plan(dict(p,**change))
