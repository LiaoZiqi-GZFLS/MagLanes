from unittest import TestCase
from dataclasses import replace
from maglanes import Trajectory, manifest, parent_counts, schedule

a=Trajectory(10,1,1,1250,100000,(25000,100000),'prep-A')
b=Trajectory(10,2,1,2000,80000,(20000,80000),'prep-A')
c=Trajectory(30,1,2,2500,60000,(10000,),'prep-B')

class TestPlan(TestCase):
    def test_repacking(self):
        for width in (1,2,4):
            plan=list(schedule([b,c,a],42,width))
            self.assertEqual(manifest([a,b,c],42),manifest([r[2] for r in plan],42))
            self.assertEqual(sorted(r[2].steps for r in plan),[24,40,80])
            self.assertEqual(parent_counts([a,b,c])[1,'prep-A'],2)
        self.assertEqual([r[:2] for r in schedule([a,b,c],42,2)],[(0,0),(1,0),(1,40)])
    def test_stream_separation(self):
        self.assertEqual(len({a.key(42),b.key(42),a.key(43),replace(a,stage=2).key(42)}),4)
        self.assertRaises(ValueError,manifest,[a,a],42)
        self.assertRaises(ValueError,a.key,32768)
        self.assertRaises(ValueError,replace,a,repeat=65536)
        self.assertRaises(ValueError,replace,a,condition=-1)
    def test_events(self):
        for kwargs in [dict(observe_as=(1251,)),dict(observe_as=(101250,)),dict(dt_as=0),
                       dict(end_as=98751),dict(observe_as=(1250,1250)),dict(parent='')]:
            self.assertRaises(ValueError,replace,a,**kwargs)
        self.assertRaises(ValueError,list,schedule([a],42,0))
