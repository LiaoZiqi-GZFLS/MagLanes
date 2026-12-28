from pathlib import Path
import json
import tempfile
import unittest
from maglanes.batches import grouping, outline, spans, load_experiment
try:
    import numpy as np
except ImportError:
    np=None


class StaticPlan(unittest.TestCase):
    def setUp(self):
        self.spec=load_experiment((Path(__file__).parent/"examples/ensemble.json").read_text("utf8"))

    def test_clocks_identity_and_tails(self):
        s=self.spec
        self.assertEqual(outline(s,3)['trajectory_steps'],1040)
        for mode in ('sorted','bucket','input'):
            for width in (1,2,3,4,8):
                seen={}
                for batch in grouping(s,width,mode):
                    self.assertLessEqual(len(batch),width)
                    self.assertEqual(len({s['rows'][i]['dt_as'] for i in batch}),1)
                    for j,a,b,live,done in spans(s['rows'],batch):
                        for i in live:
                            self.assertEqual(seen.get((i,j),0),a)
                            self.assertLessEqual(b,s['rows'][i]['steps'][j])
                            seen[i,j]=b
                self.assertEqual(seen,{(i,j):steps for i,r in enumerate(s['rows']) for j,steps in enumerate(r['steps'])})

    def test_reject_bad_streams(self):
        base=self.spec['rows'][0].copy()
        for field,value in [('repeat',1),('condition',2),('dt_as',999),('dt_as',True),
                            ('initial',[0,0,.5]),('initial','../file.ovf'),('initial','C:/x.ovf'),
                            ('steps',[0,2,4]),('steps',[40,1]),('d_mJ_m2',float("nan"))]:
            with self.subTest(field=field):
                self.spec['rows'][0]=dict(base,**{field:value})
                with self.assertRaises(ValueError):
                    load_experiment(json.dumps(self.spec))

    def test_single_stage_not_ambiguous(self):
        x=self.spec
        x['geometry']='film';x['n']=256
        x['rows']=[dict(x['rows'][0],steps=[50000],initial='accepted.ovf')]
        self.assertEqual(outline(x,8)['stages'],1)
        self.assertEqual(outline(x,8)['batch_steps'],50000)


@unittest.skipIf(np is None,"requires the analysis extra")
class OvfCheck(unittest.TestCase):
    def test_endpoint_roundtrip(self):
        from maglanes.ovf import write_m,read_m
        cell=(2e-9,1e-9,1e-9)
        a=np.arange(45,dtype='f4').reshape(3,3,5)
        with tempfile.TemporaryDirectory() as work:
            dest=Path(work)/'field.ovf'
            write_m(dest,a,cell,1e-15)
            with self.assertRaises(FileExistsError):
                write_m(dest,a,cell,1e-15)
            raw=dest.read_bytes()
            self.assertTrue(np.array_equal(a,read_m(dest,(3,5),cell)))
            self.assertTrue(np.array_equal(a,read_m(dest,(3,5),cell,expected_time_s=1e-15)))
            with self.assertRaises(ValueError):
                read_m(dest,(3,5),cell,expected_time_s=2e-15)
            with self.assertRaises(ValueError):read_m(dest,(5,3),cell)
            with self.assertRaises(ValueError):read_m(dest,(3,5),(1e-9,)*3)
            for bad in [raw[:-25],raw.replace(b'Binary 4',b'Binary 8'),raw.replace(b'1 1 1',b'T T T'),
                        raw.replace(b'4\n'+np.float32(1234567).tobytes(),b'4\nXXXX')]:
                dest.write_bytes(bad)
                with self.assertRaises(ValueError):read_m(dest,(3,5),cell)
