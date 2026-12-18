"""离线评价指标和历史算法入口隔离。"""
import math
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from experiments import run_formal_comparison as f


class MetricTests(unittest.TestCase):
    def test_front_and_duplicates(self):
        self.assertEqual(f.nondominated([(1,3),(1,3),(2,4),(3,1),(1,4)]),[(1,3),(3,1)])

    def test_exact_hv(self):
        self.assertAlmostEqual(f.compute_hv([(0.2,0.8),(0.8,0.2)]),.45)
        self.assertAlmostEqual(f.compute_hv([(0.2,0.8),(0.8,0.2),(2,0),(0,2),(0.2,0.8)]),.45)
        self.assertEqual(f.compute_hv([(2,0)]),0)
        self.assertAlmostEqual(f.compute_hv([(-.1,.2)]),1.08)

    def test_igd_direction(self):
        self.assertAlmostEqual(f.compute_igd([(0,0)],[(0,0),(0,2)]),1)

    def test_normalization_and_degenerate(self):
        b=f.bounds_for([(10,5),(20,5)])
        self.assertEqual(f.normalize([(15,5)],b),[(.5,0)])
        self.assertEqual(f.normalize([(30,7)],b),[(2,2)])
        self.assertTrue(b['degenerate'][1])
        self.assertTrue(f.bounds_for([(1,1),(1+1e-13,2)])['degenerate'][0])

    def test_bad_points(self):
        for p in ([],[(math.nan,0)],[(1,math.inf)],[(1,)],[(True,1)],[("1",2)]):
            with self.subTest(p=p),self.assertRaises(ValueError):
                f.compute_hv(p)
        with self.assertRaises(ValueError):
            f.bounds_for([(-1,2)])
        with self.assertRaises(ValueError):
            f.compute_igd([(1,1)],[])

    def test_sample_sd_levels(self):
        rows=f.summarize([{'a':'x','hv':1},{'a':'x','hv':3}],['a'],['hv'],'seeds')
        self.assertAlmostEqual(rows[0]['sample_sd_hv'],math.sqrt(2))
        self.assertEqual(rows[0]['sd_level'],'seeds')

    def test_defaults_and_analysis_import_isolation(self):
        c=f.setup()
        self.assertEqual(len(f.tasks(c,c['run_algorithms'])),4800)
        self.assertEqual(c['parameters'],dict(N=100,p_c=.60,p_m=.50,rho_LS=.10,B_LS=2,T_stag=3))
        self.assertEqual(c['checkpoints'],list(range(2000,40001,2000)))
        code="from experiments import run_formal_comparison as f; import sys; f.setup(); assert not any(k.startswith('src.algorithms') for k in sys.modules)"
        subprocess.run([sys.executable,'-c',code],cwd=f.ROOT,check=True)


    def test_historical_inputs(self):
        for name in f.LEGACY_ALGORITHMS:
            with patch.object(f, 'SELECTED_ALGORITHMS', [name]), self.assertRaises(ValueError):
                f.setup()
            task = dict(algorithm=name, instance="WIPHFSP_S1_P1_B1", seed=10)
            cfg = f.setup()
            self.assertNotIn(name, cfg["analysis_algorithms"])
            with self.assertRaises(ValueError):
                f.run_task(task, cfg)
