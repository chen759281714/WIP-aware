"""Deterministic checks for event accounting and preference direction."""
import unittest

from .analyze import integrate, intervals, pair_summary, pareto, rank_correlation


class ComponentTests(unittest.TestCase):
    def test_empty_weight_and_positive_deficit(self):
        events = [[0,0,"init",None], [2,1,"put","A"], [2,2,"put","B"],
                  [4,1,"take","A"], [8,0,"take","B"]]
        segments = list(intervals(events,[],2,10))
        self.assertEqual(segments,[(0,2,0),(2,4,2),(4,8,1),(8,10,0)])
        self.assertEqual(integrate(segments,1,9,2),dict(s0=4,plus=4,empty=2,area=8))
        self.assertEqual(integrate(segments,1,9,1),dict(s0=2,plus=0,empty=2,area=2))

    def test_bad_buffer_identity(self):
        events = [[0,0,"init",None],[1,1,"put","A"],[2,0,"take","B"]]
        with self.assertRaises(AssertionError):
            list(intervals(events,[],1,3))

    def test_strict_reversal_and_ties(self):
        rows=[dict(index=i,makespan=100,s0=x,s33=y,plus=y-x,supply_after_first=w)
              for i,(x,y,w) in enumerate(((10,20,5),(12,15,7),(10,20,5)))]
        scopes, examples=pair_summary(rows)
        for counts in scopes.values():
            self.assertEqual(counts["reversed"],2)
            self.assertEqual(counts["reversed_s_oppose"],2)
            self.assertEqual(counts["both_tied"],1)
        self.assertEqual(examples["oppose"],(0,1))
        self.assertEqual(pareto(rows,"s0"),{0,2})
        self.assertEqual(pareto(rows,"s33"),{1})

    def test_constant_and_collinear_are_undefined(self):
        self.assertIsNone(rank_correlation([1]*8,range(8))["rho"])
        self.assertIsNone(rank_correlation(range(8),range(8),[range(8)])["rho"])
