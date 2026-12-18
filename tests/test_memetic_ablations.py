"""V1.1 消融的机制隔离、候选全集及预算边界，小实例测试不写实验目录。"""
import hashlib
import json
import unittest
from itertools import product
from pathlib import Path
from unittest.mock import Mock, patch

from src.algorithms import wip_dual_population_memetic as full
from src.algorithms import wip_dual_population_memetic_wo_ac as ac
from src.algorithms import wip_dual_population_memetic_wo_dp as dp
from src.algorithms import wip_dual_population_memetic_wo_mgs as mgs
from src.algorithms import wip_dual_population_memetic_wo_sgs as sgs
from src.algorithms._memetic_random import ForwardInsertions, RANDOM_NAMES


VARIANTS = (mgs, sgs, ac, dp)
CFG = full.Config(N=4, rho_LS=.5, B_LS=2, T_stag=1)


def small():
    operations = {
        j: [dict(machines={"a": 2, "b": 3}, buffer_out="buf", buffer_in=None),
            dict(machines={"z": 5}, buffer_in="buf", buffer_out=None)]
        for j in "ABCD"
    }
    operations["A"][0]["machines"]["c"] = 9
    return operations, {"buf": {"capacity": 1}}


def engine(cls, cfg=CFG, budget=71, seed=3):
    return cls(*small(), cfg, FE_max=budget, seed=seed)


class RandomNeighborhoodTests(unittest.TestCase):
    def test_forward_pool_matches_independent_exhaustive_oracle(self):
        h = engine(mgs.WithoutMGS)
        for _ in range(30):
            order, machines = key = h.ev.random_key()
            expected = set()
            for old in range(len(order)):
                for new in range(old):
                    edited = list(order)
                    edited.insert(new, edited.pop(old))
                    if all(edited.index((j, 0)) < edited.index((j, 1)) for j in h.jobs):
                        expected.add((tuple(edited), machines))
            pool = ForwardInsertions(order, h.rng)
            self.assertEqual(len(pool), len(expected))
            actual = [pool.pop().apply(key, h.ev.positions) for _ in range(len(pool))]
            self.assertEqual(set(actual), expected)
            self.assertEqual(len(actual), len(set(actual)))
            with self.assertRaises(IndexError):
                pool.pop()

    def test_forward_uniform_without_replacement(self):
        # 三个不同工件共 3 个前移。穷举等概率随机分支，恰好给出 3! 种排列。
        order = tuple((j, 0) for j in "ABC")
        permutations = set()
        for a, b in product(range(3), range(2)):
            rng = Mock()
            rng.randrange.side_effect = [a, b, 0]
            pool = ForwardInsertions(order, rng)
            edits = tuple(pool.pop().edit for _ in range(3))
            self.assertEqual(len(set(edits)), 3)
            self.assertEqual([c.args[0] for c in rng.randrange.call_args_list], [3, 2, 1])
            permutations.add(edits)
        self.assertEqual(len(permutations), 6)

    def test_random_side_and_concrete_machine_choices(self):
        for cls, side in [(mgs.WithoutMGS, 0), (sgs.WithoutSGS, 1)]:
            h = engine(cls)
            order, _ = h.ev.random_key()
            machines = tuple("a" if i == 0 else "z" for _, i in h.ev.index)
            x = h.ev.evaluate((order, machines), "center")
            with patch.object(h.ev, "resources", side_effect=AssertionError("不应读取调度")):
                os, ms = h.local_queues(x, side)
            self.assertTrue(os)
            self.assertCountEqual([c.edit for c in ms],
                                  [("MS", j, 0, "b") for j in h.jobs] + [("MS", "A", 0, "c")])
            for c in ms:
                new_os, new_ms = c.apply(x.key, h.ev.positions)
                self.assertEqual(new_os, order)
                h.ev.enc.build_ms_map(new_ms)
                self.assertEqual(sum(a != b for a, b in zip(new_ms, machines)), 1)
            self.assertEqual(h.ev.fe, 1)
            self.assertEqual(h.local_names[side], RANDOM_NAMES)
            self.assertEqual(h.local_names[1-side], full.NAMES[1-side])
            with patch.object(full, "queues", wraps=full.queues) as directed:
                h.local_queues(x, 1-side)
                self.assertEqual(directed.call_args.args[1], 1-side)
            self.assertIs(cls.cooperate, full.Memetic.cooperate)

    def test_empty_os_switch_and_no_revisit_after_center_update(self):
        # 单工件无合法前移，唯一换机被接受后，再次换机只能回到起点。
        ops = {"A": [dict(machines={"a": 2, "b": 1}, buffer_in=None, buffer_out=None)]}
        h = mgs.WithoutMGS(ops, {}, CFG, FE_max=8, seed=1)
        x = h.ev.evaluate(((("A", 0),), ("a",)), "center")
        stats = h.search_counters(0)
        with patch.object(h.rng, "randrange", return_value=0):
            ns, done = h.local(x, 0, stats, 1)
        self.assertTrue(done)
        self.assertEqual((len(ns), stats["exhausted"], h.ev.fe), (1, 1, 2))
        hist = stats["neighborhoods"]["Random-MS"]
        self.assertEqual((hist["candidates"], hist["updates"]), (2, 1))

    def test_random_neutral_edits_consume_fe(self):
        ops = {j: [dict(machines={j: 1}, buffer_in=None, buffer_out=None)] for j in "AB"}
        h = sgs.WithoutSGS(ops, {}, CFG, FE_max=8, seed=1)
        x = h.ev.evaluate(h.ev.random_key(), "center")
        stats = h.search_counters(1)
        ns, _ = h.local(x, 1, stats, 1)
        self.assertNotEqual(ns[0].key, x.key)
        self.assertEqual(ns[0].objectives, x.objectives)
        self.assertEqual(stats["neighborhoods"]["Random-OS"]["rejected"], 1)
        self.assertEqual((h.ev.fe, stats["exhausted"]), (2, 1))


class PopulationTests(unittest.TestCase):
    def test_no_archive_feedback(self):
        for cls in (ac.WithoutAC, dp.WithoutDP):
            h = engine(cls)
            h.initialize()
            before = (h.rng.getstate(), h.ev.fe, [p[:] for p in h.pop])
            with patch.object(full, "reconstruct", side_effect=AssertionError("禁止重构")):
                for _ in range(3):
                    self.assertEqual(h.cooperate([0]*len(h.labels)), {})
                self.assertEqual(h.stale, [3]*len(h.labels))
                self.assertEqual(h.cooperate([1]*len(h.labels)), {})
            self.assertEqual(h.stale, [0]*len(h.labels))
            self.assertEqual((h.rng.getstate(), h.ev.fe, h.pop), before)

    def test_without_ac_matches_full_before_feedback(self):
        for cls in (full.Memetic, ac.WithoutAC):
            h = engine(cls, full.Config(N=4, T_stag=200, rho_LS=.5))
            result = h.run()
            for key in ("version", "sources", "runtime"):
                result.pop(key)
            if cls is full.Memetic:
                expected = result
            else:
                self.assertEqual(result, expected)

    def test_dp_single_population_tournaments_and_survival(self):
        path = Path(__file__).resolve().parents[1] / "data/final_benchmark/instances/WIPHFSP_S1_P1_B1.json"
        data = json.loads(path.read_text())
        h = dp.WithoutDP(data["operations"], data["buffers"], CFG, FE_max=71, seed=3)
        with patch.object(full, "tournament", wraps=full.tournament) as tournament, \
             patch.object(full, "environmental", wraps=full.environmental) as select, \
             patch.object(full, "promising", wraps=full.promising) as choose, \
             patch.object(full, "archive", wraps=full.archive) as save, \
             patch.object(full, "acceptance", wraps=full.acceptance) as accept:
            r = h.run()
        self.assertEqual([len(g) for g in h.pop], [8])
        self.assertEqual(r["initialization"]["P"]["evaluated"], 8)
        self.assertEqual(len(select.call_args_list), len(r["generations"]))
        self.assertTrue(all(c.args[1] == 8 for c in select.call_args_list))
        self.assertTrue(all(c.args[2] == 4 for c in save.call_args_list))
        self.assertEqual(sum(len(c.args[1]) for c in save.call_args_list), 71)
        self.assertEqual(tournament.call_count, 2*sum(g["P"]["pairs"] for g in r["generations"]))
        self.assertTrue(all(c.args[3] is None for c in tournament.call_args_list))
        self.assertEqual([len(x) for x in choose.call_args_list[0].args[:2]], [8, 8])
        self.assertEqual(choose.call_args_list[0].args[2], 4)
        first = r["generations"][0]["P"]
        self.assertEqual(first["direction_objects"], {"M": 2, "S": 2})
        self.assertEqual(set(first["neighborhoods"]), set(full.NAMES[0] + full.NAMES[1]))
        self.assertEqual({c.args[2] for c in accept.call_args_list}, {0, 1})
        for call in accept.call_args_list:
            _, neighbor, side = call.args
            self.assertIn(neighbor.origin.split(":")[2], full.NAMES[side])

    def test_dp_empty_pools_do_not_transfer_budget(self):
        h = engine(dp.WithoutDP, budget=17)
        with patch.object(full, "queues", side_effect=lambda *args: [[], []]):
            r = h.run()
        z = r["generations"][0]["P"]
        self.assertEqual(z["direction_objects"], {"M": 2, "S": 2})
        self.assertEqual((z["exhausted"], z["local_fe"], z["fe"]), (4, 0, 8))
        self.assertEqual(r["generations"][1]["P"]["children"], 1)

    def test_dp_round_once_and_random_odd_slot(self):
        # ceil(8 * .3) = 3，分别取整再相加则会错误地产生 4 个对象。
        h = engine(dp.WithoutDP, full.Config(N=4, rho_LS=.3))
        h.initialize()
        counts = set()
        for _ in range(20):
            stats = h.search_counters(0)
            plan = h.local_plan(0, [], stats)
            self.assertEqual(len({x.key for x, _ in plan}), 3)
            counts.add(tuple(stats["direction_selected"].values()))
        self.assertEqual(counts, {(1, 2), (2, 1)})

    def test_dp_attempt_limit_scales_with_2n(self):
        h = engine(dp.WithoutDP, full.Config(N=4, p_c=0, p_m=0))
        h.initialize()
        stats = h.search_counters(0)
        self.assertFalse(h.offspring(0, stats, 1))
        self.assertEqual((stats["pairs"], stats["rejected_parent"], h.ev.fe), (80, 160, 8))

    def test_dp_default_split(self):
        h = engine(dp.WithoutDP, full.Config(), budget=450)
        h.initialize()
        stats = h.search_counters(0)
        plan = h.local_plan(0, [], stats)
        self.assertEqual(len(h.pop[0]), 200)
        self.assertEqual(len({x.key for x, _ in plan}), 20)
        self.assertEqual(stats["direction_selected"], {"M": 10, "S": 10})


class IntegrationTests(unittest.TestCase):
    def test_identity_and_reproducibility(self):
        self.assertEqual(len({mod.VERSION for mod in (*VARIANTS, full)}), 5)
        for mod in VARIANTS:
            def run():
                r = mod.run_memetic(*small(), CFG, seed=17, FE_max=65)
                r.pop("runtime")
                return r
            r = run()
            self.assertEqual(r, run())
            json.dumps(r, allow_nan=False)
            self.assertEqual((r["version"], r["policy"]), (mod.VERSION, "P1"))
            for source in (mod, full):
                path = Path(source.__file__)
                self.assertEqual(r["sources"][path.name], hashlib.sha256(path.read_bytes()).hexdigest())
            self.assertEqual("_memetic_random.py" in r["sources"], mod in (mgs, sgs))

    def test_fe_partial_generations_and_archive(self):
        for mod in VARIANTS:
            for limit in (8, 9, 16, 17, 19, 25, 67):
                with self.subTest(variant=mod.VERSION, budget=limit), \
                     patch.object(full, "archive", wraps=full.archive) as save:
                    r = mod.run_memetic(*small(), CFG, seed=5, FE_max=limit)
                    self.assertEqual((r["fe"], r["decodes"], r["failures"]), (limit, limit, 0))
                    self.assertEqual(sum(len(c.args[1]) for c in save.call_args_list), limit)
                    fe = 8
                    for g in r["generations"]:
                        self.assertEqual(g["start"], fe)
                        subtotal = 0
                        for label in g["order"]:
                            if label not in g:
                                continue
                            z = g[label]
                            self.assertEqual(z["population_unique"], 8 if mod is dp else 4)
                            self.assertEqual(z["local_fe"], sum(
                                v["evaluations"] for v in z["neighborhoods"].values()))
                            self.assertLessEqual(z["local_fe"], z["local_objects"]*CFG.B_LS)
                            self.assertEqual(z["children"]+z["local_fe"], z["fe"])
                            if mod is dp:
                                self.assertEqual(sum(z["direction_objects"].values()), z["local_objects"])
                            subtotal += z["fe"]
                        fe += subtotal
                        self.assertEqual((subtotal, fe), (g["fe"], g["end"]))
                        if mod in (ac, dp):
                            self.assertFalse(g["reconstruction"])
                    self.assertEqual(fe, limit)
                    points = [a["objectives"] for a in r["final_archive"]]
                    self.assertTrue(0 < len(points) <= CFG.N)
                    self.assertTrue(all(a[0] < b[0] and a[1] > b[1] for a, b in zip(points, points[1:])))
                    if limit == 9:
                        self.assertFalse(r["generations"][-1]["complete"])
