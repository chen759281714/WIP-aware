"""正式消融实验仅做配置预检。实际搜索、续跑、分析只使用临时目录和小预算。"""
import copy
import csv
import json
import os
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

from experiments import run_formal_comparison as f
from src.algorithms.wip_dual_population_memetic import Config


class MemeticFormalTests(unittest.TestCase):
    def test_default_matrix_without_search(self):
        cfg = f.setup()
        self.assertEqual(cfg["run_algorithms"], ["memetic_full", "memetic_wo_mgs",
                         "memetic_wo_sgs", "memetic_wo_ac", "memetic_wo_dp"])
        self.assertEqual(cfg["analysis_algorithms"], cfg["run_algorithms"])
        self.assertEqual(cfg["parameters"], asdict(Config()))
        self.assertEqual((len(cfg["instances"]), cfg["seeds"]), (96, list(range(10, 20))))
        self.assertEqual(cfg["fe_max"], 40000)
        self.assertEqual(cfg["checkpoints"], list(range(2000, 40001, 2000)))
        tasks = f.tasks(cfg, cfg["run_algorithms"])
        self.assertEqual(len({f.raw_path(t, cfg) for t in tasks}), 4800)
        identities = [f.source_identity(t, cfg) for t in tasks[:50:10]]
        self.assertEqual(len({i["variant"] for i in identities}), 5)
        for i in identities:
            self.assertNotIn(i["algorithm"], f.LEGACY_ALGORITHMS)
            self.assertEqual(i["policy"], "P1")
            self.assertIn("src/algorithms/wip_dual_population_memetic.py", i["sources"])
            self.assertEqual("src/algorithms/_memetic_random.py" in i["sources"],
                             i["algorithm"] in ("memetic_wo_mgs", "memetic_wo_sgs"))
        self.assertIn("src/algorithms/wip_dual_population_memetic_wo_ac.py", identities[-1]["sources"])

    def test_invalid_settings(self):
        for settings in (dict(FE_MAX=199), dict(CONVERGENCE_INTERVAL_FE=199),
                         dict(ANALYSIS_ALGORITHMS=["full"]),
                         dict(MEMETIC_PARAMETERS={**f.MEMETIC_PARAMETERS, "N": 101})):
            with patch.multiple(f, **settings), self.assertRaises(ValueError):
                f.setup()


class TinyBatchTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.enterContext(patch.multiple(f, SELECTED_INSTANCES=["WIPHFSP_S1_P1_B1"], SEEDS=[10],
                          FE_MAX=53, CONVERGENCE_INTERVAL_FE=13, MAX_WORKERS=2,
                          MEMETIC_PARAMETERS={**f.MEMETIC_PARAMETERS, "N": 6, "rho_LS": .25},
                          RESULTS_DIR=str(self.root), MAKE_FIGURES=False))
        self.enterContext(patch.dict(os.environ, PYTHONHASHSEED="0"))
        self.cfg = f.setup()
        self.tasks = f.tasks(self.cfg, self.cfg["run_algorithms"])

    def test_spawn_resume_and_joint_analysis(self):
        f.run_mode(self.cfg)
        hashes = {}
        for t in self.tasks:
            r = f.load_record(t, self.cfg)
            d = r["diagnostics"]
            self.assertEqual((r["actual_fe"], d["decodes"], d["failures"]), (53, 53, 0))
            self.assertEqual([s["fe"] for s in r["convergence"]], [13, 26, 39, 52, 53])
            self.assertEqual(r["convergence"][0]["archive_fe"], 12)
            updates = {12: d["initial"]["points"], **{g["end"]: g["after"]["points"] for g in d["generations"]}}
            for s in r["convergence"]:
                at = max(k for k in updates if k <= s["fe"])
                self.assertEqual((s["archive_fe"], s["archive"]), (at, updates[at]))
            self.assertEqual(r["convergence"][-1]["archive"], r["final_archive"])
            self.assertEqual(set(d["initialization"]), set("P" if t["algorithm"] == "memetic_wo_dp" else "MS"))
            path = f.raw_path(t, self.cfg)
            hashes[path] = f.file_hash(path)
        with patch.object(f, "ProcessPoolExecutor", side_effect=AssertionError("重复运行")):
            f.run_mode(self.cfg)
        self.assertEqual(json.loads((self.root/"manifest.json").read_text())["counts"], {"skipped": 5})
        self.assertTrue(all(f.file_hash(path) == h for path, h in hashes.items()))
        with patch("importlib.import_module", side_effect=AssertionError("离线分析导入优化器")):
            folder = f.analyze_mode(self.cfg)
        with (folder/"run_metrics.csv").open(encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual({r["algorithm"] for r in rows}, set(f.MEMETIC_REGISTRY))
        union = [p for t in self.tasks for p in f.load_record(t, self.cfg)["final_archive"]]
        name = self.cfg["instances"][0]
        bounds = json.loads((folder/"normalization_bounds.json").read_text())[name]
        self.assertEqual(bounds, f.bounds_for(union))
        front = json.loads((folder/"reference_fronts.json").read_text())[name]["raw"]
        self.assertEqual(front, [list(p) for p in f.nondominated(union)])

    def test_damaged_results_and_identity_conflicts(self):
        task = self.tasks[-1]
        self.assertEqual(f.run_task(task, self.cfg)["status"], "completed")
        r = f.load_record(task, self.cfg)
        identity = f.source_identity(task, self.cfg)
        for edit in (
            lambda x: x.update(actual_fe=52),
            lambda x: x["diagnostics"].update(policy="P0"),
            lambda x: x["convergence"][0].update(archive_fe=53),
            lambda x: x["native_state"]["final_archive"][0].update(code="broken"),
            lambda x: x["diagnostics"]["generations"][0]["P"].update(local_fe=99),
            lambda x: x["diagnostics"]["generations"][0].update(reconstruction={"P": {}}),
        ):
            bad = copy.deepcopy(r)
            edit(bad)
            bad.pop("payload_sha256")
            bad["payload_sha256"] = f.digest(bad)
            with self.assertRaises(ValueError):
                f.validate_record(bad, identity)
        altered = copy.deepcopy(self.cfg)
        altered["parameters"]["p_m"] = .6
        with self.assertRaisesRegex(ValueError, "身份冲突"):
            f.run_mode(altered)
        self.assertEqual(f.load_record(task, self.cfg), r)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            f.analyze_mode(self.cfg)
        self.assertFalse((self.root/"analysis/latest.json").exists())

    def test_initialization_only_and_no_snapshots(self):
        with patch.multiple(f, FE_MAX=12, SAVE_CONVERGENCE=False):
            cfg = f.setup()
        t = self.tasks[0]
        self.assertEqual(f.run_task(t, cfg)["status"], "completed")
        result = f.load_record(t, cfg)
        self.assertEqual(result["diagnostics"]["generations"], [])
        self.assertEqual(result["convergence"], [])
        self.assertEqual(result["final_archive"], result["diagnostics"]["initial"]["points"])
