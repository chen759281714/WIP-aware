"""统一正式算法对比实验；分析阶段不导入优化器，也不执行解码。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import itertools
import json
import math
import os
import re
import statistics as st
import subprocess
import sys
import time
import traceback
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from datetime import datetime, timezone
from multiprocessing import get_context
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# ==================== 用户配置区 ====================
MODE = "run"  # check 只预检，run 运行，analyze 离线分析，all 先运行再分析
# 新版 V1.1 消融。旧版 HLNS 的 full、wo_mgs、wo_ac 等名称只用于历史记录。
SELECTED_ALGORITHMS = ["memetic_full", "memetic_wo_mgs", "memetic_wo_sgs",
                       "memetic_wo_ac", "memetic_wo_dp"]
ANALYSIS_ALGORITHMS = None  # 默认沿用运行集合
MEMETIC_PARAMETERS = dict(N=100, p_c=0.60, p_m=0.50, rho_LS=0.10, B_LS=2, T_stag=3)
INSTANCE_DIR = "data/final_benchmark/instances"
SELECTED_INSTANCES = None  # 可指定不含扩展名的实例名称，或以 .json 结尾的文件名；None 表示全部实例
EXPECTED_INSTANCE_COUNT = 96
SEEDS = list(range(10, 20))
FE_MAX = 40000
# 历史分析专用，默认采用删除前的冻结参数。
PROPOSED_PARAMS = None
USE_MULTIPROCESSING = True
MAX_WORKERS = 60
RESULTS_DIR = "experiments/results/formal_comparison_p1"
SKIP_COMPLETED = True
HV_REFERENCE_POINT = (1.1, 1.1)
SAVE_CONVERGENCE = True
CONVERGENCE_INTERVAL_FE = 2000
PLOT_INSTANCES = ["WIPHFSP_S1_P1_B1"]
MAKE_FIGURES = True
# 新增算法运行时可选 SELECTED_ALGORITHMS=["nsga2","moead","spea2","mpmoga"]。
EXTERNAL_PARAMETERS = {
    "nsga2": dict(population_size=100,crossover_probability=.9,mutation_probability=.1),
    "moead": dict(population_size=100,crossover_probability=.9,mutation_probability=.1,
                  neighborhood_size=20,neighborhood_mating_probability=.9,max_replacements=2),
    "spea2": dict(population_size=100,archive_size=100,crossover_probability=.9,mutation_probability=.1),
    "mpmoga": dict(makespan_population_size=105,shortage_population_size=105,archive_size=210,
                   crossover_probability=.9,mutation_probability=.1),
}
# ================== 用户配置区结束 ==================

SCHEMA = "wip-formal-v1"
TOL = 1e-12  # 目标值跨度的绝对容差，两个指标使用同一规则
HASH_SEED = "0"
FIELDS = ("pm_specialized_kind", "ps_specialized_kind",
          "pm_archive_guidance_enabled", "ps_archive_guidance_enabled")
# 外部算法扩展时需注册模块、类、参数、身份和源码文件，
# 并提供满足相同运行、回调与档案接口约定的适配器。
# 仅用于验证历史文件的身份，禁止据此导入或调度。
HISTORICAL_IDENTITIES = {
    "full": ("wip_graph_dual_population", "WIPGraphDualPopulation", "HLNS_FULL", ("MGS", "HLNS", True, False)),
    "wo_mgs": ("wip_graph_dual_population_wo_mgs", "WIPGraphDualPopulationWithoutMGS", "HLNS_WO_MGS", ("BasicMutation", "HLNS", True, False)),
    "wo_hlns": ("wip_graph_dual_population_wo_hlns", "WIPGraphDualPopulationWithoutHLNS", "HLNS_WO_HLNS", ("MGS", "BasicMutation", True, False)),
    "wo_ac": ("wip_graph_dual_population_wo_ac", "WIPGraphDualPopulationWithoutAC", "HLNS_WO_AC", ("MGS", "HLNS", False, False)),
}


LEGACY_ALGORITHMS = frozenset(HISTORICAL_IDENTITIES)
HISTORICAL_HASHES = {
    "src/algorithms/wip_graph_dual_population.py": "c24d2b5b3e8c986d789f09048da28dfdc4431b797a11704af3360ff147bf6383",
    "src/algorithms/wip_graph_dual_population_wo_ac.py": "6fa2e81ceccd670ae75662a55ca09f574155cce25a22635ab03039e080c01194",
    "src/algorithms/wip_graph_dual_population_wo_hlns.py": "eea41234ad6cb0782acf58f01a21ee652ce973bddb93ae24b97670db8e9d1497",
    "src/algorithms/wip_graph_dual_population_wo_mgs.py": "c845ea0e0947790eae1e5c5de74b890a2bbd858f279206e05790d3208179be10"
}
EXTERNAL_REGISTRY = {
    "nsga2": ("nsga2","NSGAII","NSGA_II",()),
    "moead": ("moead","MOEAD","MOEAD",()),
    "spea2": ("spea2","SPEA2","SPEA2",()),
    "mpmoga": ("mpmoga","MPMOGA","MPMOGA",()),
}

MEMETIC_MODULE = "wip_dual_population_memetic"
MEMETIC_VERSION = "WIP_DUAL_POPULATION_MEMETIC_V1.1"
# 模块、算法类、返回结果版本、除 Full 及自身以外的算法源码依赖。
MEMETIC_REGISTRY = {
    "memetic_full": (MEMETIC_MODULE, "Memetic", MEMETIC_VERSION, ()),
    "memetic_wo_mgs": (MEMETIC_MODULE+"_wo_mgs", "WithoutMGS", MEMETIC_VERSION+"_WO_MGS", ("_memetic_random",)),
    "memetic_wo_sgs": (MEMETIC_MODULE+"_wo_sgs", "WithoutSGS", MEMETIC_VERSION+"_WO_SGS", ("_memetic_random",)),
    "memetic_wo_ac": (MEMETIC_MODULE+"_wo_ac", "WithoutAC", MEMETIC_VERSION+"_WO_AC", ()),
    "memetic_wo_dp": (MEMETIC_MODULE+"_wo_dp", "WithoutDP", MEMETIC_VERSION+"_WO_DP", (MEMETIC_MODULE+"_wo_ac",)),
}
REGISTRY = {**MEMETIC_REGISTRY, **EXTERNAL_REGISTRY}
DISPLAY_NAMES = {"memetic_full": "Full", "memetic_wo_mgs": "WO-MGS", "memetic_wo_sgs": "WO-SGS",
                 "memetic_wo_ac": "WO-AC", "memetic_wo_dp": "WO-DP"}


# 启动时只读保存源码哈希，防止长期运行的工作进程将磁盘上的新哈希
# 错配给已导入的旧优化器代码；此处不包含分析代码。
STARTUP_SOURCE_HASHES = {
    str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
    for directory in (ROOT/"src/algorithms", ROOT/"src/solution")
    for p in directory.glob("*.py")
}


def utc():
    return datetime.now(timezone.utc).isoformat()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False,
                                     separators=(",", ":")).encode()).hexdigest()


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def resolve(path):
    return (ROOT / path).resolve()


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with tmp.open("w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def dimensions(name):
    m = re.fullmatch(r"WIPHFSP_(S[1-8])_(P[1-4])_(B[1-3])", name)
    if not m:
        raise ValueError(f"Invalid instance name: {name}")
    return dict(zip(("size", "profile", "buffer"), m.groups()))


def points(values, nonnegative=False):
    if not isinstance(values, (list, tuple)) or not values:
        raise ValueError("Empty or invalid objective archive")
    out = []
    for p in values:
        if not isinstance(p, (list, tuple)) or len(p) != 2:
            raise ValueError("Objectives must be pairs")
        if any(type(v) not in (int, float) or not math.isfinite(v) for v in p):
            raise ValueError("Nonfinite/nonnumeric objectives")
        if nonnegative and min(p) < 0:
            raise ValueError("Negative physical objective")
        out.append(tuple(p))
    return out


def nondominated(values):
    ordered = sorted(set(points(values)))
    front, best = [], math.inf
    for x, y in ordered:
        if y < best:
            front.append((x, y))
            best = y
    return front


def compute_hv(values, reference=HV_REFERENCE_POINT):
    """计算归一化目标空间中二维矩形并集的精确面积，不再除以 1.21。"""
    values = points(values)
    rx, ry = points([reference])[0]
    eligible = [p for p in values if p[0] < rx and p[1] < ry]
    if not eligible:
        return 0.0
    area, previous = 0.0, ry
    for x, y in nondominated(eligible):
        area += (rx-x)*(previous-y)
        previous = y
    if not math.isfinite(area):
        raise ValueError("Nonfinite HV")
    return area


def compute_igd(values, reference):
    a, r = points(values), points(reference)
    result = st.mean(min(math.dist(z, p) for p in a) for z in r)
    if not math.isfinite(result):
        raise ValueError("Nonfinite IGD")
    return result


def bounds_for(values):
    a = points(values, True)
    lo = [min(p[j] for p in a) for j in range(2)]
    hi = [max(p[j] for p in a) for j in range(2)]
    return {"min": lo, "max": hi, "degenerate": [hi[j]-lo[j] <= TOL for j in range(2)],
            "absolute_span_tolerance": TOL}


def normalize(values, bounds):
    # 不裁剪归一化结果；退化维度使用分母 1，保留中间快照的目标偏移，
    # 同时使最终档案中的恒定目标值映射到零。
    return [tuple((v-bounds["min"][j]) / (1.0 if bounds["degenerate"][j]
                    else bounds["max"][j]-bounds["min"][j]) for j, v in enumerate(p))
            for p in points(values, True)]


def validate_instance(path):
    data = json.loads(path.read_text())
    operations, buffers = data["operations"], data["buffers"]
    if not isinstance(operations, dict) or not operations or not isinstance(buffers, dict):
        raise ValueError(f"Invalid instance: {path}")
    for b in buffers.values():
        if type(b.get("capacity")) is not int or b["capacity"] < 1:
            raise ValueError(f"Invalid buffer capacity: {path}")
        if not 0 <= b.get("low_wip", 0) <= b["capacity"]:
            raise ValueError(f"Invalid low_wip: {path}")
    for ops in operations.values():
        if not isinstance(ops, list) or not ops:
            raise ValueError(f"Invalid operations: {path}")
        for i, op in enumerate(ops):
            if not isinstance(op.get("machines"), dict) or not op["machines"]:
                raise ValueError(f"Missing machines: {path}")
            if any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in op["machines"].values()):
                raise ValueError(f"Invalid processing time: {path}")
            for key in ("buffer_in", "buffer_out"):
                if key not in op or (op[key] is not None and op[key] not in buffers):
                    raise ValueError(f"Invalid {key}: {path}")
            if op["buffer_in"] != (None if i == 0 else ops[i-1]["buffer_out"]):
                raise ValueError(f"Broken buffer chain: {path}")
    return data


def unique(values, name):
    if not values or len(values) != len(set(values)):
        raise ValueError(f"{name} must be nonempty and unique")


def checkpoints(fe, interval):
    return sorted(set(range(interval, fe+1, interval)) | {fe})


def memetic_parameters(checks):
    """离线预检与 V1.1 Config 保持相同的取值约束，不导入优化器。"""
    p = dict(MEMETIC_PARAMETERS)
    if set(p) != {"N", "p_c", "p_m", "rho_LS", "B_LS", "T_stag"}:
        raise ValueError("V1.1 参数缺失或未知")
    if any(type(p[k]) is not int or p[k] < 1 for k in ("N", "B_LS", "T_stag")) or p["N"] % 2:
        raise ValueError("N 须为正偶数，B_LS 和 T_stag 须为正整数")
    if any(type(p[k]) not in (int, float) or not 0 <= p[k] <= 1 for k in ("p_c", "p_m", "rho_LS")):
        raise ValueError("V1.1 概率或精修比例越界")
    if FE_MAX < 2*p["N"] or (checks and checks[0] < 2*p["N"]):
        raise ValueError("FE 预算或首个快照早于 2N 初始化结束")
    return p


def historical_parameters(algorithms, checks):
    params = dict(N=10, p_mut=0.35, rho=0.95, T_coop=3)
    params.update(PROPOSED_PARAMS or {})
    if params.get("N_A") is None:
        params["N_A"] = 2*params["N"]
    if set(params) != {"N", "N_A", "p_mut", "rho", "T_coop"}:
        raise ValueError("Unexpected proposed parameters")
    if any(type(params[k]) is not int for k in ("N", "N_A", "T_coop")):
        raise ValueError("Integer population required")
    if params["N"] < 1 or params["N_A"] < 2 or params["T_coop"] < 1:
        raise ValueError("Invalid population/cooperation parameters")
    if not 0 <= params["p_mut"] <= 1 or not 0 < params["rho"] <= 1:
        raise ValueError("Invalid probability")
    n = 2*params["N"]
    if algorithms & LEGACY_ALGORITHMS and (FE_MAX < n or any(k < n or (k != FE_MAX and k % n) for k in checks)):
        raise ValueError("Checkpoint must coincide with a real archive update (multiple of 2*N, or final FE)")
    return params


def setup():
    run_algs = list(SELECTED_ALGORITHMS)
    analysis_algs = list(ANALYSIS_ALGORITHMS if ANALYSIS_ALGORITHMS is not None else run_algs)
    for values, allowed in ((run_algs, REGISTRY.keys()),
                            (analysis_algs, REGISTRY.keys() | LEGACY_ALGORITHMS)):
        unique(values, "algorithms")
        if set(values) - allowed:
            raise ValueError("Unknown algorithm registry key")
    unique(SEEDS, "seeds")
    if any(type(s) is not int or s < 0 for s in SEEDS):
        raise ValueError("Seeds must be nonnegative integers")
    if type(MAX_WORKERS) is not int or MAX_WORKERS < 1:
        raise ValueError("MAX_WORKERS must be positive")
    if tuple(HV_REFERENCE_POINT) != (1.1, 1.1):
        raise ValueError("Formal HV reference must be (1.1,1.1)")
    directory, output = resolve(INSTANCE_DIR), resolve(RESULTS_DIR)
    allowed = ROOT / "experiments/results/formal_comparison_p1"
    # 测试可使用仓库外的临时目录，但不得写入仓库中的历史实验结果目录。
    if output == ROOT or ROOT in output.parents:
        if output != allowed and allowed not in output.parents:
            raise ValueError("Repository output must be inside formal_comparison_p1")
    available = sorted(directory.glob("*.json"))
    if SELECTED_INSTANCES is None:
        if len(available) != EXPECTED_INSTANCE_COUNT:
            raise ValueError(f"Expected {EXPECTED_INSTANCE_COUNT} instances, got {len(available)}")
        names = [p.stem for p in available]
        expected = {f"WIPHFSP_S{s}_P{p}_B{b}" for s,p,b in itertools.product(range(1,9),range(1,5),range(1,4))}
        if set(names) != expected:
            raise ValueError("Full benchmark must cover all 8x4x3 names")
    else:
        names = sorted(n.removesuffix(".json") for n in SELECTED_INSTANCES)
        unique(names, "instances")
    algorithms = set(run_algs + analysis_algs)
    memetic = algorithms & MEMETIC_REGISTRY.keys()
    if memetic and algorithms & LEGACY_ALGORITHMS:
        raise ValueError("禁止混合新版 P1 与旧版 HLNS 结果")
    if any(type(x) is not int or x < 1 for x in (FE_MAX, CONVERGENCE_INTERVAL_FE)):
        raise ValueError("FE 和快照间隔须为正整数")
    checks = checkpoints(FE_MAX, CONVERGENCE_INTERVAL_FE) if SAVE_CONVERGENCE else []
    params = memetic_parameters(checks) if memetic else historical_parameters(algorithms, checks)
    inputs = {}
    for n in names:
        dimensions(n)
        path = directory/f"{n}.json"
        data = validate_instance(path)
        if memetic:
            meta = data["meta"]["benchmark"]
            if (meta["cell_id"] != n.removeprefix("WIPHFSP_") or
                    len(data["operations"]) != meta["n_jobs"] or
                    any(len(ops) != meta["n_stages"] for ops in data["operations"].values())):
                raise ValueError(f"实例元数据与文件名不符 {n}")
            for buf in data["buffers"].values():
                low = max(1, (buf["capacity"]+2)//3)
                if buf.get("low_wip", low) != low:
                    raise ValueError(f"缓冲库存参考水平与 P1 评价器不一致 {n}")
            if any(type(t) is not int for ops in data["operations"].values()
                   for op in ops for t in op["machines"].values()):
                raise ValueError(f"V1.1 要求整数加工时间 {n}")
            inputs[n] = file_hash(path)
    validate_external_parameters(run_algs+analysis_algs, FE_MAX)
    return {"external_parameters": EXTERNAL_PARAMETERS, "external_snapshot_interval_fe": CONVERGENCE_INTERVAL_FE, "instance_dir": str(directory), "output": str(output), "instances": names,
            "subset": SELECTED_INSTANCES is not None, "seeds": list(SEEDS), "parameters": params,
            "fe_max": FE_MAX, "checkpoints": checks, "run_algorithms": run_algs,
            "analysis_algorithms": analysis_algs, "hash_seed": HASH_SEED,
            "execution": {"multiprocessing": USE_MULTIPROCESSING, "max_workers": MAX_WORKERS},
            "registry": {a: REGISTRY[a] for a in sorted(algorithms) if a in REGISTRY},
            "memetic_sources": {a: memetic_sources(a) for a in sorted(memetic)},
            "memetic_inputs": inputs}


def tasks(config, algorithms):
    return [{"algorithm": a, "instance": n, "seed": s} for n in config["instances"]
            for a in algorithms for s in config["seeds"]]


def source_identity(task, config):
    if task["algorithm"] in MEMETIC_REGISTRY:
        return memetic_identity(task, config)
    if task["algorithm"] not in LEGACY_ALGORITHMS:
        return external_identity(task, config)
    module, cls, variant, mechanisms = HISTORICAL_IDENTITIES[task["algorithm"]]
    sources = {"src/algorithms/wip_graph_dual_population.py", f"src/algorithms/{module}.py"}
    sources.update(str(p.relative_to(ROOT)) for p in (ROOT/"src/solution").glob("*.py"))
    hashes = {p: HISTORICAL_HASHES[p] if p in HISTORICAL_HASHES else file_hash(ROOT/p) for p in sorted(sources)}
    if any(HISTORICAL_HASHES.get(p, STARTUP_SOURCE_HASHES.get(p)) != h for p,h in hashes.items()):
        raise ValueError("Optimizer source changed after runner startup; restart before proceeding")
    return {"schema": SCHEMA, **task, "class": f"src.algorithms.{module}.{cls}",
            "variant": variant, "mechanisms": dict(zip(FIELDS, mechanisms)),
            "parameters": {**config["parameters"], "FE_max": config["fe_max"], "seed": task["seed"]},
            "checkpoints": config["checkpoints"], "hash_seed": config["hash_seed"],
            "sources": hashes,
            "instance_sha256": file_hash(Path(config["instance_dir"])/f"{task['instance']}.json")}


def raw_path(task, config):
    return Path(config["output"])/"raw"/task["instance"]/task["algorithm"]/f"seed_{task['seed']}.json"


def validate_record(record, identity, instance_dir=None):
    if identity["algorithm"] in MEMETIC_REGISTRY:
        return validate_memetic_record(record, identity, instance_dir)
    if identity["algorithm"] not in LEGACY_ALGORITHMS:
        return validate_external_record(record, identity)
    payload = {k:v for k,v in record.items() if k != "payload_sha256"}
    if record.get("payload_sha256") != digest(payload):
        raise ValueError("Result payload checksum mismatch")
    if record["identity"] != identity or record["fingerprint"] != digest(identity):
        raise ValueError("Task/source/parameter identity conflict; preserve old results and use a new directory")
    if type(record["actual_fe"]) is not int or record["actual_fe"] != identity["parameters"]["FE_max"]:
        raise ValueError("Actual FE mismatch")
    if record["actual_parameters"] != identity["parameters"]:
        raise ValueError("Actual algorithm parameters mismatch")
    final = points(record["final_archive"], True)
    if set(nondominated(final)) != set(final) or record["archive_size"] != len(final) or len(final) > identity["parameters"]["N_A"]:
        raise ValueError("Invalid final archive")
    if not math.isfinite(record["runtime_seconds"]) or record["runtime_seconds"] < 0 or not record["completed_utc"]:
        raise ValueError("Invalid runtime/completion metadata")
    if record["mechanisms"] != identity["mechanisms"] or record["algorithm_variant"] != identity["variant"]:
        raise ValueError("Mechanism identity mismatch")
    for key, value in identity["mechanisms"].items():
        if record["diagnostics"].get(key) != value:
            raise ValueError("Diagnostic mechanism mismatch")
    if record["diagnostics"].get("algorithm_variant") != identity["variant"]:
        raise ValueError("Diagnostic variant mismatch")
    d = record["diagnostics"]
    generated = 0
    for side in ("pm_moves", "ps_moves"):
        for counts in d[side].values():
            if any(type(counts[k]) is not int or counts[k] < 0 for k in ("generated", "accepted")) or counts["accepted"] > counts["generated"]:
                raise ValueError("Invalid move statistics")
            generated += counts["generated"]
    if generated != record["actual_fe"] - 2*identity["parameters"]["N"]:
        raise ValueError("Diagnostic evaluation count mismatch")
    if identity["algorithm"] == "wo_ac" and d["cooperation"]["pm_attempts"]:
        raise ValueError("Disabled AC used")
    if identity["algorithm"] == "wo_mgs" and any(d["pm_moves"][k]["generated"] for k in ("machine_priority", "machine_reassign")):
        raise ValueError("Disabled MGS used")
    if identity["algorithm"] == "wo_hlns" and (d["ps_moves"]["hlns_joint"]["generated"] or d["hlns"]["hlns_calls"]):
        raise ValueError("Disabled H-LNS used")
    snapshots = record["convergence"]
    if [s["fe"] for s in snapshots] != identity["checkpoints"]:
        raise ValueError("Missing/misaligned convergence checkpoints")
    for snap in snapshots:
        a = points(snap["archive"], True)
        if type(snap["fe"]) is not int or snap["archive_size"] != len(a) or set(nondominated(a)) != set(a):
            raise ValueError("Invalid convergence archive")
    if snapshots and snapshots[-1]["archive"] != record["final_archive"]:
        raise ValueError("Final checkpoint/archive mismatch")


def load_record(task, config):
    record = json.loads(raw_path(task, config).read_text())
    validate_record(record, source_identity(task, config), config["instance_dir"])
    return record


def run_task(task, config):
    if task["algorithm"] in MEMETIC_REGISTRY:
        return run_memetic_task(task, config)
    if task["algorithm"] not in REGISTRY:
        raise ValueError("旧算法仅支持历史结果分析")
    return run_external_task(task, config)


@contextmanager
def run_lock(root):
    root.mkdir(parents=True, exist_ok=True)
    lock = root/".session.lock"
    try:
        with lock.open("x") as f:
            import socket
            json.dump({"pid": os.getpid(), "host": socket.gethostname(), "started_utc": utc()}, f)
    except FileExistsError:
        raise RuntimeError(f"Directory locked: {lock}. Read its PID/host and verify old processes exited before moving the lock.")
    try:
        yield
    finally:
        lock.unlink(missing_ok=True)


def run_mode(config):
    if set(config["run_algorithms"]) - REGISTRY.keys():
        raise ValueError("运行集合含已退役或未注册算法")
    root = Path(config["output"])
    with run_lock(root):
        batch = tasks(config, config["run_algorithms"])
        pending, statuses = [], []
        # 启动任何优化任务前，先检查全部已有结果文件。
        for task in batch:
            if raw_path(task, config).exists():
                load_record(task, config)
                if not SKIP_COMPLETED:
                    raise FileExistsError("SKIP_COMPLETED=False cannot overwrite existing data; choose a new output directory")
                statuses.append({**task, "status": "skipped"})
            else:
                pending.append(task)
        # 各批次配置仅追加保存，config.json 则记录最近一次批次的配置。
        atomic_json(root/"config.json", config)
        atomic_json(root/"configs"/f"{digest(config)}.json", config)
        def progress():
            counts = Counter(x["status"] for x in statuses)
            state = {"updated_utc": utc(), "expected": len(batch), "remaining": len(batch)-len(statuses),
                     "counts": dict(counts), "tasks": statuses, "batch": config}
            atomic_json(root/"manifest.json", state)
            print(f"Completed {len(statuses)}/{len(batch)} | completed={counts['completed']} "
                  f"skipped={counts['skipped']} failed={counts['failed']} remaining={state['remaining']}", flush=True)
        print(f"{'SUBSET' if config['subset'] else 'FULL 96-instance'} batch: {len(batch)} tasks, "
              f"planned FE={len(batch)*config['fe_max']}", flush=True)
        progress()
        if USE_MULTIPROCESSING and pending:
            with ProcessPoolExecutor(max_workers=MAX_WORKERS, mp_context=get_context("spawn")) as pool:
                futures = {pool.submit(run_task,t,config): t for t in pending}
                try:
                    for f in as_completed(futures):
                        statuses.append(f.result())
                        progress()
                except BaseException:
                    for f in futures:
                        f.cancel()
                    atomic_json(root/"pool_failure.json", {"error": traceback.format_exc(), "utc": utc()})
                    raise
        else:
            for task in pending:
                statuses.append(run_task(task,config))
                progress()
        atomic_json(root/"manifests"/f"{time.time_ns()}.json", {"batch": config, "tasks": statuses})
        if any(s["status"] == "failed" for s in statuses):
            raise RuntimeError("Tasks failed; see manifest.json. Valid results preserved.")


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sample_sd(values):
    return st.stdev(values) if len(values) > 1 else None


def summarize(rows, keys, metrics, level):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    output = []
    for key, group in sorted(groups.items()):
        row = dict(zip(keys,key))
        row.update(n=len(group), sd_level=level)
        for metric in metrics:
            values = [r[metric] for r in group]
            row.update({f"mean_{metric}": st.mean(values), f"sample_sd_{metric}": sample_sd(values),
                        f"median_{metric}": st.median(values)})
        output.append(row)
    return output


def analyze_mode(config):
    records, invalid = [], []
    for task in tasks(config, config["analysis_algorithms"]):
        try:
            # 原始记录含逐代日志和档案编码，完整校验后只留离线指标所需字段。
            record = load_record(task, config)
            records.append((task, {k: record[k] for k in (
                "fingerprint", "final_archive", "archive_size", "actual_fe", "runtime_seconds", "convergence")}))
        except Exception as exc:
            invalid.append({**task,"error": str(exc)})
    if invalid:
        # 数据不完整时，不输出部分任务的正式评价指标。
        atomic_json(Path(config["output"])/"analysis_validation_errors.json", {"invalid_or_missing": invalid})
        raise ValueError(f"Analysis incomplete: {len(invalid)} tasks. See analysis_validation_errors.json")
    metadata = {"schema": SCHEMA, "algorithms": config["analysis_algorithms"],
                "instances": config["instances"], "seeds": config["seeds"], "subset": config["subset"],
                "run_fingerprints": [r["fingerprint"] for _,r in records],
                "raw_content_hashes": [file_hash(raw_path(t,config)) for t,_ in records],
                "reference_point": HV_REFERENCE_POINT, "tolerance": TOL,
                "degenerate_rule": "unit denominator; no clipping", "analysis_source": file_hash(__file__),
                "igd_reference": "empirical union nondominated final archives, not true optimal front"}
    evaluation_id = digest(metadata)[:20]
    folder = Path(config["output"])/"analysis"/evaluation_id
    folder.mkdir(parents=True, exist_ok=True)
    atomic_json(folder/"evaluation_config.json", metadata)
    bounds, references, rows, convergence = {}, {}, [], []
    for name in config["instances"]:
        subset = [(t,r) for t,r in records if t["instance"] == name]
        union = [p for _,r in subset for p in r["final_archive"]]
        b = bounds_for(union)
        ref = nondominated(union)
        nr = normalize(ref,b)
        bounds[name] = b
        references[name] = {"raw": ref,"normalized": nr}
        for task, record in subset:
            a = record["final_archive"]
            norm = normalize(a,b)
            rows.append({**task, **dimensions(name), "hv": compute_hv(norm), "igd": compute_igd(norm,nr),
                         "best_makespan": min(p[0] for p in a), "best_shortage": min(p[1] for p in a),
                         "archive_size": len(a), "actual_fe": record["actual_fe"], "runtime_seconds": record["runtime_seconds"]})
            for snap in record["convergence"]:
                norm = normalize(snap["archive"],b)
                convergence.append({**task,"fe": snap["fe"], "hv": compute_hv(norm), "igd": compute_igd(norm,nr),
                                    "archive_size": snap["archive_size"],
                                    "outside_unit_points": sum(any(v < 0 or v > 1 for v in p) for p in norm),
                                    "outside_hv_reference_points": sum(any(v > 1.1 for v in p) for p in norm)})
    instance = summarize(rows,["instance","algorithm"],["hv","igd"],"seeds within instance")
    means = [{"algorithm": r["algorithm"],"instance": r["instance"],**dimensions(r["instance"]),
              "hv": r["mean_hv"],"igd": r["mean_igd"]} for r in instance]
    overall = summarize(means,["algorithm"],["hv","igd"],"instance means")
    groups = []
    for dim in ("size","profile","buffer"):
        for row in summarize(means,["algorithm",dim],["hv","igd"],"instance means"):
            value = row.pop(dim)
            groups.append({"dimension": dim,"group":value,**row})
    cs = summarize(convergence,["instance","algorithm","fe"],["hv","igd"],"seeds within instance")
    atomic_json(folder/"normalization_bounds.json", bounds)
    atomic_json(folder/"reference_fronts.json", references)
    for filename,data in (("run_metrics",rows),("instance_summary",instance),("overall_summary",overall),
                          ("group_summary",groups),("convergence_runs",convergence),("convergence_summary",cs)):
        write_csv(folder/f"{filename}.csv",data)
    if MAKE_FIGURES:
        plot_results(config,evaluation_id,records,rows,cs,overall)
    atomic_json(Path(config["output"])/"analysis"/"latest.json", {"evaluation_id": evaluation_id,"directory":str(folder)})
    print(f"Analysis ({'SUBSET' if config['subset'] else '96 instances'}) saved: {folder}")
    return folder


def plot_results(config, evaluation_id, records, rows, convergence, overall):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    folder = Path(config["output"])/"figures"/evaluation_id
    for sub in ("comparisons","pareto_fronts","convergence"):
        (folder/sub).mkdir(parents=True,exist_ok=True)
    def save(fig,path):
        fig.tight_layout()
        fig.savefig(path.with_suffix(".png"),dpi=160)
        fig.savefig(path.with_suffix(".pdf"))
        plt.close(fig)
    for metric in ("hv","igd"):
        fig,ax = plt.subplots()
        ax.bar([DISPLAY_NAMES.get(r["algorithm"], r["algorithm"]) for r in overall],
               [r["mean_"+metric] for r in overall])
        ax.set_ylabel(metric.upper()+" (equal instance weight)")
        save(fig,folder/"comparisons"/metric)
    for name in PLOT_INSTANCES:
        if name not in config["instances"]:
            continue
        fig,ax = plt.subplots()
        for alg in config["analysis_algorithms"]:
            a = nondominated([p for t,r in records if t["instance"]==name and t["algorithm"]==alg for p in r["final_archive"]])
            ax.plot([p[0] for p in a],[p[1] for p in a],"o-",label=DISPLAY_NAMES.get(alg, alg))
        ax.set(xlabel="Makespan",ylabel="Shortage",title=name+" (union of seeds)")
        ax.legend()
        save(fig,folder/"pareto_fronts"/name)
        for metric in ("hv","igd"):
            fig,ax = plt.subplots()
            for alg in config["analysis_algorithms"]:
                a = sorted((r for r in convergence if r["instance"]==name and r["algorithm"]==alg),key=lambda r:r["fe"])
                if not a:
                    continue
                x=[r["fe"] for r in a]; y=[r["mean_"+metric] for r in a]
                sd=[r["sample_sd_"+metric] or 0 for r in a]
                ax.plot(x,y,label=DISPLAY_NAMES.get(alg, alg))
                ax.fill_between(x,[v-s for v,s in zip(y,sd)],[v+s for v,s in zip(y,sd)],alpha=.15)
            ax.set(xlabel="FE",ylabel=metric.upper(),title=name+" (mean ± sample SD)")
            if ax.lines:
                ax.legend()
            save(fig,folder/"convergence"/f"{name}_{metric}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode",choices=("check","run","analyze","all"),default=MODE)
    args = parser.parse_args()
    if args.mode in ("run","all") and os.environ.get("PYTHONHASHSEED") != HASH_SEED:
        env = dict(os.environ,PYTHONHASHSEED=HASH_SEED)
        return subprocess.call([sys.executable,str(Path(__file__).resolve()),*sys.argv[1:]],env=env)
    config = setup()
    if args.mode == "check":
        batch = tasks(config, config["run_algorithms"])
        unique([raw_path(t, config) for t in batch], "result paths")
        existing = 0
        for task in batch:
            if raw_path(task, config).exists():
                load_record(task, config)
                existing += 1
            else:
                source_identity(task, config)
        print(f"只读预检通过，{len(batch)} 个任务，共 {len(batch)*config['fe_max']:,} FE")
        print(f"已有有效记录 {existing} 份，缺失 {len(batch)-existing} 份")
        print("运行集合", config["run_algorithms"], "结果目录", config["output"])
    if args.mode in ("run","all"):
        run_mode(config)
    if args.mode in ("analyze","all"):
        analyze_mode(config)
    return 0


# ==================== V1.1 原生档案及消融实验接口 ====================
def memetic_sources(algorithm):
    module, _, _, extra = MEMETIC_REGISTRY[algorithm]
    modules = {MEMETIC_MODULE, module, "comparison_common", *extra}
    paths = [f"src/algorithms/{name}.py" for name in sorted(modules)]
    paths.extend(["src/solution/encoder.py", "src/solution/decoder.py"])
    hashes = {p: file_hash(ROOT/p) for p in paths}
    if any(STARTUP_SOURCE_HASHES.get(p) != h for p, h in hashes.items()):
        raise ValueError("启动后 V1.1 源码发生变化")
    return hashes


def memetic_identity(task, config):
    a, name = task["algorithm"], task["instance"]
    module, cls, version, _ = MEMETIC_REGISTRY[a]
    sources = memetic_sources(a)
    instance_hash = file_hash(Path(config["instance_dir"])/f"{name}.json")
    if sources != config["memetic_sources"][a] or instance_hash != config["memetic_inputs"][name]:
        raise ValueError("V1.1 源码或实例与批次预检不一致")
    return {"schema": "wip-formal-memetic-v1.1", **task, "variant": version, "policy": "P1",
            "class": f"src.algorithms.{module}.{cls}",
            "parameters": {**config["parameters"], "FE_max": config["fe_max"], "seed": task["seed"]},
            "checkpoints": config["checkpoints"], "hash_seed": config["hash_seed"],
            "sources": sources, "instance_sha256": instance_hash}


def memetic_snapshots(diagnostics, checks):
    """与田口实验保持一致。代内检查点取截至该 FE 已经更新的最新原生档案。"""
    updates = iter(diagnostics["generations"])
    row = next(updates, None)
    at, archive = diagnostics["initial_fe"], diagnostics["initial"]
    snapshots = []
    for fe in checks:
        while row and row["end"] <= fe:
            at, archive = row["end"], row["after"]
            row = next(updates, None)
        if at > fe:
            raise ValueError("检查点早于初始化")
        snapshots.append(dict(fe=fe, archive_fe=at, archive_size=archive["size"], archive=archive["points"]))
    return snapshots


def memetic_fingerprint(value):
    # 与 V1.1 的编码和实例指纹一致，保留工件及机器的插入顺序。
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def validate_memetic_record(record, identity, instance_dir=None):
    """只读核对原生编码、评价轨迹与档案，分析和续跑均不调用优化器。"""
    from src.solution.encoder import Encoder

    if record.get("payload_sha256") != digest({k:v for k,v in record.items() if k != "payload_sha256"}):
        raise ValueError("V1.1 载荷校验和错误")
    if record["identity"] != identity or record["fingerprint"] != digest(identity):
        raise ValueError("V1.1 任务、参数或源码身份冲突")
    p, a, d = identity["parameters"], identity["algorithm"], record["diagnostics"]
    n, fe = p["N"], p["FE_max"]
    labels = "P" if a == "memetic_wo_dp" else "MS"
    size = 2*n // len(labels)
    if (record["actual_parameters"] != p or record["algorithm_variant"] != identity["variant"]
            or d["version"] != identity["variant"] or d["policy"] != "P1"
            or d["instance"] != identity["instance"] or d["seed"] != identity["seed"]
            or d["sources"] != {Path(k).name: v for k, v in identity["sources"].items()}
            or {**d["config"], "seed": d["seed"], "FE_max": d["FE_max"]} != p):
        raise ValueError("V1.1 实际算法、解码策略、参数或来源错误")
    if (type(record["actual_fe"]) is not int or record["actual_fe"] != fe or d["fe"] != fe
            or d["failures"] or d["initial_fe"] != 2*n or d["decodes"] + d["cache_hits"] != fe
            or any(type(d[k]) is not int or d[k] < 0 for k in ("fe", "decodes", "cache_hits", "failures"))):
        raise ValueError("V1.1 实际 FE 或解码次数错误")
    if record["runtime_seconds"] != d["runtime"] or not math.isfinite(d["runtime"]) or d["runtime"] < 0:
        raise ValueError("V1.1 耗时错误")
    datetime.fromisoformat(record["completed_utc"])
    path = resolve(instance_dir or INSTANCE_DIR)/f"{identity['instance']}.json"
    data = validate_instance(path)
    if (file_hash(path) != identity["instance_sha256"] or
            memetic_fingerprint([data["operations"], data["buffers"]]) != d["instance_hash"]):
        raise ValueError("V1.1 实例身份错误")
    native = record["native_state"]
    if (set(d["initialization"]) != set(labels) or set(native["final_population_points"]) != set(labels)
            or any(d["initialization"][s]["evaluated"] != size or
                   len(points(native["final_population_points"][s], True)) != size for s in labels)):
        raise ValueError("V1.1 种群结构或规模错误")
    enc = Encoder(data["operations"])
    members = native["final_archive"]
    unique([x["code"] for x in members], "原生档案编码")
    for x in members:
        enc.validate_os([tuple(gene) for gene in x["OS"]])
        enc.build_ms_map(x["MS"])
        if x["code"] != memetic_fingerprint([x["OS"], x["MS"]]):
            raise ValueError("原生档案编码指纹错误")
    final = points(record["final_archive"], True)
    if len(final) != record["archive_size"] or final != points([x["objectives"] for x in members], True):
        raise ValueError("输出与原生最终档案不一致")

    def check_archive(info):
        pts = points(info["points"], True)
        if (not len(pts) == info["size"] == info["distinct"] or len(pts) > n or
                pts != nondominated(pts) or info["extremes"] != [pts[0][0], pts[-1][1]]):
            raise ValueError("原生档案重复、受支配、容量或端点错误")

    expected = {"M": {"G1-OS", "G1-MS"}, "S": {"N3", "N4-S2"}}
    if a in ("memetic_wo_mgs", "memetic_wo_sgs"):
        expected["M" if a == "memetic_wo_mgs" else "S"] = {"Random-OS", "Random-MS"}
    if labels == "P":
        expected = {"P": expected["M"] | expected["S"]}
    at, previous = d["initial_fe"], d["initial"]
    check_archive(previous)
    for gen, row in enumerate(d["generations"], 1):
        used = 0
        if (row["generation"] != gen or row["start"] != at or row["before"] != previous
                or row["order"] != (labels if gen % 2 else labels[::-1])
                or len(row["contributions"]) != len(labels)
                or (set(row) & set("MSP")) - set(labels)):
            raise ValueError("代际状态或种群身份不连续")
        for s in labels:
            if s not in row:
                continue
            z = row[s]
            if (set(z["neighborhoods"]) != expected[s] or z["population_unique"] != size
                    or not 0 <= z["children"] <= size or not 0 <= z["local_fe"] <= z["local_objects"]*p["B_LS"]
                    or z["fe"] != z["children"] + z["local_fe"]
                    or z["local_fe"] != sum(h["evaluations"] for h in z["neighborhoods"].values())):
                raise ValueError("邻域身份、种群规模或逐代 FE 错误")
            if s == "P":
                plan = z["direction_selected"]
                if (sum(plan.values()) != z["selected"] or abs(plan["M"]-plan["S"]) > 1
                        or sum(z["direction_objects"].values()) != z["local_objects"]):
                    raise ValueError("WO-DP 精修分配错误")
            used += z["fe"]
        if (used <= 0 or used != row["fe"] or at + used != row["end"]
                or row["archive_input"] != previous["size"] + used
                or row["complete"] != all(row.get(s, {}).get("complete", False) for s in labels)
                or (not row["complete"] and row["end"] != fe)):
            raise ValueError("V1.1 逐代 FE 或档案输入不一致")
        if row["reconstruction"] and (a in ("memetic_wo_ac", "memetic_wo_dp") or row["end"] == fe):
            raise ValueError("禁止的档案重构")
        at, previous = row["end"], row["after"]
        check_archive(previous)
    if (at != fe or final != points(previous["points"]) or
            d["complete_generations"] != sum(g["complete"] for g in d["generations"]) or
            d["reconstruction_counts"] != {s: sum(s in g["reconstruction"] for g in d["generations"]) for s in labels}):
        raise ValueError("V1.1 末代档案、重构或代数错误")
    if record["convergence"] != memetic_snapshots(d, identity["checkpoints"]):
        raise ValueError("V1.1 收敛快照与实际档案更新不一致")


def run_memetic_task(task, config):
    try:
        if os.environ.get("PYTHONHASHSEED") != config["hash_seed"]:
            raise RuntimeError("需要 PYTHONHASHSEED=0")
        path = raw_path(task, config)
        if path.exists():
            raise FileExistsError(f"拒绝覆盖 {path}")
        identity = source_identity(task, config)
        module, cls, version, _ = MEMETIC_REGISTRY[task["algorithm"]]
        full = importlib.import_module("src.algorithms."+MEMETIC_MODULE)
        variant = importlib.import_module("src.algorithms."+module)
        if variant.VERSION != version or getattr(variant, cls).version != version:
            raise ValueError("算法版本与注册身份不符")
        data = validate_instance(Path(config["instance_dir"])/f"{task['instance']}.json")
        result = variant.run_memetic(data["operations"], data["buffers"], full.Config(**config["parameters"]),
                                      FE_max=config["fe_max"], seed=task["seed"], instance=task["instance"])
        native = {k: result.pop(k) for k in ("final_archive", "final_population_points")}
        final = [list(x["objectives"]) for x in native["final_archive"]]
        actual = {**result["config"], "FE_max": result["FE_max"], "seed": result["seed"]}
        record = dict(identity=identity, fingerprint=digest(identity), actual_parameters=actual,
                      actual_fe=result["fe"], algorithm_variant=result["version"], runtime_seconds=result["runtime"],
                      completed_utc=utc(), final_archive=final, archive_size=len(final), native_state=native,
                      convergence=memetic_snapshots(result, config["checkpoints"]), diagnostics=result,
                      runtime_environment=dict(python=sys.version, platform=sys.platform),
                      runner_source_sha256=file_hash(__file__))
        record["payload_sha256"] = digest(record)
        validate_record(record, source_identity(task, config), config["instance_dir"])
        if path.exists():
            raise FileExistsError(f"拒绝覆盖 {path}")
        atomic_json(path, record)
        return {**task, "status": "completed"}
    except Exception:
        return {**task, "status": "failed", "error": traceback.format_exc()}


def validate_external_parameters(algorithms, fe):
    """不导入优化器的配置检查；只接受已确认构造参数。"""
    for a in set(algorithms) & EXTERNAL_REGISTRY.keys():
        p=EXTERNAL_PARAMETERS[a]
        standard={'population_size','crossover_probability','mutation_probability'}
        allowed=(standard|{'neighborhood_size','neighborhood_mating_probability','max_replacements'} if a=='moead'
                 else standard|{'archive_size'} if a=='spea2' else
                 {'makespan_population_size','shortage_population_size','archive_size','crossover_probability','mutation_probability'} if a=='mpmoga' else standard)
        if set(p)!=allowed: raise ValueError(f'{a}: 构造参数缺失或未知')
        for k,v in p.items():
            if 'probability' in k:
                if type(v) not in (int,float) or not math.isfinite(v) or not 0<=v<=1: raise ValueError(k)
            elif type(v) is not int or v<1: raise ValueError(k)
        n=p.get('population_size',p.get('makespan_population_size',0)+p.get('shortage_population_size',0))
        if type(fe) is not int or fe<n: raise ValueError(f'{a}: FE不足初始化')
        if a=='moead' and (n<2 or not 2<=p['neighborhood_size']<=n): raise ValueError('MOEA/D邻域配置错误')


def external_identity(task,config):
    a=task['algorithm'];module,cls,variant,_=config['registry'][a]
    files=['src/algorithms/comparison_common.py','src/algorithms/comparison_operators.py',
           f'src/algorithms/{module}.py','src/solution/encoder.py','src/solution/decoder.py']
    hashes={p:file_hash(ROOT/p) for p in files}
    if any(STARTUP_SOURCE_HASHES.get(p)!=h for p,h in hashes.items()): raise ValueError('源码在启动后变化')
    return {'schema':'wip-formal-external-v1',**task,'class':f'src.algorithms.{module}.{cls}',
            'variant':variant,'parameters':{**config['external_parameters'][a],
                'FE_max':config['fe_max'],'seed':task['seed'],
                'snapshot_interval_fe':config['external_snapshot_interval_fe'] if config['checkpoints'] else config['fe_max']+1},
            'checkpoints':config['checkpoints'],'hash_seed':config['hash_seed'],'sources':hashes,
            'instance_sha256':file_hash(Path(config['instance_dir'])/f"{task['instance']}.json")}


def validate_external_record(r,identity):
    if r.get('payload_sha256')!=digest({k:v for k,v in r.items() if k!='payload_sha256'}): raise ValueError('载荷校验和错误')
    if r['identity']!=identity or r['fingerprint']!=digest(identity): raise ValueError('外部算法身份冲突')
    p=identity['parameters'];a=identity['algorithm']
    if r['actual_parameters']!=p or r['algorithm_variant']!=identity['variant']: raise ValueError('实际参数或身份不一致')
    if type(r['actual_fe']) is not int or r['actual_fe']!=p['FE_max']: raise ValueError('实际FE不一致')
    if type(r['runtime_seconds']) not in (int,float) or not math.isfinite(r['runtime_seconds']) or r['runtime_seconds']<0: raise ValueError('耗时非法')
    datetime.fromisoformat(r['completed_utc'])
    d=r['diagnostics']
    for k in ('evaluations','infeasible','crossovers','mutations'):
        if type(d[k]) is not int or d[k]<0: raise ValueError('诊断计数非法')
    if d['evaluations']!=r['actual_fe'] or d['infeasible']>d['evaluations']: raise ValueError('评价诊断不一致')
    if sum(d['infeasible_reasons'].values())!=d['infeasible']: raise ValueError('不可行诊断不一致')
    state=r['native_state'];pop=points(state['objectives'],True)
    capacity=p.get('archive_size',p.get('population_size'))
    if len(pop)>capacity: raise ValueError('原生状态容量超限')
    expected_size=p.get('population_size',p.get('makespan_population_size',0)+p.get('shortage_population_size',0))
    if a in ('nsga2','moead') and len(pop)!=expected_size: raise ValueError('最终种群规模错误')
    if a=='mpmoga':
        if state['population_sizes']!=[p['makespan_population_size'],p['shortage_population_size']]: raise ValueError('双种群规模错误')
        for k in ('ast_crossovers','ast_no_crossovers','aus_attempts','mutation_accepted'):
            if type(d[k]) is not int or d[k]<0: raise ValueError('AST/AUS诊断错误')
    if a=='moead':
        weights=[(i/(expected_size-1),1-i/(expected_size-1)) for i in range(expected_size)]
        if state['weights']!=[list(w) for w in weights]: raise ValueError('权重错误')
        neighborhoods=[sorted(range(expected_size),key=lambda j:(math.dist(w,weights[j]),j))[:p['neighborhood_size']] for w in weights]
        if state['neighborhoods']!=neighborhoods: raise ValueError('邻域错误')
        counts=d['replacement_counts']
        if len(counts)!=d['candidates'] or any(type(v) is not int or not 0<=v<=p['max_replacements'] for v in counts): raise ValueError('替换次数错误')
        if sum(counts)!=d['replacements'] or d['local_updates']+d['global_updates']!=d['candidates']: raise ValueError('分解更新诊断不一致')
    def valid_archive(values,size):
        ps=points(values,True)
        if len(ps)!=size or len(ps)!=len(set(ps)) or set(nondominated(ps))!=set(ps) or size>capacity: raise ValueError('原生档案非法')
    valid_archive(r['final_archive'],r['archive_size'])
    if set(nondominated(pop))!=set(map(tuple,r['final_archive'])): raise ValueError('最终输出不是原生状态非支配层')
    if [s['fe'] for s in r['convergence']]!=identity['checkpoints']: raise ValueError('快照FE缺失或重复')
    for s in r['convergence']:
        if type(s['fe']) is not int: raise ValueError('快照FE类型错误')
        valid_archive(s['archive'],s['archive_size'])
    if r['convergence'] and r['convergence'][-1]['archive']!=r['final_archive']: raise ValueError('最终快照不一致')


def run_external_task(task,config):
    """外部算法仅适配运行/记录接口，不调用Full专用诊断。"""
    if task['algorithm'] not in EXTERNAL_REGISTRY:
        raise ValueError("历史身份不能作为外部算法执行")
    try:
        if os.environ.get('PYTHONHASHSEED')!=config['hash_seed']: raise RuntimeError('需要PYTHONHASHSEED=0')
        path=raw_path(task,config)
        if path.exists(): raise FileExistsError(f'拒绝覆盖 {path}')
        identity=source_identity(task,config)
        module,clsname,variant,_=config['registry'][task['algorithm']]
        cls=getattr(importlib.import_module('src.algorithms.'+module),clsname)
        data=validate_instance(Path(config['instance_dir'])/f"{task['instance']}.json")
        started=time.perf_counter();engine=cls(data['operations'],data['buffers'],**identity['parameters'])
        if type(engine) is not cls or engine.algorithm_variant!=variant: raise ValueError('真实算法身份错误')
        actual={k:getattr(engine,k) for k in identity['parameters'] if k!='seed'};actual['seed']=task['seed']
        snapshots=[]
        def observe(state):
            if config['checkpoints']:
                snapshots.append({'fe':state.n_evaluations,'archive_size':len(state.A),
                                  'archive':[[x.makespan,x.shortage] for x in state.A]})
        archive=engine.run(diagnostic_callback=observe if config['checkpoints'] else None)
        if identity!=source_identity(task,config): raise ValueError('运行期间源码变化')
        native_pop=engine.population if task['algorithm'] in ('nsga2','moead') else engine.archive
        state={'objectives':[[x.makespan,x.shortage] for x in native_pop]}
        if task['algorithm']=='moead':state.update(weights=[list(w) for w in engine.weights],neighborhoods=engine.neighborhoods)
        if task['algorithm']=='mpmoga':state['population_sizes']=[len(engine.makespan_population),len(engine.shortage_population)]
        r={'identity':identity,'fingerprint':digest(identity),'actual_parameters':actual,
           'actual_fe':engine.n_evaluations,'algorithm_variant':variant,'runtime_seconds':time.perf_counter()-started,
           'completed_utc':utc(),'final_archive':[[x.makespan,x.shortage] for x in archive],
           'archive_size':len(archive),'convergence':snapshots,'diagnostics':engine.diagnostics,'native_state':state,
           'runtime_environment':{'python':sys.version,'platform':sys.platform},'runner_source_sha256':file_hash(__file__)}
        r['payload_sha256']=digest(r);validate_record(r,identity);atomic_json(path,r)
        return {**task,'status':'completed'}
    except Exception:
        return {**task,'status':'failed','error':traceback.format_exc()}


if __name__ == "__main__":
    raise SystemExit(main())
