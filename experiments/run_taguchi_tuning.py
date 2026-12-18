"""P1 双种群模因算法 L18 田口实验。run 只运行，plot 只读取本轮结果。"""
from __future__ import annotations

import argparse
import fcntl
import inspect
import json
import math
import os
import re
import statistics
import sys
import time
import traceback
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from itertools import combinations, product
from multiprocessing import get_context
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from experiments import run_formal_comparison as formal
from src.algorithms import wip_dual_population_memetic as mem
from src.solution.encoder import Encoder

# ==================== 用户配置区 ====================
MODE = "plot"                      # run 运行及续跑，plot 只分析和绘图
ROUND_NAME = "round3"            # 更改实验设计时请使用新轮次
MAX_WORKERS = 50                  # 可随时调整，不影响任务身份
FE_MAX = 40000
RECORD_INTERVAL = 2000
SEEDS = [0, 1, 2, 3, 4]
PARAMETER_LEVELS = {
    "N": [50, 100, 150],
    "p_c": [0.30, 0.60, 0.90],
    "p_m": [0.15, 0.50, 0.85],
    "rho_LS": [0.05, 0.10, 0.20],
    "B_LS": [2, 4, 6],
    "T_stag": [1, 3, 5],
}
INSTANCES = [
    "S1_P1_B1", "S1_P2_B2", "S1_P3_B3", "S1_P4_B1",
    "S4_P1_B2", "S4_P2_B2", "S4_P3_B1", "S4_P4_B3",
    "S8_P1_B3", "S8_P2_B1", "S8_P3_B2", "S8_P4_B3",
]
PLOT_METRIC = "HV"              # HV 或 IGD，每次只绘一张
PLOT_FONT = "Times New Roman"
PLOT_FORMAT = "pdf"             # pdf 矢量图或 png 600 dpi
# ================== 用户配置区结束 ==================

FACTORS = ("N", "p_c", "p_m", "rho_LS", "B_LS", "T_stag")
L18 = [
    [1,1,1,1,1,1], [1,2,2,2,2,2], [1,3,3,3,3,3],
    [2,1,1,2,2,3], [2,2,2,3,3,1], [2,3,3,1,1,2],
    [3,1,2,1,3,2], [3,2,3,2,1,3], [3,3,1,3,2,1],
    [1,1,3,3,2,2], [1,2,1,1,3,3], [1,3,2,2,1,1],
    [2,1,2,3,1,3], [2,2,3,1,2,1], [2,3,1,2,3,2],
    [3,1,3,2,3,1], [3,2,1,3,1,2], [3,3,2,1,2,3],
]
BASE = ROOT / "experiments/results/taguchi_memetic_v1"
DATA = ROOT / "data/final_benchmark/instances"
FILES = (mem, mem.encoder, mem.decoder, mem.comparison_common)
SCHEMA = "taguchi-memetic-p1-v1"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sources():
    return {Path(m.__file__).name: formal.file_hash(m.__file__) for m in FILES}


START_SOURCES = sources()


def metric_signature():
    # 仅绑定实际评价函数，正式脚本的进程数、路径等设置不影响续跑。
    return formal.digest([inspect.getsource(fn) for fn in (
        formal.points, formal.nondominated, formal.bounds_for, formal.normalize,
        formal.compute_hv, formal.compute_igd)])


def design(matrix, levels):
    require(len(matrix) == 18 and all(len(row) == 6 for row in matrix), "L18 必须为 18×6")
    require(set(levels) == set(FACTORS) and all(len(set(v)) == len(v) == 3
            for v in levels.values()), "每个因素必须有三个不同水平")
    columns = list(zip(*matrix))
    for name, col in zip(FACTORS, columns):
        require(all(type(x) is int for x in col) and Counter(col) == {1:6, 2:6, 3:6},
                f"{name} 水平频数错误")
    for i, j in combinations(range(6), 2):
        pairs = Counter(zip(columns[i], columns[j]))
        require(len(pairs) == 9 and set(pairs.values()) == {2},
                f"{FACTORS[i]} 与 {FACTORS[j]} 不正交")
    rows = {}
    for k, row in enumerate(matrix, 1):
        params = {f: levels[f][x-1] for f, x in zip(FACTORS, row)}
        mem.Config(**params)
        rows[f"{k:02}"] = params
    require(len({tuple(p.values()) for p in rows.values()}) == 18, "参数组合重复")
    return rows


def instance(name):
    dims = formal.dimensions(name)
    path = DATA / (name + ".json")
    data = formal.validate_instance(path)
    meta = data["meta"]["benchmark"]
    require(meta["cell_id"] == name.removeprefix("WIPHFSP_") and
            (meta["size_id"], meta["profile_id"], meta["tightness_id"]) ==
            (dims["size"], dims["profile"], dims["buffer"]) and
            len(data["operations"]) == meta["n_jobs"] and
            all(len(x) == meta["n_stages"] for x in data["operations"].values()),
            f"实例元数据不匹配 {name}")
    return data, dict(sha256=formal.file_hash(path),
                      content=mem.fingerprint([data["operations"], data["buffers"]]))


def configuration():
    names = ["WIPHFSP_" + n for n in INSTANCES]
    formal.unique(names, "实例")
    formal.unique(SEEDS, "种子")
    require(len(names) == 12 and len(SEEDS) == 5 and
            all(type(s) is int and s >= 0 for s in SEEDS), "需要12个实例和5个整数种子")
    for key, counts in (("size", {"S1":4, "S4":4, "S8":4}),
                        ("profile", dict.fromkeys(["P1","P2","P3","P4"], 3)),
                        ("buffer", dict.fromkeys(["B1","B2","B3"], 4))):
        require(Counter(formal.dimensions(n)[key] for n in names) == counts, f"{key} 分层错误")
    rows = design(L18, PARAMETER_LEVELS)
    require(type(FE_MAX) is int and type(RECORD_INTERVAL) is int and
            min(FE_MAX, RECORD_INTERVAL) >= 2*max(PARAMETER_LEVELS["N"]),
            "FE 预算及首个检查点必须覆盖所有组合的初始化")
    require(START_SOURCES == sources(), "源码在启动后发生变化")
    return dict(schema=SCHEMA, round=ROUND_NAME, matrix=L18, levels=PARAMETER_LEVELS,
                combinations=rows, instances={n: instance(n)[1] for n in names},
                seeds=SEEDS, FE_max=FE_MAX, interval=RECORD_INTERVAL,
                checkpoints=formal.checkpoints(FE_MAX, RECORD_INTERVAL),
                algorithm="WIPDualPopulationMemetic", version=mem.VERSION, policy="P1",
                objectives=["Makespan", "Shortage"], directions=["min", "min"],
                sources=START_SOURCES, hash_seed=formal.HASH_SEED,
                metric_sha256=metric_signature(),
                reference=list(formal.HV_REFERENCE_POINT), tolerance=formal.TOL)


def tasks(c):
    return list(product(c["combinations"], c["instances"], c["seeds"]))


def path_for(root, task):
    k, name, seed = task
    return root / "runs" / k / name / f"seed_{seed}.json"


def identity(c, task):
    k, name, seed = task
    return dict(round_sha256=formal.digest(c), combination=k, instance=name, seed=seed,
                instance_sha256=c["instances"][name]["sha256"], algorithm=c["algorithm"])


def snapshots(result, checkpoints):
    """代末档案为右连续阶梯函数。代内检查点只向过去查找。"""
    updates = iter(result["generations"])
    row = next(updates, None)
    at, archive = result["initial_fe"], result["initial"]
    out = []
    for fe in checkpoints:
        while row and row["end"] <= fe:
            at, archive = row["end"], row["after"]
            row = next(updates, None)
        require(at <= fe, "检查点早于首次建档")
        out.append(dict(fe=fe, archive_fe=at, archive_size=archive["size"],
                        archive=archive["points"]))
    return out


def diagnostics(result):
    rows = result["generations"]
    sides = {}
    for side, names in zip("MS", mem.NAMES):
        records = [r[side] for r in rows if side in r]
        sides[side] = dict(
            genetic_fe=sum(x["children"] for x in records),
            local_fe=sum(x["local_fe"] for x in records),
            objects=sum(x["local_objects"] for x in records),
            sources={key: sum(x["local_sources"][key] for x in records)
                     for key in ("parent", "child", "both")},
            neighborhoods={n: {k: sum(x["neighborhoods"][n][k] for x in records)
                               for k in ("evaluations", "updates")} for n in names},
            contributions=sum(r["contributions"]["MS".index(side)] for r in rows),
            introduced=sum(r["reconstruction"][side]["replaced"] for r in rows
                           if side in r["reconstruction"]))
    return dict(sides=sides, local_fraction=sum(s["local_fe"] for s in sides.values())/result["fe"],
                archive_size=len(result["final_archive"]),
                last_complete=rows[-1]["complete"] if rows else None)


def validate(record, c, task, enc):
    """只校验记录、编码及档案，不执行调度评价。"""
    k, name, seed = task
    require(record["payload_sha256"] == formal.digest(
        {a:b for a,b in record.items() if a != "payload_sha256"}), "记录校验和错误")
    require(record["identity"] == identity(c, task), "任务或轮次身份冲突")
    r = record["result"]
    params = c["combinations"][k]
    expected = dict(instance=name, seed=seed, config=params, version=c["version"],
                    instance_hash=c["instances"][name]["content"], policy="P1",
                    FE_max=c["FE_max"], fe=c["FE_max"], initial_fe=2*params["N"],
                    sources=c["sources"], failures=0)
    require(all(r[key] == value for key, value in expected.items()), "参数、源码、实例、策略或 FE 不符")
    require(all(type(r[key]) is int and r[key] >= 0 for key in
                ("fe","decodes","cache_hits","failures","seed")) and
            r["decodes"] + r["cache_hits"] == r["fe"] and
            math.isfinite(r["runtime"]) and r["runtime"] >= 0, "运行统计错误")
    def archive(values):
        pts = formal.points(values, True)
        require(len(pts) <= params["N"] and len(formal.nondominated(pts)) == len(pts),
                "档案超容量、重复或含被支配点")
        return pts

    points = archive([x["objectives"] for x in r["final_archive"]])
    formal.unique([x["code"] for x in r["final_archive"]], "最终档案编码")
    for x in r["final_archive"]:
        enc.validate_os([tuple(g) for g in x["OS"]])
        enc.build_ms_map(x["MS"])
        require(x["code"] == mem.fingerprint([x["OS"], x["MS"]]), "档案编码指纹错误")
    at, previous = r["initial_fe"], r["initial"]
    require(len(archive(previous["points"])) == previous["size"], "初始档案错误")
    for i, row in enumerate(r["generations"], 1):
        used = sum(row[s]["children"] + row[s]["local_fe"] for s in "MS" if s in row)
        require(row["generation"] == i and row["start"] == at and row["before"] == previous
                and used > 0 and used == row["fe"] == row["end"]-at, "逐代 FE 或档案不连续")
        at, previous = row["end"], row["after"]
        require(len(archive(previous["points"])) == previous["size"], "代末档案错误")
    require(at == r["fe"] and points == list(map(tuple, previous["points"])) and
            r["complete_generations"] == sum(g["complete"] for g in r["generations"]),
            "末代档案或代数不符")
    require(record["convergence"] == snapshots(r, c["checkpoints"]) and
            record["diagnostics"] == diagnostics(r), "快照或诊断不符")
    return points


def run_one(root, c, task):
    k, name, seed = task
    path = path_for(root, task)
    require(not path.exists(), f"拒绝覆盖 {path}")
    data, signature = instance(name)
    require(signature == c["instances"][name] and START_SOURCES == sources() == c["sources"]
            and os.environ.get("PYTHONHASHSEED") == c["hash_seed"], "运行环境或输入变化")
    r = mem.run_memetic(data["operations"], data["buffers"], mem.Config(**c["combinations"][k]),
                         FE_max=c["FE_max"], seed=seed, instance=name)
    record = dict(identity=identity(c, task), result=r, completed_utc=formal.utc(),
                  convergence=snapshots(r, c["checkpoints"]), diagnostics=diagnostics(r),
                  python=sys.version, platform=sys.platform, runner_sha256=formal.file_hash(__file__))
    record["payload_sha256"] = formal.digest(record)
    validate(record, c, task, Encoder(data["operations"]))
    require(not path.exists() and formal.file_hash(DATA/(name+".json")) == signature["sha256"],
            "结果已存在或实例在运行时变化")
    formal.atomic_json(path, record)


def read_config(root):
    saved = json.loads((root/"config.json").read_text(encoding="utf-8"))
    checksum = saved.pop("config_sha256")
    require(formal.digest(saved) == checksum, "保存的配置校验失败")
    saved.pop("execution", None)  # 初次运行环境只作记录，不限制后续进程数量。
    require(saved["schema"] == SCHEMA and saved["policy"] == "P1" and
            saved["matrix"] == L18 and saved["combinations"] == design(saved["matrix"], saved["levels"])
            and saved["checkpoints"] == formal.checkpoints(saved["FE_max"], saved["interval"])
            and saved["reference"] == list(formal.HV_REFERENCE_POINT)
            and saved["metric_sha256"] == metric_signature()
            and saved["tolerance"] == formal.TOL, "保存的设计或指标口径不符")
    formal.unique(saved["seeds"], "种子")
    return saved


def inspect_runs(root, c):
    expected = {path_for(root, t): t for t in tasks(c)}
    files = set((root/"runs").rglob("*.json"))
    extra = files - expected.keys()
    require(not extra, f"存在重复或意外结果文件 {sorted(extra)[:5]}")
    encoders = {}
    for name, signature in c["instances"].items():
        data, actual = instance(name)
        require(actual == signature, f"{name} 实例发生变化")
        encoders[name] = Encoder(data["operations"])
    valid, missing, errors = {}, [], []
    for path, task in expected.items():
        if path not in files:
            missing.append(task)
            continue
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
            valid[task] = validate(record, c, task, encoders[task[1]])
        except Exception as exc:
            errors.append(f"{path}: {exc}")
    if errors:
        raise ValueError(f"无效 {len(errors)}，缺失 {len(missing)}，拒绝覆盖，请核查或换轮次\n"
                         + "\n".join(errors[:10]))
    return valid, missing


@contextmanager
def round_lock(root):
    # macOS/Linux 的目录锁由系统在进程退出时释放，不留下中断后的锁文件。
    fd = os.open(root, os.O_RDONLY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("本轮已有进程正在执行") from exc
        yield
    finally:
        os.close(fd)


def run(root, c, workers):
    require(root.name == c["round"], "输出目录与轮次不一致")
    require(type(workers) is int and workers > 0, "MAX_WORKERS 必须为正整数")
    root.mkdir(parents=True, exist_ok=True)
    with round_lock(root):
        if (root/"config.json").exists():
            require(formal.digest(read_config(root)) == formal.digest(c),
                    "已有配置、实例或源码不同，请使用新的 ROUND_NAME")
        else:
            require(not any(root.iterdir()), "非空轮次目录缺少配置，拒绝混用")
            saved = dict(c, execution=dict(initial_workers=workers, start_method="spawn",
                                           python=sys.version, platform=sys.platform))
            formal.atomic_json(root/"config.json", dict(saved, config_sha256=formal.digest(saved)))
        valid, pending = inspect_runs(root, c)
        total, done = len(tasks(c)), len(valid)
        print(f"总任务 {total}，计划 {total*c['FE_max']:,} FE，已有有效 {done}，"
              f"待运行 {len(pending)}，进程 {workers}", flush=True)
        start = time.monotonic()
        success = failed = 0
        if pending:
            with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
                futures = {pool.submit(run_one, root, c, t): t for t in pending}
                try:
                    for future in as_completed(futures):
                        task = futures[future]
                        try:
                            future.result()
                            success += 1
                            status = "完成"
                        except Exception:
                            failed += 1
                            status = "失败"
                            traceback.print_exc()
                        print(f"{status} {task}  成功 {success} 失败 {failed}  "
                              f"{done+success}/{total} {(done+success)/total:.2%}  "
                              f"耗时 {time.monotonic()-start:.1f}s", flush=True)
                except BaseException:
                    for future in futures:
                        future.cancel()
                    raise
        missing = sum(not path_for(root, t).is_file() for t in tasks(c))
        print(f"已有 {done}，本次成功 {success}，失败 {failed}，缺失 {missing}")
        if failed or missing:
            raise RuntimeError("本轮尚未完成，检查以上错误后可续跑")


def metrics(archives):
    """逐实例复用正式 analyze_mode 的最终档案联合基准及指标实现。"""
    union = [p for a in archives.values() for p in a]
    bounds = formal.bounds_for(union)
    reference = formal.normalize(formal.nondominated(union), bounds)
    result = {}
    for key, values in archives.items():
        norm = formal.normalize(values, bounds)
        result[key] = dict(HV=formal.compute_hv(norm), IGD=formal.compute_igd(norm, reference))
    return result


def analyze(c, archives):
    require(set(archives) == set(tasks(c)), "评价集合不完整")
    rows = c["combinations"]
    per_instance = {}
    for name in c["instances"]:
        scores = metrics({(k,s):archives[k,name,s] for k in rows for s in c["seeds"]})
        per_instance[name] = {k:{m:statistics.mean(scores[k,s][m] for s in c["seeds"])
                                 for m in ("HV","IGD")} for k in rows}
    means = {k:{m:statistics.mean(group[k][m] for group in per_instance.values())
                for m in ("HV","IGD")} for k in rows}
    effects = {}
    for metric, best in (("HV", max), ("IGD", min)):
        values = {k:x[metric] for k,x in means.items()}
        factors, recommendation = {}, {}
        for f in FACTORS:
            levels = c["levels"][f]
            y = [statistics.mean(values[k] for k,p in rows.items() if p[f] == level)
                 for level in levels]
            opt = [x for x,v in zip(levels,y) if v == best(y)]
            factors[f] = dict(values=y, delta=max(y)-min(y), best=opt)
            recommendation[f] = opt[0]
        effects[metric] = dict(factors=factors, mean=statistics.mean(values.values()),
                               measured=[k for k,v in values.items() if v == best(values.values())],
                               recommended=recommendation)
    return means, effects


def report(c, means, effects):
    def fmt(p):
        return "  ".join(f"{p[f]:>7g}" for f in FACTORS)
    print("组合  " + "  ".join(f"{f:>7}" for f in FACTORS) + "     Mean HV     Mean IGD")
    for k in sorted(means, key=lambda k: -means[k]["HV"]):
        tags = " ".join(m+"最优" for m in effects if k in effects[m]["measured"])
        print(f"{k}    {fmt(c['combinations'][k])}   {means[k]['HV']:.8f}  {means[k]['IGD']:.8f} {tags}")
    print("以 HV 为主，IGD 为辅。并列水平全部列出，组合示例取首个并列水平。")
    for m, effect in effects.items():
        print(f"\n{m} 总均值 {effect['mean']:.8f}")
        print("因素        水平1      水平2      水平3       极差       推荐取值")
        for name, row in effect["factors"].items():
            print(f"{name:<8} " + " ".join(f"{x:.8f}" for x in row["values"]) +
                  f" {row['delta']:.8f}   {row['best']}")
        rec = effect["recommended"]
        match = next((k for k,p in c["combinations"].items() if p == rec), None)
        print(f"{m} 主效应推荐 {rec}，" + (f"已实测组合 {match}" if match else "未实测，待确认"))
        for k in effect["measured"]:
            print(f"{m} 实测最优 {k} {c['combinations'][k]}，{means[k][m]:.8f}")


def draw(root, c, effects, metric, font, fmt):
    require(metric in ("HV", "IGD") and fmt in ("pdf","png"), "绘图指标或格式错误")
    import matplotlib as mpl
    from matplotlib import font_manager as fm
    from matplotlib.figure import Figure

    for style in ("normal","italic"):
        try:
            path = fm.findfont(fm.FontProperties(family=font, style=style), fallback_to_default=False)
        except ValueError as exc:
            raise RuntimeError(f"未找到 {font}，请安装字体并刷新 Matplotlib 字体缓存") from exc
        face = fm.get_font(path)
        require(face.family_name == font and face.get_char_index(ord("ρ")),
                f"{font} 字体或希腊字符缺失，拒绝替换字体")
    settings = {"font.family":font, "font.size":12, "pdf.fonttype":42,
                "mathtext.fontset":"custom", "mathtext.fallback":None,
                "mathtext.rm":font, "mathtext.it":font+":italic",
                "mathtext.bf":font+":bold", "mathtext.sf":font,
                "mathtext.tt":font, "mathtext.cal":font}
    labels = (r"$N$", r"$p_c$", r"$p_m$", r"$\rho_{LS}$", r"$B_{LS}$", r"$T_{\mathrm{stag}}$")
    effect = effects[metric]
    target = root/f"main_effect_{metric}.{fmt}"
    with mpl.rc_context(settings):
        fig = Figure(figsize=(12,4), facecolor="white")
        axes = fig.subplots(1,6,sharey=True,gridspec_kw={"wspace":0})
        fig.subplots_adjust(left=.095, right=.985, bottom=.14, top=.86)
        for i,(name,ax) in enumerate(zip(FACTORS,axes)):
            ax.set_title(labels[i], fontsize=16, pad=10)
            ax.axhline(effect["mean"], color="#878787", ls="--", lw=1)
            ax.plot(range(3), effect["factors"][name]["values"], "o-",
                    color="#205783", lw=1.6, markersize=6)
            ticks = [f"{x:.2f}" if name in ("p_m","rho_LS") else f"{x:g}"
                     for x in c["levels"][name]]
            ax.set_xticks(range(3), ticks)
            ax.set_xlim(-.45,2.45)
            ax.margins(y=.14)
            ax.tick_params(axis="y", left=i==0, labelleft=i==0)
            if i:
                ax.spines["left"].set_visible(False)
            if i < 5:
                ax.spines["right"].set(color="#b5b5b5", linewidth=.7)
        axes[0].set_ylabel(metric, fontsize=15)
        axes[0].ticklabel_format(axis="y",useOffset=False)
        temp = root/f".{target.name}.{os.getpid()}.tmp"
        try:
            fig.savefig(temp, format=fmt, dpi=600, facecolor="white")
            os.replace(temp, target)
        finally:
            temp.unlink(missing_ok=True)
    return target


def plot(root):
    require((root/"config.json").is_file(), f"未找到轮次配置 {root}/config.json")
    with round_lock(root):
        c = read_config(root)
        require(c["round"] == root.name and len(c["instances"]) == 12 and
                len(c["seeds"]) == 5 and len(tasks(c)) == 1080, "轮次或任务规模错误")
        archives, missing = inspect_runs(root, c)
        if missing:
            raise ValueError(f"缺失或未成功 {len(missing)} 个任务，例如 {missing[:10]}，停止绘图")
        means, effects = analyze(c, archives)
        report(c, means, effects)
        print("已保存", draw(root, c, effects, PLOT_METRIC, PLOT_FONT, PLOT_FORMAT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("run","plot"), default=MODE)
    mode = parser.parse_args().mode
    require(re.fullmatch(r"[A-Za-z0-9_-]+", ROUND_NAME), "非法轮次名")
    root = BASE / ROUND_NAME
    require(not root.is_symlink() and root.resolve().parent == BASE, "输出目录必须独立")
    if mode == "plot":
        plot(root)
    elif mode == "run":
        if os.environ.get("PYTHONHASHSEED") != formal.HASH_SEED:
            os.execve(sys.executable, [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]],
                      dict(os.environ, PYTHONHASHSEED=formal.HASH_SEED))
        run(root, configuration(), MAX_WORKERS)
    else:
        raise ValueError("MODE 应为 run 或 plot")


if __name__ == "__main__":
    main()
