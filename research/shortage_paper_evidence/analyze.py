"""Instance statistics, paired structural-cell bootstrap and thesis figures."""
from collections import Counter, defaultdict
from itertools import combinations
import gzip
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import rankdata

from research.shortage_validity.summarize import rho
from research.shortage_validity.states import event_area, machine_states
from src.solution.decoder import StageBufferWIPScheduler
from src.solution.encoder import Encoder
from .freeze import HERE, ROOT, SEED, dump, read, protected, sha
from .run import output_path

OUT = HERE / "results"
LEVELS = ("s25", "s33", "s50")
METRICS = ("supply", "supply_after_first", "supply_events", "blocking", "unknown")


def average(values):
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


def summarize(instance, schedules):
    data = [row for row in schedules if "failure" not in row]
    x = {key: np.array([r[key] for r in data]) for key in
         ("makespan", "empty", "window", *LEVELS, *METRICS)}
    keys = (*LEVELS, "empty")
    counts, associations, rankings = {}, {}, {}
    result = dict(**instance, n=len(data), failures=len(schedules) - len(data),
                  counts=counts, associations=associations, rankings=rankings)
    if len(data) < 2:
        return result
    pairs = np.triu_indices(len(data), 1)
    differences = {k: v[pairs[0]] - v[pairs[1]] for k, v in x.items()}
    fronts = {}
    controls = [x["makespan"], x["window"]]
    for key in ("makespan", *keys):
        values = x[key]
        counts[key] = dict(unique=len(set(values)), positive=float((values > 0).mean()),
                           relative_dispersion=float(np.diff(np.quantile(values, [.05, .95]))[0] /
                                                     (np.median(values) + 1e-12)),
                           tie_fraction=float((differences[key] == 0).mean()))
        if key == "makespan":
            continue
        c = x["makespan"]
        dominates = ((c[:, None] <= c) & (values[:, None] <= values) &
                     ((c[:, None] < c) | (values[:, None] < values)))
        fronts[key] = sorted(data[i]["index"] for i in np.where(~dominates.any(axis=0))[0])
        product = differences[key] * differences["makespan"]
        n_comparable = int(np.count_nonzero(product))
        counts[key].update(conflict=float((product < 0).sum() / n_comparable) if n_comparable else None,
                           makespan_rho=rho(c, values), nondominated=len(fronts[key]))
        associations[key] = {m: dict(raw=rho(values, x[m]),
                                     partial=rho(values, x[m], controls) if len(data) >= 6 else None)
                             for m in METRICS}
    for a, b in combinations(keys, 2):
        product = differences[a] * differences[b]
        n_comparable = int(np.count_nonzero(product))
        rankings[f"{a}/{b}"] = dict(rho=rho(x[a], x[b]), reversals=int((product < 0).sum()),
                                     comparable=n_comparable,
                                     front_change=sorted(set(fronts[a]) ^ set(fronts[b])))
    result["additional"] = {m: rho(x["s33"], x[m], [*controls, x["empty"]])
                            if len(data) >= 7 else None for m in METRICS}
    result["s33_empty_residual_fraction"] = None
    ranks = rankdata(x["s33"])
    if np.std(ranks):
        design = np.column_stack([np.ones(len(data)), *(rankdata(v) for v in (*controls, x["empty"]))])
        result["s33_empty_residual_fraction"] = float(np.std(ranks - design @
            np.linalg.lstsq(design, ranks, rcond=None)[0]) / np.std(ranks))
    close = np.abs(differences["makespan"]) <= .05 * np.maximum(x["makespan"][pairs[0]], x["makespan"][pairs[1]])
    product = differences["s33"] * differences["supply"]
    close_clear = close & (product != 0)
    close_count = int(close.sum())
    relative = np.abs(differences["s33"]) / np.maximum(1, np.maximum(x["s33"][pairs[0]], x["s33"][pairs[1]]))
    result["close"] = dict(n=close_count, same_direction=int((close & (product > 0)).sum()),
                           comparable=int(close_clear.sum()), distinct_shortage=int((close & (differences["s33"] != 0)).sum()),
                           median_absolute={k: float(np.median(np.abs(differences[k][close]))) if close_count else None
                                            for k in ("s33", "supply", "empty")},
                           median_relative_shortage=float(np.median(relative[close])) if close_count else None)
    return result


def group_metrics(rows):
    getters = {
        "nonzero": lambda r: r["counts"]["s33"]["positive"],
        "ds": lambda r: r["counts"]["s33"]["relative_dispersion"],
        "dc": lambda r: r["counts"]["makespan"]["relative_dispersion"],
        "conflict": lambda r: r["counts"]["s33"]["conflict"],
        "cmax_rho": lambda r: r["counts"]["s33"]["makespan_rho"],
        "near_direction": lambda r: r["close"]["same_direction"]/r["close"]["comparable"]
                           if r["close"]["comparable"] else None,
        "near_shortage_relative": lambda r: r["close"]["median_relative_shortage"],
        "additional": lambda r: r["additional"]["supply"],
    }
    for key in (*LEVELS, "empty"):
        for metric in METRICS:
            for form in ("raw", "partial"):
                name = f"{key}_{metric}_{form}"
                getters[name] = lambda r, k=key, m=metric, f=form: r["associations"][k][m][f]
    by_cell = defaultdict(lambda: defaultdict(list))
    for row in rows:
        by_cell[row["cell"]][row["group"]].append(row)
    groups = {}
    for name, get in getters.items():
        summary = {}
        for group in ("formal", "unselected"):
            values = [get(r) for r in rows if r["group"] == group]
            usable = [v for v in values if v is not None]
            summary[group] = dict(mean=average(usable), n=len(usable), undefined=len(values)-len(usable),
                                  positive=sum(v > 0 for v in usable), negative=sum(v < 0 for v in usable),
                                  zero=sum(v == 0 for v in usable),
                                  quartiles=np.quantile(usable, [.25,.5,.75]).tolist() if usable else None)
        pairs = []
        sensitivity = []
        for cell in by_cell.values():
            formal = get(cell["formal"][0])
            random = [get(r) for r in cell["unselected"]]
            if formal is not None and all(v is not None for v in random):
                difference = formal - average(random)
                pairs.append(difference)
                if not cell["formal"][0]["overlaps_formal"]:
                    sensitivity.append(difference)
        rng = np.random.default_rng(SEED)
        boot = rng.choice(pairs, size=(5000, len(pairs))).mean(axis=1) if pairs else []
        summary["paired"] = dict(n=len(pairs), mean=average(pairs),
                                 ci=np.quantile(boot,[.025,.975]).tolist() if len(boot) else None,
                                 excluding_overlap=average(sensitivity))
        groups[name] = summary
    return groups


def plots(rows, buffers):
    figures = OUT / "figures"
    figures.mkdir(exist_ok=True)
    groups = [[r for r in rows if r["group"] == label] for label in ("formal","unselected")]
    fig, axs = plt.subplots(2, 3, figsize=(12, 7))
    panels = [
        ("Objective conflict", lambda r: r["counts"]["s33"]["conflict"]),
        ("Makespan–Shortage Spearman", lambda r: r["counts"]["s33"]["makespan_rho"]),
        ("Close Makespan: relative Shortage gap", lambda r: r["close"]["median_relative_shortage"]),
        ("Supply waiting Spearman", lambda r: r["associations"]["s33"]["supply"]["raw"]),
        ("Supply waiting partial rank", lambda r: r["associations"]["s33"]["supply"]["partial"]),
        ("Partial rank, also controlling empty WIP", lambda r: r["additional"]["supply"]),
    ]
    for ax, (title, get) in zip(axs.flat, panels):
        ax.boxplot([[get(r) for r in g if get(r) is not None] for g in groups])
        ax.set_xticks((1,2), ("Formal","Unselected"))
        ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(figures / "group_evidence.png", dpi=175)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 4))
    capacities = sorted({b["capacity"] for b in buffers})
    for index, label in enumerate(("25%", "1/3", "50%")):
        ax.plot(capacities, [next(b["levels"][index] for b in buffers if b["capacity"] == c)
                             for c in capacities], marker=".", label=label)
    ax.set(xlabel="Buffer capacity", ylabel="Integer low-stock reference")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures / "threshold_rounding.png", dpi=175)
    plt.close(fig)


def examples(samples):
    figures = OUT / "figures"
    first = next((i, data) for i, data in samples if i["group"] == "unselected"
                 and not i["overlaps_formal"] and any(
                    abs(a["makespan"]-b["makespan"]) <= .05*max(a["makespan"],b["makespan"])
                    and a["s33"] != b["s33"] for a,b in combinations(data,2)))
    info, data = first
    possible = [(a,b) for a,b in combinations(data, 2)
                if abs(a["makespan"]-b["makespan"]) <= .05*max(a["makespan"],b["makespan"])]
    pair = max(possible, key=lambda ab: abs(ab[0]["s33"]-ab[1]["s33"]))
    inversion = [(a,b) for a,b in combinations(data,2)
                 if (a["s33"]-b["s33"])*(a["supply"]-b["supply"]) < 0]
    s_rank = dict(zip([r["index"] for r in data],rankdata([r["s33"] for r in data])))
    w_rank = dict(zip([r["index"] for r in data],rankdata([r["supply"] for r in data])))
    selected = [("near", pair)]
    if inversion:
        selected.append(("inverse", max(inversion,key=lambda ab: abs(
            (s_rank[ab[0]["index"]]-s_rank[ab[1]["index"]]) -
            (w_rank[ab[0]["index"]]-w_rank[ab[1]["index"]])))))
    raw = read(ROOT / info["path"])
    ops, buffers = raw["operations"], raw["buffers"]
    encoder = Encoder(ops)
    result = {}
    for label, pair in selected:
        fig, axes = plt.subplots(2, 2, figsize=(12, 6), sharex="col")
        result[label] = dict(instance=info, schedules=[])
        for col, row in enumerate(pair):
            c, schedule, trace = StageBufferWIPScheduler(ops,buffers).decode(
                [tuple(op) for op in row["os"]], encoder.build_ms_map(row["ms"]))
            assert c == row["makespan"]
            _, states = machine_states(ops,buffers,schedule,trace,c)
            area = event_area(ops,buffers,trace,c)
            colors = dict(processing="#1770a5", blocking="#e28e28", supply="#c74545",
                          ready_idle="#8572b3", unknown="#333333", no_demand="#ececec")
            for index, (machine, segments) in enumerate(sorted(states.items())):
                for a,b,state in segments:
                    axes[0,col].barh(index,b-a,left=a,color=colors[state],height=.76)
            axes[0,col].set_yticks(range(len(states)),sorted(states), fontsize=6)
            bid = next(iter(sorted(buffers)))
            events = {t:w for t,w,_,_ in trace[bid]}
            events[c] = 0
            t,w = zip(*sorted(events.items()))
            low = area[bid]["thresholds"][1]
            axes[1,col].step(t,w,where="post",label=bid)
            axes[1,col].axhline(low,linestyle="--",color="gray",label="1/3")
            points = sorted(set(events)|{area[bid]["start"],area[bid]["end"]})
            level = 0
            for a,b in zip(points,points[1:]):
                level = events.get(a,level)
                if a >= area[bid]["start"] and b <= area[bid]["end"] and level < low:
                    axes[1,col].fill_between([a,b],level,low,color="#acd5e8")
            axes[1,col].legend()
            axes[0,col].set_title(f"Sample {row['index']} / Cmax={c} / Shortage={row['s33']}")
            result[label]["schedules"].append({k:row[k] for k in ("index","makespan","s33","supply","empty")})
        from matplotlib.patches import Patch
        fig.legend(handles=[Patch(color=v,label=k) for k,v in colors.items()],loc="lower center",ncol=6)
        fig.tight_layout(rect=(0,.065,1,1))
        fig.savefig(figures / f"case_{label}.png",dpi=170)
        plt.close(fig)
    dump(OUT / "examples.json",result)


def main():
    manifest = HERE / "sample_manifest.json"
    assert sha(manifest) == (HERE / "sample_manifest.sha256").read_text().strip()
    samples, rows, buffers = [], [], []
    counts = Counter()
    by_candidate = {}
    for instance in read(manifest)["samples"]:
        with gzip.open(output_path(instance), "rt") as stream:
            raw = json.load(stream)
        assert raw["instance"] == instance
        schedules = raw["schedules"]
        assert [r["index"] for r in schedules] == list(range(30))
        if instance["candidate"] in by_candidate:
            assert by_candidate[instance["candidate"]] == schedules
        else:
            by_candidate[instance["candidate"]] = schedules
        samples.append((instance, [s for s in schedules if "failure" not in s]))
        rows.append(summarize(instance,schedules))
        counts[instance["group"]] += rows[-1]["n"]
        from research.shortage_validity.states import thresholds
        for bid, b in read(ROOT / instance["path"])["buffers"].items():
            buffers.append(dict(**instance, buffer=bid, capacity=b["capacity"], levels=thresholds(b["capacity"])))
    groups = group_metrics(rows)
    strata = {}
    for index in (0,1,2):
        for level in sorted({r["cell"].split("_")[index] for r in rows}):
            strata[level] = group_metrics([r for r in rows if r["cell"].split("_")[index] == level])
    dump(OUT / "statistics.json",dict(counts=counts,instances=rows,groups=groups,strata=strata,buffers=buffers))
    plots(rows,buffers)
    examples(samples)
    before = read(OUT / "protected_before.json")
    after = protected()
    changed = sorted(k for k in before.keys() | after.keys() if before.get(k) != after.get(k))
    dump(HERE / "protection.json",dict(files=len(before), changed=changed,
                                      manifest_sha256=sha(manifest), baseline_sha256=sha(OUT/"protected_before.json")))
    if changed:
        raise ValueError(f"Protected files changed: {changed}")


if __name__ == "__main__":
    main()
