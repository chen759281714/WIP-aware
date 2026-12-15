"""Instance-level statistics and figures for the available fixed samples."""
from collections import Counter
from itertools import combinations
import json
from statistics import mean, median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
from scipy.stats import rankdata

from .run import OUT, save

LEVELS = ("s25", "s33", "s50")
PAIRS = tuple(combinations(LEVELS, 2))
TARGETS = ("supply", "supply_after_first", "supply_events", "blocking", "utilization")
LABELS = dict(s25="25%", s33="1/3", s50="50%")
COLORS = dict(processing="#1864ab", blocking="#e67700", supply="#c92a2a",
              ready_idle="#5f3dc4", no_demand="#dee2e6", unknown="#212529")


def read(name):
    return json.loads((OUT / (name + ".json")).read_text())


def rho(x, y, controls=()):
    vectors = np.array([rankdata(values) for values in (x, y)])
    if any(np.ptp(row) == 0 for row in vectors):
        return None
    if controls:
        design = np.column_stack([np.ones(len(x)), *(rankdata(v) for v in controls)])
        vectors -= (design @ np.linalg.lstsq(design, vectors.T, rcond=None)[0]).T
    if min(np.std(vectors, axis=1)) < 1e-10:
        return None
    return float(np.corrcoef(vectors)[0, 1])


def pareto(rows, key):
    return {r["index"] for r in rows if not any(
        (s["makespan"], s[key]) != (r["makespan"], r[key]) and
        s["makespan"] <= r["makespan"] and s[key] <= r[key] for s in rows)}


def summarize_instance(rows, stress):
    columns = {name: [r[name] for r in rows] for name in
               (*LEVELS, *TARGETS, "makespan", "active_window")}
    controls = [columns["makespan"], columns["active_window"]]
    correlations = {level: {target: dict(raw=rho(columns[level], columns[target]),
                                          partial=rho(columns[level], columns[target], controls))
                            for target in TARGETS} for level in LEVELS}
    fronts = {key: pareto(rows, key) for key in LEVELS}
    ranking = {}
    for a, b in PAIRS:
        products = [(p[a] - q[a]) * (p[b] - q[b]) for p, q in combinations(rows, 2)]
        dominance_changes = 0
        for p, q in combinations(rows, 2):
            def relation(key):
                dominates = lambda x, y: (x["makespan"], x[key]) != (y["makespan"], y[key]) and (
                    x["makespan"] <= y["makespan"] and x[key] <= y[key])
                return int(dominates(p, q)) - int(dominates(q, p))
            dominance_changes += relation(a) != relation(b)
        comparable = sum(p != 0 for p in products)
        ranking[f"{a}/{b}"] = dict(rho=rho(columns[a], columns[b]),
                                  reversals=sum(p < 0 for p in products),
                                  comparable=comparable, dominance_changes=dominance_changes,
                                  front_change=sorted(fronts[a] ^ fronts[b]))
    responses = {}
    for index in (0, 1):
        data = [s for s in stress if s["index"] == index]
        assert len(data) == 8
        responses[index] = {key: mean(s["delta"][key] for s in data) for key in data[0]["delta"]}
        responses[index]["post_supply"] = mean(s["metrics"]["supply"] for s in data)
    matched = abs(columns["makespan"][0] - columns["makespan"][1]) <= 0.05 * min(columns["makespan"][:2])
    wins = {}
    for key in LEVELS:
        difference = columns[key][0] - columns[key][1]
        wins[key] = {target: int(np.sign(difference * (responses[0][target] - responses[1][target])))
                     for target in ("supply", "makespan", "post_supply")}
    difference = rankdata(columns["s33"]) - rankdata(columns["supply"])
    counterexamples = [rows[int(i)]["index"] for i in (np.argmin(difference), np.argmax(difference))]
    return dict(correlations=correlations, ranking=ranking, responses=responses,
                nominal_equivalence={f"{a}/{b}": all(
                    buffer["thresholds"][LEVELS.index(a)] == buffer["thresholds"][LEVELS.index(b)]
                    for buffer in rows[0]["buffers"].values()) for a, b in PAIRS},
                uniqueness={key: dict(values=len(set(columns[key])),
                                      tied_pairs=sum(a == b for a, b in combinations(columns[key], 2)))
                            for key in LEVELS},
                fronts={key: sorted(value) for key, value in fronts.items()},
                matched=matched, wins=wins, counterexamples=counterexamples)


def save_plot(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / "figures" / (name + ".png"), dpi=165)
    plt.close(fig)


def typical_plots():
    for instance, detail in read("typical").items():
        names = sorted(detail["timeline"])
        fig, (states, wip) = plt.subplots(2, sharex=True, figsize=(12, 6))
        for index, machine in enumerate(names):
            for start, end, state in detail["timeline"][machine]:
                states.barh(index, end - start, left=start, height=.8, color=COLORS[state])
        states.set_yticks(range(len(names)), names, fontsize=6)
        states.legend(handles=[Patch(color=color, label=state) for state, color in COLORS.items()],
                      ncol=3, loc="upper center", bbox_to_anchor=(.5, 1.3), fontsize=8)
        for bid, events in detail["trace"].items():
            points = {t: level for t, level, _, _ in events}
            points[max(r["release"] for r in detail["schedule"])] = events[-1][1]
            t, levels = zip(*sorted(points.items()))
            wip.step(t, levels, where="post", label=bid)
        wip.legend(ncol=5, fontsize=8)
        wip.set(xlabel="Model time", ylabel="Buffer WIP")
        fig.suptitle(instance + " / random sample 0")
        save_plot(fig, "timeline_" + instance)


def figures(by_instance, results):
    (OUT / "figures").mkdir(exist_ok=True)
    fig, ax = plt.subplots()
    capacities = sorted({b["capacity"] for rows in by_instance.values() for b in rows[0]["buffers"].values()})
    for i, key in enumerate(LEVELS):
        from .states import thresholds
        ax.step(capacities, [thresholds(c)[i] for c in capacities], where="mid", label=LABELS[key])
    ax.set(xlabel="Observed buffer capacity", ylabel="Integer threshold")
    ax.legend()
    save_plot(fig, "01_thresholds")

    names = [name.removeprefix("WIPHFSP_") for name in results]
    fig, axs = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    for key in LEVELS:
        for ax, form in zip(axs, ("raw", "partial")):
            ax.plot(names, [r["correlations"][key]["supply"][form] for r in results.values()],
                    marker="o", label=LABELS[key])
            ax.set_ylabel(form + " Spearman rho")
            ax.axhline(0, color="gray", linewidth=.7)
    axs[0].legend()
    axs[1].tick_params(axis="x", rotation=55)
    save_plot(fig, "02_supply_correlations")

    fig, ax = plt.subplots(figsize=(10, 4))
    for a, b in PAIRS:
        ax.plot(names, [r["ranking"][f"{a}/{b}"]["rho"] for r in results.values()],
                marker="o", label=f"{LABELS[a]} / {LABELS[b]}")
    ax.set_ylabel("Spearman rank stability")
    ax.tick_params(axis="x", rotation=55)
    ax.legend()
    save_plot(fig, "03_rank_stability")

    fig, axes = plt.subplots(4, 4, figsize=(12, 10))
    for ax, (instance, rows) in zip(axes.flat, by_instance.items()):
        ax.scatter([p["s33"] for p in rows], [p["supply"] for p in rows], s=14)
        for idx in set(results[instance]["counterexamples"]):
            p = rows[idx]
            ax.annotate(str(idx), (p["s33"], p["supply"]), color="#c92a2a")
        ax.set_title(instance.removeprefix("WIPHFSP_"), fontsize=9)
    fig.supxlabel("Shortage at 1/3")
    fig.supylabel("Supply-limited machine time")
    save_plot(fig, "04_supply_scatter")

    fig, axes = plt.subplots(4, 4, figsize=(12, 9))
    for ax, (instance, rows) in zip(axes.flat, by_instance.items()):
        points = [(rows[i]["s33"], results[instance]["responses"][i]["supply"]) for i in (0, 1)]
        ax.plot(*zip(*points), marker="o")
        ax.axhline(0, color="gray", linewidth=.7)
        ax.set_title(instance.removeprefix("WIPHFSP_"), fontsize=9)
    fig.supxlabel("Baseline Shortage at 1/3")
    fig.supylabel("Mean change in supply-limited time")
    save_plot(fig, "05_stress_pairs")

    fig, ax = plt.subplots()
    for i, key in enumerate(LEVELS):
        for j, target in enumerate(("supply", "makespan", "post_supply")):
            count = sum(r["wins"][key][target] == 1 for r in results.values())
            ax.bar(i + .23 * (j - 1), count, width=.22, label=target if i == 0 else None)
    ax.set(xticks=range(3), xticklabels=[LABELS[k] for k in LEVELS], ylim=(0, 16),
           ylabel="Instances where lower Shortage predicts lower response")
    ax.legend()
    save_plot(fig, "06_stress_prediction")

    fig, ax = plt.subplots()
    for key in LEVELS:
        means = [mean(r["correlations"][key]["supply"]["raw"] for i, r in results.items()
                      if i.split("_")[1] == f"S{size}") for size in range(1, 9)]
        ax.plot(range(1, 9), means, marker="o", label=LABELS[key])
    ax.set(xlabel="Size class", ylabel="Mean within-instance Spearman rho", xticks=range(1, 9))
    ax.legend()
    save_plot(fig, "07_size")
    typical_plots()


def main():
    base = read("baseline")
    stress = read("perturbations")
    assert len(base) == 160 and len(stress) == 256
    by_instance = {i: [p for p in base if p["instance"] == i] for i in dict.fromkeys(r["instance"] for r in base)}
    results = {i: summarize_instance(rows, [p for p in stress if p["instance"] == i])
               for i, rows in by_instance.items()}
    buffers = [dict(instance=i, buffer=bid, capacity=b["capacity"], thresholds=b["thresholds"])
               for i, rows in by_instance.items() for bid, b in rows[0]["buffers"].items()]
    groupings = {"all": list(results)}
    for index in (1, 2, 3):
        for group in sorted({i.split("_")[index] for i in results}):
            groupings[group] = [i for i in results if i.split("_")[index] == group]
    groups = {}
    for name, instances in groupings.items():
        group = [results[i] for i in instances]
        groups[name] = {}
        for level in LEVELS:
            forms = {}
            for target in TARGETS:
                forms[target] = {}
                for form in ("raw", "partial"):
                    values = [r["correlations"][level][target][form] for r in group
                              if r["correlations"][level][target][form] is not None]
                    forms[target][form] = dict(n=len(values), positive=sum(v > 0 for v in values),
                                               mean=mean(values) if values else None,
                                               median=median(values) if values else None,
                                               min=min(values) if values else None, max=max(values) if values else None)
            groups[name][level] = dict(association=forms,
                stress={target: dict(Counter(r["wins"][level][target] for r in group))
                        for target in ("supply", "makespan", "post_supply")})
    save("statistics", dict(instances=results, buffers=buffers, groups=groups))
    figures(by_instance, results)


if __name__ == "__main__":
    main()
