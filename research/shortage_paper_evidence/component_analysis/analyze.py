"""Decompose frozen Shortage and compare fixed-schedule evaluation preferences."""
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from statistics import mean

import numpy as np
from scipy.stats import kendalltau, rankdata

from experiments.validate_shortage_objective import stable_seed
from research.shortage_paper_evidence.freeze import HERE as PARENT, ROOT, SEED, dump, read, sha
from research.shortage_paper_evidence.run import output_path
from research.shortage_validity.states import event_area
from .protect import HERE

OUT = HERE / "results"
METRICS = ("supply_after_first", "supply", "supply_events", "blocking", "unknown")
COMPONENTS = ("s0", "plus", "s33")


def intervals(events, contents, capacity, makespan):
    """Validate event identity and emit intervals using the last level at each timestamp."""
    contents = set(contents)
    assert events and events[0] == [0, len(contents), "init", None]
    previous = 0
    level = len(contents)
    for time, next_level, action, job in events[1:]:
        assert 0 <= previous <= time <= makespan
        if time > previous:
            yield previous, time, level
        if action == "put":
            assert job not in contents
            contents.add(job)
        else:
            assert action == "take" and job in contents
            contents.remove(job)
        assert next_level == len(contents) and 0 <= next_level <= capacity
        previous, level = time, next_level
    if previous < makespan:
        yield previous, makespan, level


def integrate(segments, start, end, low):
    s0 = plus = empty = total = 0
    for left, right, level in segments:
        duration = max(0, min(right, end) - max(left, start))
        total += duration * max(0, low-level)
        if level == 0:
            empty += duration
            s0 += duration * low
        elif level < low:
            plus += duration * (low-level)
    return dict(s0=s0, plus=plus, empty=empty, area=total)


def decompose(data, row):
    operations, buffers = data["operations"], data["buffers"]
    trace, makespan = row["trace"], row["makespan"]
    assert set(trace) == set(buffers)
    expected = event_area(operations, buffers, trace, makespan)
    by_buffer = {}
    for bid, b in buffers.items():
        e = expected[bid]
        low = e["thresholds"][1]
        initial = b.get("init_content") or []
        series = intervals(trace[bid], initial, b["capacity"], makespan)
        parts = integrate(series, e["start"], e["end"], low)
        for action, field in (("put", "buffer_out"), ("take", "buffer_in")):
            expected_jobs = Counter(j for j, ops in operations.items()
                                    for op in ops if op.get(field) == bid)
            assert Counter(j for _, _, a, j in trace[bid] if a == action) == expected_jobs
        assert parts["s0"] + parts["plus"] == parts["area"] == e["area"][1]
        assert low > 1 or parts["plus"] == 0
        by_buffer[bid] = dict(**parts, low=low, start=e["start"], end=e["end"])
    total = {k: sum(b[k] for b in by_buffer.values()) for k in ("s0","plus","empty","area")}
    assert total["s0"] + total["plus"] == total["area"] == row["s33"]
    assert total["empty"] == row["empty"]
    assert sum(max(0,b["end"]-b["start"]) for b in by_buffer.values()) == row["window"]
    ratio = total["plus"] / total["area"] if total["area"] else None
    return dict(**total, ratio=ratio, buffers=by_buffer,
                n_positive_buffers=sum(b["plus"]>0 for b in by_buffer.values()),
                n_eligible_buffers=sum(b["low"]>1 for b in by_buffer.values()),
                **{k:row[k] for k in ("index", "seed", "encoding_sha256", "makespan", "s33","window", *METRICS)})


def rank_correlation(x, y, controls=()):
    ranks = np.array([rankdata(x),rankdata(y)]).T
    scale = ranks.std(axis=0)
    design = np.column_stack([np.ones(len(x)), *(rankdata(z) for z in controls)])
    beta, _, dimensions, _ = np.linalg.lstsq(design, ranks, rcond=None)
    residual = ranks - design @ beta
    residual_sd = residual.std(axis=0)
    fractions = [float(r/s) if s else None for r,s in zip(residual_sd,scale)]
    if len(x)-dimensions < 3:
        reason = "insufficient_residual_df"
    elif min(scale) == 0:
        reason = "constant"
    elif min(residual_sd) < 1e-10:
        reason = "collinear_residual"
    else:
        reason = None
    value = None if reason else float(np.corrcoef(residual.T)[0,1])
    return dict(rho=value, residual_fraction=fractions, control_rank=int(dimensions), undefined=reason)


def associations(rows):
    values = {k: np.array([r[k] for r in rows])
              for k in (*METRICS,*COMPONENTS,"window","makespan","empty")}
    controls = [values[k] for k in ("makespan","window")]
    raw = {m:{k:rank_correlation(values[k],values[m]) for k in COMPONENTS} for m in METRICS}
    partial = {m:rank_correlation(values["plus"],values[m],[values["s0"],*controls]) for m in METRICS}
    alternate = {m:rank_correlation(values["plus"],values[m],[values["empty"],*controls]) for m in METRICS}
    historical = rank_correlation(values["s33"],values["supply"],[values["empty"],*controls])
    main = partial["supply_after_first"]["rho"]
    left_out = []
    if main is not None:
        for index in range(len(rows)):
            keep = np.arange(len(rows)) != index
            left_out.append(rank_correlation(values["plus"][keep],values["supply_after_first"][keep],
                [v[keep] for v in (values["s0"],*controls)])["rho"])
    defined = [v for v in left_out if v is not None]
    return dict(raw=raw, partial=partial, alternate=alternate, historical=historical,
                leave_one_out=dict(values=left_out, min=min(defined,default=None),max=max(defined,default=None),
                                   crosses_zero=bool(defined and min(defined)<=0<=max(defined))))


def pair_summary(rows):
    layout = ("all", "near")
    counters = {scope: Counter() for scope in layout}
    n = len(rows)
    indices = np.triu_indices(n,1)
    dt = {k:np.array([r[k] for r in rows]) for k in (*COMPONENTS, "makespan")}
    near = np.abs(dt["makespan"][indices[0]]-dt["makespan"][indices[1]])*20 <= np.maximum(
        dt["makespan"][indices[0]],dt["makespan"][indices[1]])
    examples = {}
    for position,(i,j) in enumerate(zip(*indices)):
        a,b = rows[i],rows[j]
        diff0, diff = a["s0"]-b["s0"], a["s33"]-b["s33"]
        if not diff0 or not diff:
            kind = "both_tied" if not diff0 and not diff else ("s0_tied" if not diff0 else "s_tied")
        else:
            kind = "reversed" if diff0*diff<0 else "same"
        defined_y = a[METRICS[0]] is not None and b[METRICS[0]] is not None
        dy = a[METRICS[0]]-b[METRICS[0]] if defined_y else None
        for scope in layout if near[position] else ("all",):
            count = counters[scope]
            count["pairs"] += 1
            count[kind] += 1
            for metric, delta in (("s0",diff0),("s",diff)):
                status = ("undefined" if dy is None else "waiting_tie" if dy==0 else
                          "objective_tie" if delta==0 else "agree" if delta*dy>0 else "oppose")
                count[f"{metric}_{status}"] += 1
                count[f"{kind}_{metric}_{status}"] += 1
        if near[position] and kind=="reversed" and dy:
            category = "agree" if diff*dy>0 else "oppose"
            examples.setdefault(category,(a["index"],b["index"]))
    for scope, masks in (("all", np.ones(len(near),dtype=bool)), ("near", near)):
        subset = np.unique(np.concatenate([index[masks] for index in indices]))
        # Near-order correlation is on qualifying pair signs, excluding out-of-window pairs.
        # Report ordinary Spearman and Kendall over all original samples only.
        if scope == "all":
            rho = rank_correlation(dt["s0"][subset], dt["s33"][subset])["rho"]
            tau = kendalltau(dt["s0"][subset],dt["s33"][subset]).statistic if rho is not None else None
        else:
            rho = tau = None
        totals = counters[scope]
        comparable = totals["same"]+totals["reversed"]
        n0 = comparable+totals["s_tied"]
        n1 = comparable+totals["s0_tied"]
        if scope == "near":
            tau = (totals["same"]-totals["reversed"])/np.sqrt(n0*n1) if n0*n1 else None
        counters[scope] = dict(totals, comparable=comparable,
                               reversal_rate=totals["reversed"]/comparable if comparable else None,
                               spearman=rho, kendall_tau_b=float(tau) if tau is not None else None)
    return counters, examples


def pareto(rows,target):
    c = np.array([r["makespan"] for r in rows])
    y = np.array([r[target] for r in rows])
    dominates = (c[:,None]<=c)&(y[:,None]<=y)&((c[:,None]<c)|(y[:,None]<y))
    return {rows[i]["index"] for i in np.flatnonzero(~dominates.any(axis=0))}


def describe(parts):
    if not parts:
        return None
    return dict(n=len(parts), mean=mean(parts), quantiles=np.quantile(parts,[.05,.25,.5,.75,.95]).tolist())


def structural_groups(instance_results):
    result = {}
    for group in ("formal","unselected"):
        rows = [r for r in instance_results if r["instance"]["group"]==group]
        for label, selected in [("all", rows), *((label, [r for r in rows if label in r["instance"]["cell"].split("_")])
                           for index in range(3) for label in sorted({r["instance"]["cell"].split("_")[index] for r in rows})),
                           *((f"Lmax={level}",[r for r in rows if r["max_low"]==level])
                           for level in sorted({r["max_low"] for r in rows})),
                           *((category,[r for r in rows if r["category"]==category])
                             for category in sorted({r["category"] for r in rows}))]:
            result[f"{group}:{label}"] = aggregate(selected)
    return result


def aggregate(rows):
    response = [r["association"]["partial"][METRICS[0]]["rho"] for r in rows]
    by_cell = defaultdict(list)
    for r,v in zip(rows,response):
        if v is not None:
            by_cell[r["instance"]["cell"]].append(v)
    cells = [mean(v) for v in by_cell.values()]
    rng = np.random.default_rng(SEED)
    bootstrap = np.quantile(rng.choice(cells,size=(5000,len(cells))).mean(axis=1),[.025,.975]).tolist() if cells else None
    schedules = [d for r in rows for d in r["decomposition"]]
    ratios = [s["ratio"] for s in schedules if s["ratio"] is not None]
    counters = {scope: Counter() for scope in ("all","near")}
    for r in rows:
        for scope,count in counters.items():
            count.update({k:v for k,v in r["pairs"][scope].items() if type(v) is int})
    return dict(instances=len(rows), schedules=len(schedules), ratio=describe(ratios),
                component={k:describe([s[k] for s in schedules]) for k in COMPONENTS},
                zero_shortage=len(schedules)-len(ratios), zero_plus=sum(s["plus"]==0 for s in schedules),
                above25=sum(p>=.25 for p in ratios), above50=sum(p>=.5 for p in ratios),
                association=dict(positive=sum(v>0 for v in response if v is not None),
                                 negative=sum(v<0 for v in response if v is not None),
                                 zero=sum(v==0 for v in response if v is not None),
                                 undefined=sum(v is None for v in response), cell_mean=mean(cells) if cells else None,
                                 cell_count=len(cells), ci=bootstrap),
                pairs=counters, pareto_changed=sum(bool(r["pareto"]["symmetric_difference"]) for r in rows),
                pareto_jaccard=describe([r["pareto"]["jaccard"] for r in rows]))


def main():
    manifest=PARENT/"sample_manifest.json"
    assert sha(manifest)==(PARENT/"sample_manifest.sha256").read_text().strip()
    rows = read(manifest)["samples"]
    assert Counter(r["group"] for r in rows)=={"formal":96,"unselected":192}
    results, identities = [], {}
    for instance in sorted(rows,key=lambda r:(r["group"],r["candidate"])):
        path = output_path(instance)
        with gzip.open(path,"rt") as handle:
            raw = json.load(handle)
        assert raw["instance"]==instance and [r["index"] for r in raw["schedules"]]==list(range(30))
        data_path = ROOT/instance["path"]
        assert sha(data_path)==instance["sha256"]
        data = read(data_path)
        parsed = []
        for row in raw["schedules"]:
            assert row["seed"]==stable_seed(SEED,instance["candidate"],row["index"],"schedule")
            assert row["encoding_sha256"]==hashlib.sha256(json.dumps([row["os"],row["ms"]]).encode()).hexdigest()
            parsed.append(decompose(data,row))
        front0,front=pareto(parsed,"s0"),pareto(parsed,"s33")
        low = max(b["low"] for b in parsed[0]["buffers"].values())
        plus = [r["plus"] for r in parsed]
        category = "threshold_one" if low==1 else "near_constant" if (
                   len(set(plus))<3 or np.diff(np.quantile(plus,[.25,.75]))[0]==0) else "variable"
        pairs,examples = pair_summary(parsed)
        physical = instance["candidate"]
        if physical in identities:
            assert identities[physical]==parsed
        identities[physical]=parsed
        results.append(dict(instance=instance, source=str(path.relative_to(ROOT)), source_sha256=sha(path),
                            max_low=low,category=category, decomposition=parsed,
                            association=associations(parsed),pairs=pairs,example_pairs=examples,
                            pareto=dict(s0=sorted(front0),s=sorted(front),intersection=sorted(front0&front),
                                        symmetric_difference=sorted(front0^front),
                                        jaccard=len(front0&front)/len(front0|front))))
    assert sum(len(r["decomposition"]) for r in results)==8640 and len(identities)==287
    dump(OUT/"summary.json",structural_groups(results))
    shared = ("instance","source","source_sha256","max_low","category")
    for file,keys in (("decomposition",("decomposition",)), ("incremental_association",("association",)),
                      ("ranking_reversal",("pairs","example_pairs")), ("pareto_changes",("pareto",))):
        dump(OUT/(file+".json"),[{key:r[key] for key in (*shared,*keys)} for r in results])
    print("8640 trajectories verified and decomposed",flush=True)


if __name__ == "__main__":
    main()
