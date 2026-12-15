"""Instance-level threshold sensitivity on frozen random schedules."""
from collections import Counter, defaultdict
import gzip
import hashlib
from statistics import mean
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import rankdata

from experiments.validate_shortage_objective import stable_seed
from .freeze import BASELINE, HERE, MANIFEST, SEED, dump, inventory, read, sha
from .run import RAW

OUT = HERE / "results"
METRICS = ("empty","s25","s33","s50","s0")
PAIRS = (("empty","s33"),("s0","s33"),("s25","s33"),("s33","s50"),("s25","s50"))
LABELS = dict(empty="Empty time",s0="Weighted empty",s25="25%",s33="1/3",s50="50%")


def metrics(values):
    n = len(values)
    if not n:
        return dict(unique=0,ties=None,relative_spread=None,nonzero=None)
    ties = sum(c*(c-1)//2 for c in Counter(values).values())
    low,med,high = np.quantile(values,[.05,.5,.95])
    return dict(unique=len(set(values)),ties=ties/(n*(n-1)/2) if n>1 else None,
                relative_spread=float((high-low)/(med+1e-12)),nonzero=float(np.mean(values>0)))


def front(c, y, ids):
    strict = (c[:,None]<=c)&(y[:,None]<=y)&((c[:,None]<c)|(y[:,None]<y))
    return set(ids[~strict.any(axis=0)].tolist())


def instance_stats(item, rows):
    buffers = rows[0]["buffers"] if rows else {}
    details=[]
    for bid,b in buffers.items():
        areas = np.array([r["buffers"][bid]["areas"] for r in rows])
        delta = np.column_stack((areas[:,1]-areas[:,0],areas[:,2]-areas[:,1],areas[:,2]-areas[:,0]))
        details.append(dict(buffer=bid,capacity=b["capacity"],thresholds=b["thresholds"],
                            positive_prevalence=float(np.mean([r["buffers"][bid]["plus"]>0 for r in rows])),
                            nonzero=np.mean(areas>0,axis=0).tolist(),avg_area=np.mean(areas,axis=0).tolist(),
                            mean_delta=np.mean(delta,axis=0).tolist(),delta_nonzero=np.mean(delta!=0,axis=0).tolist()))
    columns={key:np.array([r[key] for r in rows]) for key in METRICS}
    ids=np.array([r["index"] for r in rows])
    c=np.array([r["makespan"] for r in rows])
    i,j=np.triu_indices(len(rows),1)
    fronts={k:front(c,y,ids) for k,y in columns.items()}
    comparisons={}
    for a,b in PAIRS:
        first,second=columns[a],columns[b]
        x,y=first[i]-first[j],second[i]-second[j]
        comparable=(x!=0)&(y!=0)
        reversal=(x*y<0)
        valid=(len(set(first))>1 and len(set(second))>1)
        union=fronts[a]|fronts[b]
        differs=(any(z["thresholds"][1]>1 for z in details) if a in ("empty","s0") else
                 any(z["thresholds"][("s25","s33","s50").index(a)] !=
                     z["thresholds"][("s25","s33","s50").index(b)] for z in details))
        examples=[]
        if reversal.any():
            pos=np.flatnonzero(reversal)[0]
            examples=[dict(index=rows[k]["index"],seed=rows[k]["seed"],makespan=rows[k]["makespan"],
                           first=int(first[k]),second=int(second[k])) for k in (i[pos],j[pos])]
        comparisons[f"{a}/{b}"] = dict(integer_changed=differs,
            spearman=float(np.corrcoef(rankdata(first),rankdata(second))[0,1]) if valid else None,
            reversed=int(reversal.sum()),comparable=int(comparable.sum()),
            one_tie=int(((x==0)^(y==0)).sum()),both_tie=int(((x==0)&(y==0)).sum()),
            reversal_rate=float(reversal.sum()/comparable.sum()) if comparable.any() else None,
            changed=bool(fronts[a]^fronts[b]),jaccard=len(fronts[a]&fronts[b])/len(union) if union else None,
            example=examples)
    ratios=[r["plus"]/r["s33"] for r in rows if r["s33"]>0]
    return dict(instance=item,n=len(rows),buffers=details, metrics={k:metrics(v) for k,v in columns.items()},
                comparisons=comparisons,fronts={k:sorted(v) for k,v in fronts.items()},
                plus_positive=sum(r["plus"]>0 for r in rows),
                plus_ratio=mean(ratios) if ratios else None,n_ratios=len(ratios),
                absolute_mean={k:float(np.mean([r[k] for r in rows])) if rows else None
                               for k in ("empty","s0","plus","s33")})


def summarize(values):
    values=[v for v in values if v is not None]
    return dict(n=len(values),mean=mean(values) if values else None,
                quantiles=np.quantile(values,[.05,.25,.5,.75,.95]).tolist() if values else None)


def bootstrap(rows,key,metric):
    cells=defaultdict(list)
    for r in rows:
        value=r["comparisons"][key][metric]
        if value is not None:
            cells[r["instance"]["cell"]].append(value)
    values=[mean(v) for v in cells.values()]
    if not values:
        return None
    draws=np.random.default_rng(SEED).choice(values,size=(5000,len(values)))
    return dict(cells=len(values),mean=mean(values),ci=np.quantile(draws.mean(axis=1),[.025,.975]).tolist())


def aggregate(rows,include_ci=False):
    result={}
    for a,b in PAIRS:
        key=f"{a}/{b}"
        subsets={"all":rows,"integer_changed":[r for r in rows if r["comparisons"][key]["integer_changed"]]}
        result[key]={}
        for label, subset in subsets.items():
            comp=[r["comparisons"][key] for r in subset]
            result[key][label]=dict(instances=len(comp),membership_changed=sum(p["changed"] for p in comp),
                reversed=sum(p["reversed"] for p in comp),comparable=sum(p["comparable"] for p in comp),
                **{k:summarize([p[k] for p in comp]) for k in ("spearman","reversal_rate","jaccard")})
            if include_ci:
                result[key][label]["cluster_bootstrap"]={k:bootstrap(subset,key,k)
                                                         for k in ("spearman","reversal_rate","changed")}
    return dict(n=len(rows),plus_instances=sum(r["plus_positive"]>0 for r in rows),
                plus_ratio=summarize([r["plus_ratio"] for r in rows]),
                comparisons=result,
                metrics={key:{k:summarize([r["metrics"][key][k] for r in rows])
                              for k in ("unique","ties","relative_spread","nonzero")}
                         for key in METRICS})


def plots(stats,summary):
    directory=OUT/"figures"
    directory.mkdir(exist_ok=True)
    fig,axs=plt.subplots(1,2,figsize=(11,4))
    keys=["/".join(pair) for pair in PAIRS]
    labels=[" / ".join(LABELS[p] for p in pair) for pair in PAIRS]
    for order,mode in enumerate(("all","integer_changed")):
        for ax,k in zip(axs,("spearman","reversal_rate")):
            values=[summary["comparisons"][key][mode][k]["mean"] for key in keys]
            ax.bar(np.arange(len(keys))+(order-.5)*.34,values,width=.32,
                   label="All instances" if order==0 else "Different integer references")
            ax.set_xticks(range(len(keys)),labels,rotation=24,ha="right")
            ax.set_ylabel("Mean within-instance "+("Spearman rho" if k=="spearman" else "strict reversal fraction"))
    axs[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(directory/"sensitivity.png",dpi=175)
    plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(10,4))
    capacities=sorted({b["capacity"] for row in stats for b in row["buffers"]})
    for index,label in enumerate(("25%","1/3","50%")):
        axs[0].plot(capacities,[(c+(4,3,2)[index]-1)//(4,3,2)[index] for c in capacities],marker="o",label=label)
    axs[0].set(xlabel="Buffer capacity",ylabel="Integer reference")
    axs[0].legend()
    groups=[[r["plus_ratio"] for r in stats if r["instance"]["cell"].endswith("_"+g) and
             r["plus_ratio"] is not None] for g in ("B1","B2","B3")]
    axs[1].boxplot(groups)
    axs[1].set_xticks((1,2,3),("B1","B2","B3"))
    axs[1].set(ylabel="Mean positive-stock share per instance",xlabel="Buffer configuration")
    fig.tight_layout()
    fig.savefig(directory/"rounding_and_components.png",dpi=175)
    plt.close(fig)


def main():
    manifest=read(MANIFEST)
    assert sha(MANIFEST)==MANIFEST.with_suffix(".sha256").read_text().strip()
    assert sha(HERE/"candidate_pool.json")==manifest["pool_sha256"]
    stats,counts,hashes,ratios=[],Counter(),{},[]
    for item in manifest["samples"]:
        path=RAW/(item["candidate"]+".json.gz")
        with gzip.open(path,"rt") as stream:
            raw=json.load(stream)
        assert raw["instance"]==item and [r["index"] for r in raw["schedules"]]==list(range(40))
        for row in raw["schedules"]:
            seed=stable_seed(SEED,item["physical_sha256"],row["index"],"threshold_independent_schedule")
            assert row["seed"]==seed
            assert row["encoding_sha256"]==hashlib.sha256(
                json.dumps([row["os"],row["ms"]],separators=(",",":")).encode()).hexdigest()
        counts.update(r["status"] for r in raw["schedules"])
        counts["duplicate_encoding"]+=sum(r["duplicate_of"] is not None for r in raw["schedules"])
        hashes[path.name]=sha(path)
        rows=[r for r in raw["schedules"] if r["status"]=="valid"]
        ratios.extend(r["plus"]/r["s33"] for r in rows if r["s33"])
        stats.append(instance_stats(item,rows))
    assert len(stats)==192 and sum(counts[k] for k in ("valid","invalid_encoding","decode_failure"))==7680
    summary=aggregate(stats,True)
    summary.update(counts=counts,schedule_plus_ratio=summarize(ratios),positive_stock_schedules=
                   sum(r["plus_positive"] for r in stats))
    strata={}
    for index in range(3):
        for label in sorted({r["instance"]["cell"].split("_")[index] for r in stats}):
            strata[label]=aggregate([r for r in stats if r["instance"]["cell"].split("_")[index]==label])
    capacity={}
    for r in stats:
        for b in r["buffers"]:
            capacity.setdefault(b["capacity"],[]).append(b)
    buffer_stats={}
    for cap,rows in capacity.items():
        buffer_stats[cap]=dict(buffers=len(rows),thresholds=rows[0]["thresholds"],
            positive_fraction=mean(b["positive_prevalence"] for b in rows),
            mean_delta=np.mean([b["mean_delta"] for b in rows],axis=0).tolist(),
            delta_nonzero=np.mean([b["delta_nonzero"] for b in rows],axis=0).tolist())
    ordered=sorted(stats,key=lambda r:r["instance"]["candidate"])
    weak=next(r for r in ordered if not r["comparisons"]["empty/s33"]["integer_changed"])
    changed=[r for r in ordered if r["comparisons"]["empty/s33"]["integer_changed"]]
    weak_non_equiv=min(changed,key=lambda r:r["metrics"]["s33"]["unique"])
    examples=dict(equivalent=weak,least_distinct_non_equivalent=weak_non_equiv)
    for key in ("s25/s33","s33/s50"):
        examples[key]=max((r for r in ordered if r["comparisons"][key]["reversal_rate"] is not None),
                          key=lambda r:r["comparisons"][key]["reversal_rate"])
    for name,value in (("summary",summary),("instances",stats),("strata",strata),("capacity",buffer_stats),
                       ("examples",examples),("raw_sha256",hashes)):
        dump(OUT/(name+".json"),value)
    plots(stats,summary)
    before,after=read(BASELINE),inventory()
    changed_files=sorted(k for k in before.keys()|after.keys() if before.get(k)!=after.get(k))
    dump(HERE/"protection.json",dict(files=len(before),changed=changed_files,baseline_sha256=sha(BASELINE)))
    assert not changed_files,changed_files


if __name__=="__main__":
    main()
