"""Parent-paired descriptive summaries of the frozen prefixes."""
from collections import Counter, defaultdict
from statistics import mean
from itertools import combinations
import csv
import json

from supply import HERE, BUDGETS, read, save, table, sha, digest, compact
from timing import measure


def avg(values):
    values = [x for x in values if x is not None]
    return mean(values) if values else None


def ranks(seq):
    sorted_values=sorted(seq)
    ties=defaultdict(list)
    for i,x in enumerate(sorted_values):
        ties[x].append(i)
    return [mean(ties[x]) for x in seq]


def spearman(pairs):
    if len(pairs)<2:
        return None
    a,b=map(ranks,zip(*pairs))
    x=[v-mean(a) for v in a]
    y=[v-mean(b) for v in b]
    scale=(sum(v*v for v in x)*sum(v*v for v in y))**0.5
    return sum(u*v for u,v in zip(x,y))/scale if scale else None


def prediction(records):
    reliable=[r for r in records if r["reliable"]]
    group=dict(total=len(records),reliable=len(reliable),parents=len({r["parent"] for r in reliable}),
               reasons=Counter(issue for r in records for issue in r["reasons"]),
               single_conflicts=sum(bool(r["single_conflicts"]) for r in records),
               calculated=sum(r["S2"] is not None for r in records))
    for field in ("S2","S3"):
        group[field]=dict(positive=sum(r[field]>0 for r in reliable),zero=sum(r[field]==0 for r in reliable),
                          negative=sum(r[field]<0 for r in reliable))
    if not records or "gain_S" not in records[0]:
        return group
    for field in ("actual_advance","buffer_gain","gain_S","episode_gain","fixed_buffer_gain"):
        values=[r for r in records if r.get(field) is not None]
        if not values:
            continue
        complete=[r for r in values if r["reliable"]]
        group[field]=dict(n=len(values),improved=sum(r[field]>0 for r in values),valid=len(complete),
                          valid_improved=sum(r[field]>0 for r in complete))
        for method in ("S2","S3"):
            pairs=[(r[method],r[field]) for r in complete]
            within=defaultdict(list)
            for r in complete:
                within[r["parent"]].append((r[method],r[field]))
            corrs=[spearman(a) for a in within.values()]
            group[field][method]=dict(sign_matches=sum((a>0)==(b>0) and (a<0)==(b<0) for a,b in pairs),
                                     MAE=avg(abs(a-b) for a,b in pairs),rho_parent=avg(corrs),
                                     informative_parents=sum(x is not None for x in corrs))
    group["unchanged_supply"]=sum(r.get("unchanged_supply",False) for r in records)
    group["no_net_despite_advance"]=sum(r["S2"]>0 and r["S3"]<=0 for r in reliable)
    return group


def metrics(rows):
    if not rows:
        return {"FE":0}
    pairs=[(x["gain_S"],x["gain_M"]) for x in rows]
    best=max(0,max(s for s,m in pairs))
    n=len(pairs)
    s0=rows[0]["parent_S"]
    values=dict(FE=n,best=best,relative=best/s0 if s0 else None,unit=best/n,
                signed_gain=mean(s for s,m in pairs),mean_gain_M=mean(m for s,m in pairs),
                hit=sum(s>0 for s,m in pairs)/n, S_safe=sum(s>0 and m>=0 for s,m in pairs)/n,
                M_safe=sum(m>0 and s>=0 for s,m in pairs)/n, both=sum(s>0 and m>0 for s,m in pairs)/n,
                dominate=sum(min(s,m)>=0 and max(s,m)>0 for s,m in pairs)/n,
                dominated=sum(max(s,m)<=0 and min(s,m)<0 for s,m in pairs)/n,
                trade=sum(s*m<0 for s,m in pairs)/n, equal=sum(s==m==0 for s,m in pairs)/n,
                M_loss_given_hit_count=sum(s>0 and m<0 for s,m in pairs),hit_count=sum(s>0 for s,m in pairs),
                extended_count=sum(r["extension"] for r in rows))
    assert abs(sum(values[k] for k in ("dominate","dominated","trade","equal"))-1)<1e-9
    return values


def aggregate(rows):
    keys={k for x in rows for k,v in x.items() if isinstance(v,(float,int)) and k!="budget"}
    return {k:avg(x.get(k) for x in rows) for k in sorted(keys)}


def pair(a,b,field="best"):
    diff=[a[k][field]-b[k][field] for k in a if k in b and a[k]["FE"] and b[k]["FE"]]
    return dict(n=len(diff),win=sum(d>0 for d in diff),tie=sum(d==0 for d in diff),
                loss=sum(d<0 for d in diff),delta=avg(diff))


def main():
    plan=read(HERE/"frozen_selection.json")
    data=read(HERE/"local_supply_estimates.json")
    cache={(x["parent"],x["code"]):x for x in map(json.loads,(HERE/"cache.jsonl").read_text().splitlines())}
    costs=measure(data,cache)
    save("runtime_summary.json",costs)
    prices=defaultdict(list)
    observed=defaultdict(list)
    for pid,pool in data.items():
        for code,r in pool.items():
            k="extended" if r["extension"] else r["kind"]
            prices[k].append(r)
            if (pid,code) in cache:
                observed[k].append({**r,**cache[pid,code]})
    summary=dict(main=read(HERE/"main_done.json"),extension=read(HERE/"extended_done.json"),
                 new_decodes=sum(r["source"]=="new" for r in cache.values()),
                 coverage={},observed={},historical={},overall={},paired={},instances={},timing={},overlap={})
    for k,rows in prices.items():
        st=prediction(rows)
        st["links"]=sum(len(r["sources"]) for r in rows)
        st["parents_all"]=len({r["parent"] for r in rows})
        st["gaps"]=len({(r["parent"],x["tag"]) for r in rows for x in r["sources"]})
        st["valid_links"]=sum(len(r["sources"]) for r in rows if r["reliable"])
        st["duration_change"]=Counter("longer" if r["processing_new"]>r["processing"] else
                                    "same" if r["processing_new"]==r["processing"] else "shorter" for r in rows)
        if k=="extended":
            st["D_linked_codes"]=sum(any(x["stage_D_target"] for x in r["sources"]) for r in rows)
            st["mean_advance"]=mean(r["advance"] for r in rows)
            st["mean_score"]=mean(r["S2"] for r in rows)
            st["by_time"]={}
            for relation,sign in (("shorter",-1),("same",0),("longer",1)):
                def match(r):
                    d=r["processing_new"]-r["processing"]
                    return (1 if d>0 else -1 if d<0 else 0)==sign
                all_rows=[r for r in rows if match(r)]
                picked=[r for r in observed[k] if match(r)]
                st["by_time"][relation]=dict(codes=len(all_rows),links=sum(len(r["sources"]) for r in all_rows),
                    selected=len(picked),reliable=sum(r["reliable"] for r in all_rows),
                    actual_earlier=sum(r["actual_advance"]>0 for r in picked),improved=sum(r["gain_S"]>0 for r in picked))
        summary["coverage"][k]=st
        summary["observed"][k]=prediction(observed[k])
    hist=defaultdict(list)
    for x in csv.DictReader((HERE/"historical_validation.csv").open()):
        r=data[x["parent"]][x["code"]]
        hist[x["kind"]].append({**r,**cache.get((x["parent"],x["code"]),{}),
            **{k:float(x[k]) for k in ("actual_advance","gain_M","gain_S","buffer_gain","episode_gain","fixed_buffer_gain")},
            "unchanged_supply":x["unchanged_supply"]=="True","source_id":x["source"]})
    for k,rows in hist.items():
        summary["historical"][k]=dict(**prediction(rows),distinct=len({(r["parent"],r["code"]) for r in rows}),
            local_up_global_down=sum(r["episode_gain"]>0 and r["gain_S"]<0 for r in rows))
    groups=defaultdict(dict)
    raw,extra=[],[]
    for pid,sections in plan["parents"].items():
        for kind,section in sections.items():
            base=sections["MS"] if kind=="extended" else section
            for n in BUDGETS:
                prefix=[]
                for label,seq in section["order"].items():
                    if label=="backup":
                        continue
                    method=label.split(".")[0]
                    size=min(n,len(seq),len(base["order"]["S2"]))
                    chosen=seq[:size]
                    rows=[cache[pid,k] for k in chosen]
                    result=metrics(rows)
                    if size:
                        premium=sum(data[pid][k]["reliable"] and data[pid][k][method]>0
                                    for k in chosen) if method in ("S2","S3") else None
                        screen=costs[pid]["screen"][kind+"_"+method]
                        result.update(positive_FE=premium,backup=1-premium/size if premium is not None else None,
                                      screen_seconds=screen["seconds"],equiv_FE=screen["equivalent_FE"],
                                      total_seconds=screen["seconds"]+size*costs[pid]["complete"])
                    full=dict(parent=pid,instance=pid.rsplit("_",1)[0],kind=kind,scheme=label,budget=n,
                              codes=chosen,**result)
                    if kind!="extended":
                        raw.append(full)
                    if method=="S0":
                        prefix.append(result)
                    else:
                        groups[kind,n,method][pid]=result
                    if kind=="extended":
                        base_codes=base["order"]["S2"][:size]
                        paired=metrics([cache[pid,k] for k in base_codes])
                        extra.append(dict(**full,base_codes=base_codes,base_available=len(base["order"]["S2"]),
                                    extended_available=len(seq),**{"base_"+k:v for k,v in paired.items()}))
                if prefix:
                    a=aggregate(prefix)
                    if a["FE"]:
                        for f in ("best","hit","signed_gain","unit","relative","dominate"):
                            vals=[r[f] for r in prefix if r[f] is not None]
                            if vals:
                                a[f+"_min"],a[f+"_max"]=min(vals),max(vals)
                    groups[kind,n,"S0"][pid]=a
    table("budget_comparison.csv",raw)
    table("extended_ms_comparison.csv",extra)
    for (k,n,m),records in groups.items():
        key=f"{k}_{n}_{m}"
        active=[v for v in records.values() if v["FE"]]
        overall=aggregate(active)
        overall["parents"]=len(active)
        overall["no_pool"]=len(records)-len(active)
        if m=="S0":
            batches=[aggregate([v for v in raw if v["kind"]==k and v["budget"]==n
                            and v["scheme"]==f"S0.{i}" and v["FE"]]) for i in range(1,6)]
            overall["batch_range"]={f:[min(row[f] for row in batches),max(row[f] for row in batches)]
                                    for f in ("hit","best","unit","relative","signed_gain","dominate")}
        summary["overall"][key]=overall
        for iid in sorted({pid.rsplit("_",1)[0] for pid in records}):
            summary["instances"].setdefault(iid,{})[key]=aggregate([v for pid,v in records.items()
                                                       if pid.rsplit("_",1)[0]==iid and v["FE"]])
    for k in ("OS","MS"):
        for n in BUDGETS:
            for ref,method in combinations(("S0","S1","S2","S3"),2):
                summary["paired"][f"{k}_{n}_{method}-{ref}"]={f:pair(groups[k,n,method],groups[k,n,ref],f)
                                                                for f in ("best","hit","signed_gain")}
            indices=[r[k]["order"] for r in plan["parents"].values()]
            summary["overlap"][f"{k}_{n}"]=dict(
                same_order=sum(x["S2"][:n]==x["S3"][:n] for x in indices),
                same_set=sum(set(x["S2"][:n])==set(x["S3"][:n]) for x in indices),
                mean_fraction=avg(len(set(x["S2"][:n])&set(x["S3"][:n]))/len(x["S2"][:n])
                                  for x in indices if x["S2"]))
    for n in BUDGETS:
        summary["paired"][f"extended_{n}"]={f:pair(groups["extended",n,"S2"],groups["MS",n,"S2"],f)
                                               for f in ("best","hit","signed_gain")}
    summary["timing"]={k:avg(v[k] for v in costs.values()) for k in
                       ("decode","analyze","complete","queries","parent_index_setup_including_graph")}
    for k in ("OS","MS","extended"):
        summary["timing"][k]=aggregate([v["raw"][k] for v in costs.values()])
        if k!="extended":
            summary["timing"][k]["build"]=mean(v["build"][k] for v in costs.values())
    examples={}
    for k,rows in observed.items():
        for label,predicate in [
            ("reliable_success",lambda r:r["reliable"] and r["S3"]>0 and r["gain_S"]>0),
            ("local_global_conflict",lambda r:r.get("buffer_gain",0)>0 and r["gain_S"]<0),
            ("reliable_global_loss",lambda r:r["reliable"] and r["S3"]>0 and r["gain_S"]<0),
            ("excluded_but_good",lambda r:not r["reliable"] and r["gain_S"]>0),
            ("supply_replacement",lambda r:r.get("unchanged_supply") and r.get("actual_advance",0)>0),
            ("negative_net",lambda r:r["reliable"] and r["S3"]<0 and r["S2"]>0),
            ("longer_machine_gain",lambda r:r["processing_new"]>r["processing"] and r["gain_S"]>0
                                        and r.get("actual_advance",0)>0)]:
            selected=[r for r in rows if predicate(r)]
            if selected:
                examples[k+"_"+label]=selected[0]
    save("counterexamples.json",examples)
    save("summary.json",summary)


if __name__=="__main__":
    main()
