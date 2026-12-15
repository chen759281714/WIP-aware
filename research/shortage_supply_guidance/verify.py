"""Read-only result verification. Recompute areas by an independent endpoint sweep."""
from collections import Counter,defaultdict
from statistics import mean
import csv
import json

from supply import HERE, B, BUDGETS, digest, read, sha, parent, encode, save, table


def verify_phi(p,row,single):
    b=row["buffer"]
    plan={op["op"][0]:op["new"][2] for op in row["operations"]
          if op["output"]==b and (not single or op["op"]==row["target"])}
    deltas=Counter()
    for event in p.logs[b]:
        if event["action"]=="put":
            deltas[plan.get(event["job"],event["time"])]+=1
        elif event["action"]=="take":
            deltas[event["time"]]-=1
    lo,hi=p.window[b]
    cuts=sorted(set(deltas)|{lo,hi})
    w=len(p.cfg[b].get("init_content") or [])
    total=0
    for a,z in zip(cuts,cuts[1:]):
        w+=deltas[a]
        if lo<=a<hi:
            total+=(z-a)*max(p.low[b]-w,0)
    return p.production_stats["per_buffer_shortage_area"][b]-total


def verify():
    plan=read(HERE/"frozen_selection.json")
    summary=read(HERE/"summary.json")
    for k,v in plan["hashes"].items():
        assert sha(HERE.parent/k)==v,k
    for k,v in plan["parent_sha256"].items():
        assert sha(B/"records"/k)==v
    estimates=read(HERE/"local_supply_estimates.json")
    selected, ext = set(),set()
    requests=Counter()
    evals={}
    for x in map(json.loads,(HERE/"cache.jsonl").read_text().splitlines()):
        k=x["parent"],x["code"]
        assert k not in evals and x["plan"]==sha(HERE/"frozen_selection.json")
        assert x["gain_M"]==x["parent_M"]-x["M"] and x["gain_S"]==x["parent_S"]-x["S"]
        evals[k]=x
    n_formula=0
    for pid,pool in estimates.items():
        p=parent(pid)
        for code,r in pool.items():
            assert encode(p,r["edit"])==code
            if r["S2"] is not None:
                assert verify_phi(p,r,True)==r["S2"] and verify_phi(p,r,False)==r["S3"]
                n_formula+=1
        for kind,index in plan["parents"][pid].items():
            eligible={c for c,r in pool.items() if (kind=="extended" and r["kind"]=="MS")
                      or (r["kind"]==kind and not r["extension"])}
            for label,seq in index["order"].items():
                assert len(eligible)==len(seq) and set(seq)==eligible
                seed=plan["seeds"][int(label[-1])-1] if label.startswith("S0.") else plan["seeds"][-1]
                def key(code):
                    r=pool[code]
                    value=0
                    if label=="S1":
                        value=max(x["area"] for x in r["sources"])
                    elif label in ("S2","S3") and r["reliable"]:
                        value=max(0,r[label])
                    return -value,digest([seed,pid,r["kind"],code])
                assert seq==sorted(eligible,key=key)
                if label=="backup":
                    continue
                for n in BUDGETS:
                    assert seq[:n]==index["prefix"][label][str(n)]
                requests[kind]+=len(seq[:10])
                (ext if kind=="extended" else selected).update((pid,c) for c in seq[:10])
    assert set(evals)==selected|ext
    assert requests["OS"]+requests["MS"]==summary["main"]["logical"]<=2880
    assert requests["extended"]==summary["extension"]["logical"]<=180
    assert len(ext-selected)==summary["extension"]["cache_size"]-summary["main"]["cache_size"]
    assert sum(v["source"]=="new" for v in evals.values())==summary["new_decodes"]
    assert len(list(csv.DictReader((HERE/"historical_validation.csv").open())))==66
    for name, count in (("candidate_scores",4377),("extended_ms_candidates",946),
                        ("budget_comparison",1152),("extended_ms_comparison",72),("evaluation_results",len(evals))):
        rows=list(csv.DictReader((HERE/(name+".csv")).open()))
        assert len(rows)==count
        if "comparison" in name:
            for row in rows:
                pid=row["parent"]
                chosen=json.loads(row["codes"])
                assert chosen==plan["parents"][pid][row["kind"]]["prefix"][row["scheme"]][row["budget"]]
                values=[evals[pid,c]["gain_S"] for c in chosen]
                assert len(values)==int(row["FE"]) and max([0]+values)==float(row["best"])
                assert abs(mean(values)-float(row["signed_gain"]))<1e-8
    save("checks.json",dict(verified=True,endpoint_recalculations=2*n_formula,full_encoding_checks=sum(map(len,estimates.values())),
         requests=requests,main_union=len(selected),extension_additional=len(ext-selected),unique_evaluated=len(evals),
         source_counts=Counter(v["source"] for v in evals.values()),plan_sha256=sha(HERE/"frozen_selection.json")))
    print(read(HERE/"checks.json"))


if __name__=="__main__":
    verify()
