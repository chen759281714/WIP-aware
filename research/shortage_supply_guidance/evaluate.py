"""Archive checks, followed by strictly frozen budget requests."""
from collections import Counter
from time import perf_counter as now
import csv
import json
import sys

from supply import (B,C,HERE,PolicyScheduler,area,compact,encode,parent,portions,read,resolve,
                    save,sha,table)


def actual_row(p,r,child):
    b = r["buffer"]
    op = tuple(r["target"])
    rows = {tuple(op):scr for op,*scr in child["rows"]}
    buffers = child["buffers"]
    log = buffers[b]
    lo, hi = p.window[b]
    end = max((t for t,w,kind,j in log if kind=="take"),default=lo)
    pieces = portions(log,lo,max(end,hi))
    fixed = area(pieces,p.low[b],lo,hi)
    actual = area(pieces,p.low[b],lo,end)
    before = p.production_stats["per_buffer_shortage_area"][b]
    times = rows[op][1:]
    gains = {x["tag"]:x["area"]-area(pieces,p.low[b],*x["gap"]) for x in r["sources"]}
    old_times = [x["time"] for x in p.logs[b] if x["action"]=="put"]
    new_times = [x[0] for x in log if x[2]=="put"]
    return dict(actual_scr=times,actual_advance=r["old"][2]-times[2],
                unchanged_supply=old_times==new_times, target_gains=gains, buffer_gain=before-actual,
                fixed_buffer_gain=before-fixed, parent_end=hi,child_end=end)


def archives(pid):
    return read(C/"validation_records"/(pid+".json.gz"))


def historic(data):
    original = {x["candidate"]:x for x in csv.DictReader((C/"mechanism_validation.csv").open())
                if x["family"]=="C3_supply"}
    rows=[]
    for pid,pool in data.items():
        p=parent(pid)
        old = archives(pid)
        children = {tuple(v["edit"]):v for v in old["replays"]}
        for result in old["outcomes"]:
            if result["family"]!="C3_supply":
                continue
            key=result["candidate"]
            source=original[key]
            edit=tuple(result["edit"])
            r=pool[encode(p,edit)]
            child=children[edit]
            detail=actual_row(p,r,child)
            assert detail["actual_scr"]==result["target_after"][1:]
            local=detail["target_gains"][result["target"]]
            assert local==result["local_delta"]==float(source["local_delta"])
            assert -result["shortage_delta_by_buffer"].get(r["buffer"],0)==detail["buffer_gain"]
            assert [child["point"][i]-p.point[i] for i in (0,1)]==[result["delta_M"],result["delta_S"]]
            ref = next(q for q in r["sources"] if q["source"]==key)
            rows.append(dict(**r,**detail,source=key,episode=result["target"],source_area=ref["area"],
                             episode_gain=local, gain_M=-result["delta_M"],gain_S=-result["delta_S"]))
    assert len(rows)==len(original)==66 and sum(x["episode_gain"]>0 for x in rows)==30
    table("historical_validation.csv",rows)
    for kind in ("OS","MS"):
        group=[r for r in rows if r["kind"]==kind]
        print(kind,len(group),len(set((r["parent"],r["code"]) for r in group)),
              Counter((r["reliable"],r["gain_S"]>0) for r in group))
    save("historical_check.json",dict(rows=len(rows),sha256=sha(HERE/"historical_validation.csv"),
                                      plan=sha(HERE/"frozen_selection.json")))


def evaluate(plan,data,stage):
    approved=read(HERE/"historical_check.json")
    assert approved["plan"]==sha(HERE/"frozen_selection.json")
    assert approved["sha256"]==sha(HERE/"historical_validation.csv")
    journal=HERE/"cache.jsonl"
    cache={}
    if journal.exists():
        for line in journal.read_text().splitlines():
            row=json.loads(line)
            key=row["parent"],row["code"]
            assert key not in cache and row["plan"]==approved["plan"]
            cache[key]=row
    if stage=="extended":
        assert (HERE/"main_done.json").exists()
    requests=0
    for pid,sections in plan["parents"].items():
        pool=data[pid]
        p=parent(pid)
        old = archives(pid)
        history={tuple(v["edit"]):v for v in old["replays"]}
        b_cache={tuple(v["edit"]):v["outcome"] for v in read(B/"records"/(pid+"_P1.json.gz"))["catalog"]}
        decoder=PolicyScheduler(p.ops,p.cfg,"P1")
        selected=[]
        for section in (["OS","MS"] if stage=="main" else ["extended"]):
            for seq in sections[section]["prefix"].values():
                selected.extend(seq["10"])
        requests+=len(selected)
        for code in dict.fromkeys(selected):
            if (pid,code) in cache:
                continue
            r=pool[code]
            edit=tuple(r["edit"])
            assert code==encode(p,edit)
            assert stage=="extended" or not r["extension"]
            detail={}
            decode=analyze=None
            if edit in history:
                point=history[edit]["point"]
                detail=actual_row(p,r,history[edit])
                source="C"
                if edit in b_cache:
                    assert b_cache[edit][:2]==point[:2]
            elif edit in b_cache:
                point=b_cache[edit]
                source="B"
            else:
                order,ms=resolve(p.order,p.ms,edit)
                start=now()
                m,schedule,buffers=decoder.decode(order,ms)
                decode=now()-start
                start=now()
                stats=decoder.analyze(schedule,buffers,m)
                analyze=now()-start
                point=[m,stats["shortage"]["total_shortage_area"]]
                assert m==max(x["release"] for x in schedule) and len(schedule)==len(order)
                child=dict(rows=[[(x["job"],x["op"]),x["machine"],x["start"],x["end"],x["release"]]
                                 for x in schedule],buffers=buffers)
                detail=actual_row(p,r,child)
                b=r["buffer"]
                assert detail["buffer_gain"]==p.production_stats["per_buffer_shortage_area"][b]-stats["shortage"]["per_buffer_shortage_area"][b]
                source="new"
            assert point[0]>0 and point[1]>=0
            row=dict(parent=pid,code=code,plan=approved["plan"],first_stage=stage,source=source,
                     kind=r["kind"],edit=edit,extension=r["extension"],buffer=r["buffer"],target=r["target"],
                     parent_M=p.point[0],parent_S=p.point[1],M=point[0],S=point[1],gain_M=p.point[0]-point[0],
                     gain_S=p.point[1]-point[1],decode_s=decode,analyze_s=analyze,**detail)
            with journal.open("a") as f:
                f.write(compact(row)+"\n")
            cache[pid,code]=row
        print(pid,requests,len(cache),flush=True)
    assert requests <= (2880 if stage=="main" else 180)
    table("evaluation_results.csv",list(cache.values()))
    save(stage+"_done.json",dict(logical=requests, cache_size=len(cache),
         sources=Counter(r["source"] for r in cache.values() if r["first_stage"]==stage)))


if __name__=="__main__":
    plan=read(HERE/"frozen_selection.json")
    for k,v in plan["hashes"].items():
        assert sha(HERE.parent/k)==v,k
    for k,v in plan["parent_sha256"].items():
        assert sha(B/"records"/k)==v
    data=read(HERE/"local_supply_estimates.json")
    mode=sys.argv[1]
    if mode=="historical":
        historic(data)
    else:
        assert mode in ("main","extended")
        evaluate(plan,data,mode)
