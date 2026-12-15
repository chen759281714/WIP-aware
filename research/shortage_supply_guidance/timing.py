"""Measure incremental screen costs and reproducing the parent candidate set."""
from collections import Counter, defaultdict
from statistics import mean
from time import perf_counter as now

from supply import B,HERE,Parent,read,save,portions,intervals,phi


def regenerate(p):
    result=defaultdict(list)
    for b,segments in p.gaps.items():
        times=[e for e in p.logs[b] if e["action"]=="put"]
        episodes=[]
        for a,z,w in segments:
            if w>=p.low[b]:
                continue
            if episodes and episodes[-1][1]==a:
                episodes[-1][1]=z
            else:
                episodes.append([a,z])
        for i,(a,z) in enumerate(episodes):
            outside=False
            for e in times:
                t=e["time"]
                if t<a:
                    continue
                event=p.events[e["cause_event_id"]]
                u=(event["job"],event["op_idx"])
                if t>z:
                    if outside and p.rows[u][1]>z:
                        continue
                    outside=True
                result[b].append((u,t,a,z,f"{b}:{i}"))
    return result


def generate(p,sources,kind):
    found=Counter()
    for b,refs in sources.items():
        for op,t,a,z,tag in refs:
            if kind=="MS":
                moves=[(("MS",*op,m),t+diff) for m,diff in p.machine_choices(op) if diff<0]
            else:
                moves=[(edit,t-p.rows[op][1]+start) for edit,start,_ in p.earlier_os(op)]
            for edit,early in moves:
                if phi(p.gaps[b],p.low[b],intervals([(t,max(0,early))]),(a,z))>0:
                    found[edit,tag]+=1
    return found


def measure(data,cache):
    raw=read(HERE/"screen_times.json")
    all_times={}
    for pid,pool in data.items():
        record=read(B/"records"/(pid+"_P1.json.gz"))
        t=now()
        p=Parent(record)
        load_time=now()-t
        t=now()
        sources=regenerate(p)
        query=now()-t
        real=[r for (parent_id,_),r in cache.items() if pid==parent_id and r["source"]=="new"]
        decode=mean(r["decode_s"] for r in real)
        analyze=mean(r["analyze_s"] for r in real)
        full=decode+analyze
        cost=raw[pid]
        result=dict(parent_index_setup_including_graph=load_time,queries=query,decode=decode,analyze=analyze,
                    complete=full,n_decoded=len(real),screen={},build={},raw=cost)
        for kind in ("OS","MS"):
            t=now()
            found=generate(p,sources,kind)
            build=now()-t
            assert found==Counter((tuple(r["edit"]),s["tag"]) for r in pool.values() if not r["extension"]
                                  and r["kind"]==kind for s in r["sources"])
            result["build"][kind]=build
            c=Counter(cost[kind])
            # Source grouping time is shared across types, split in proportion to source count.
            common=cost["shared"]+query+build+c["normalize"]+cost["group_sources"]*sum(found.values())/sum(
                len(r["sources"]) for r in pool.values() if not r["extension"])
            for strategy in ("S0","S1","S2","S3"):
                if strategy=="S0":
                    screen=common+mean(c["permutation"+str(i)] for i in range(5))
                else:
                    screen=common+c["permutation5"]+c["sort_"+strategy]
                    if strategy=="S1":
                        screen+=c["severity"]
                    else:
                        screen+=c["projection"]+c["constraints"]
                        screen+=c["single"] if strategy=="S2" or kind=="MS" else c["net"]
                result["screen"][kind+"_"+strategy]=dict(seconds=screen, equivalent_FE=screen/full)
        e=Counter(cost["extended"])
        ext=result["screen"]["MS_S2"]["seconds"]+sum(e[k] for k in (
            "generation","projection","constraints","single","normalize","filter","permutation5","sort_S2"))-c["permutation5"]-c["sort_S2"]
        result["screen"]["extended_S2"]=dict(seconds=ext,equivalent_FE=ext/full)
        all_times[pid]=result
    return all_times
