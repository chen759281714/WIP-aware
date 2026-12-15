"""Freeze all candidate sources and budget prefixes before reading child outcomes."""
from collections import Counter, defaultdict
import csv
from time import perf_counter as now

from supply import (B, C, D, HERE, BUDGETS, SEEDS, Local, compact, digest, encode, intervals,
                    parent, phi, read, save, sha, table, tests)


def rankings(records, cost):
    keys = sorted(records)
    serial = {k: [records[k]["parent"], records[k]["kind"], k] for k in keys}
    plans = {}
    for i, seed in enumerate(SEEDS):
        t = now()
        order = sorted(keys, key=lambda k: digest([seed, *serial[k]]))
        cost["permutation"+str(i)] = now()-t
        if i < 5:
            plans["S0."+str(i+1)] = order
        else:
            plans["backup"] = order
    for scheme in ("S1","S2","S3"):
        t = now()
        def score(k):
            r = records[k]
            if scheme == "S1":
                return -r[scheme]
            return -max(0, r[scheme]) if r["reliable"] else 0
        plans[scheme] = sorted(order, key=score)
        cost["sort_"+scheme] = now()-t
    return plans


def main():
    tests()
    assert not (HERE/"frozen_selection.json").exists()
    manifest = read(C/"frozen_manifest.json")
    assert sha(C/"decision_candidates.json") == manifest["candidate_sha256"]
    dbase = read(D/"representation_summary.json")["coverage"]
    assert dbase["V0/IV-1/candidate"]["reference"] == 1326
    assert dbase["V0/IV-2/candidate"]["reference"] == 3301
    existing = read(D/"candidate_reference.json")["parents"]
    recovery = Counter()
    with (D/"candidate_recovery.csv").open() as handle:
        for row in csv.DictReader(handle):
            if row["kind"] in ("IV-1","IV-2"):
                assert row["V0"] == row["V1"] == row["V2"] == row["reference"] == "1"
                recovery[row["parent"],row["target"],row["edit"],row["encoding_sha256"]] += 1
    deps = read(C/"shortage_dependencies.json")
    gaps = {(r["parent"],r["episode"]):int(r["area"]) for r in csv.DictReader((C/"shortage_intervals.csv").open())}
    originals = defaultdict(list)
    for x in read(C/"decision_candidates.json"):
        if x["family"] == "C3_supply":
            originals[x["parent"]].append(x)
    assert sum(map(len, originals.values())) == 4627
    estimates, prices, scores, extended, selections = {}, {}, [], [], {}
    for source in existing:
        pid = source["parent"]
        path = B/"records"/source["source"]
        assert sha(path) == manifest["sources"][path.name]
        p = parent(pid)
        assert list(map(list,p.order)) == source["OS"] and p.f["MS"] == source["MS"]
        frozen = {tuple(edit): code for edit,code in source["encodings"]}
        candidates = Counter((tag, tuple(op),tuple(edit)) for label,tag,_,op,edit,_ in source["associations"]
                             if label.startswith("IV-"))
        prices[pid] = costs = {label: Counter() for label in ("OS","MS","extended")}
        t0 = now()
        model = Local(p)
        targets = {q["episode"]:q for q in deps[pid]["intervals"]}
        assert sum(gaps[pid,tag] for tag in targets) == p.point[1]
        costs["shared"] = now()-t0
        groups = defaultdict(list)
        t0 = now()
        for x in originals[pid]:
            edit = tuple(x["alternative"])
            op = tuple(x["event_op"])
            tag = x["target"]
            groups[edit].append(dict(op=op, tag=tag, source=x["id"], area=x["episode_area"],
                                     gap=x["episode"], prior=x["path"]["links"].get("replaced_predecessor")))
            candidates[tag,op,edit] -= 1
            recovery[pid,compact(tag),compact(edit),frozen[edit]] -= 1
            assert gaps[pid,tag] == x["episode_area"]
        costs["group_sources"] = now()-t0
        assert all(v==0 for v in candidates.values())
        pools = {"OS":{}, "MS":{}, "extended":{}}
        linked = {(s["tag"],s["op"]) for items in groups.values() for s in items}
        def record(edit, refs, section, estimated=None):
            cost = costs[section]
            t = now()
            refs.sort(key=lambda x: (p.eid[tuple(x["prior"] or x["op"]),"start"],x["op"],x["gap"],x["source"]))
            u = refs[0]["op"]
            cost["normalize"] += now()-t
            code = encode(p,edit)
            if section != "extended":
                assert frozen[edit] == code
            r = estimated if estimated is not None else model.analyze(u,edit,cost)
            t = now()
            r["S1"] = max(z["area"] for z in refs)
            cost["severity"] += now()-t
            r.update(code=code, extension=section=="extended", sources=refs)
            assert code not in estimates.setdefault(pid,{})
            estimates[pid][code] = r
            pools[section][code] = r
            slim = {k:v for k,v in r.items() if k not in ("operations","eligible","shifts")}
            (extended if section == "extended" else scores).append(slim)
        for edit, refs in groups.items():
            record(edit,refs,edit[0])
        t0 = now()
        additions = defaultdict(list)
        for tag,gap in targets.items():
            a,z = gap["segments"][0][0],gap["segments"][-1][1]
            for supply in gap["supply"]:
                u = tuple(supply["operation"]["op"])
                for m,_ in p.machine_choices(u):
                    edit = ("MS",*u,m)
                    if edit not in groups:
                        additions[edit].append(dict(op=u,tag=tag,area=gaps[pid,tag],gap=[a,z],
                                                    prior=None,source="C_supply_"+str(supply["event"]),
                                                    stage_D_target=(tag,u) in linked))
        cost = costs["extended"]
        cost["generation"] = now()-t0
        cost["checked"] = len(additions)
        for edit, refs in additions.items():
            u = refs[0]["op"]
            r = model.analyze(u,edit,cost)
            if r["new"] is None:
                continue
            t = now()
            b = r["buffer"]
            relevant = [s for s in refs if phi(p.gaps[b],p.low[b],r["shifts"],s["gap"])>0]
            cost["filter"] += now()-t
            if relevant:
                record(edit,relevant,"extended",r)
        selections[pid] = {}
        for section, pool in pools.items():
            if section == "extended":
                pool = {**pools["MS"],**pool}
            plans = rankings(pool,costs[section])
            if section != "OS":
                assert plans["S2"] == plans["S3"]
            if section=="extended":
                plans = {k:v for k,v in plans.items() if k in ("backup","S2")}
            budget = {name:{n:seq[:n] for n in BUDGETS} for name,seq in plans.items() if name!="backup"}
            selections[pid][section] = dict(order=plans,prefix=budget)
        print(pid, *(len(z) for z in pools.values()), flush=True)
    assert all(x==0 for x in recovery.values())
    save("local_supply_estimates.json",estimates)
    table("candidate_scores.csv",scores)
    table("extended_ms_candidates.csv",extended,fields=["parent","code","edit"])
    save("screen_times.json",prices)
    inputs = [C/"decision_candidates.json",C/"shortage_dependencies.json",C/"shortage_intervals.csv",
              D/"candidate_reference.json", D/"candidate_recovery.csv", D/"representation_summary.json",
              HERE/"protocol.md",HERE/"supply.py",HERE/"freeze.py",HERE/"local_supply_estimates.json",
              HERE/"candidate_scores.csv",HERE/"extended_ms_candidates.csv",HERE/"mechanism_tests.json"]
    save("frozen_selection.json",dict(seeds=SEEDS,parents=selections, hashes={
        str(path.relative_to(HERE.parent)):sha(path) for path in inputs},parent_sha256=manifest["sources"]))
    print(len(scores),len(extended))


if __name__=="__main__":
    main()
