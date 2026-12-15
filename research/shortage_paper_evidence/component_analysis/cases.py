"""Trace event-level cases without executing a scheduler."""
from collections import defaultdict
import gzip
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from research.shortage_paper_evidence.freeze import ROOT, dump, read
from research.shortage_validity.states import machine_states
from .analyze import METRICS, OUT, intervals

FIGURES = OUT / "figures"
COLORS = dict(processing="#2166ac", blocking="#e18b22", supply="#c3343e",
              ready_idle="#8869af", unknown="#343434", no_demand="#dddfe2")


def recover_records(data, row):
    """Recover uniquely determined times using put/take and fixed assignments."""
    ops, buffers = data["operations"], data["buffers"]
    assert not any(b.get("init_content") for b in buffers.values())
    stages = defaultdict(set)
    for job_ops in ops.values():
        for stage, op in enumerate(job_ops):
            stages[stage].update(op["machines"])
            assert (op.get("buffer_in") is None) == (stage == 0)
            assert (op.get("buffer_out") is None) == (stage == len(job_ops) - 1)
            if stage:
                assert op["buffer_in"] == job_ops[stage-1]["buffer_out"]
    assert sum(map(len, stages.values())) == len(set.union(*stages.values()))
    lookup = {}
    for bid, events in row["trace"].items():
        for time, _, action, job in events:
            if action in ("take","put"):
                assert (bid,action,job) not in lookup
                lookup[bid,action,job] = time
    first = defaultdict(list)
    records = []
    keys = [(j,i) for j, js in ops.items() for i in range(len(js))]
    assert len(keys) == len(row["ms"])
    for (job,stage), machine in zip(keys,row["ms"]):
        op=ops[job][stage]
        duration=int(op["machines"][machine])
        assert duration>0
        buffer_in, buffer_out = op.get("buffer_in"),op.get("buffer_out")
        if stage==0:
            first[machine].append((lookup[buffer_out,"put",job],job,duration))
            continue
        start=lookup[buffer_in,"take",job]
        end=start+duration
        release=lookup[buffer_out,"put",job] if buffer_out else end
        assert end<=release
        records.append(dict(job=job,op=stage,machine=machine,start=start,end=end,release=release))
    for machine, jobs in first.items():
        start=0
        for release,job,duration in sorted(jobs):
            end=start+duration
            assert end<=release
            records.append(dict(job=job,op=0,machine=machine,start=start,end=end,release=release))
            start=release
    assert max(r["release"] for r in records)==row["makespan"]
    stats, timeline=machine_states(ops,buffers,records,row["trace"],row["makespan"])
    assert all(row[k]==v for k,v in stats.items())
    return records,timeline


def archive(item):
    with gzip.open(ROOT/item["source"],"rt") as handle:
        return json.load(handle)["schedules"]


def ref(item, row):
    keys=("index","seed","encoding_sha256","makespan","s0","plus","s33","ratio",*METRICS)
    return dict(candidate=item["instance"]["candidate"], source=item["source"],
                source_sha256=item["source_sha256"], **{k:row[k] for k in keys})


def positive_segments(raw, component, bid):
    part=component["buffers"][bid]
    for start,end,level in intervals(raw["trace"][bid],[],max(e[1] for e in raw["trace"][bid]),raw["makespan"]):
        left,right=max(start,part["start"]),min(end,part["end"])
        if left<right and 0<level<part["low"]:
            yield left,right,level


def shared_eligibility(data):
    by_buffer = defaultdict(set)
    for ops in data["operations"].values():
        for op in ops:
            if op.get("buffer_in") is not None:
                by_buffer[op["buffer_in"]].add(tuple(sorted(op["machines"])))
    return all(len(sets)==1 for sets in by_buffer.values())


def event_cases(items):
    chosen={}
    full_eligibility=all(shared_eligibility(read(ROOT/item["instance"]["path"])) for item in items)
    for item in items:
        if item["max_low"]==1:
            continue
        data=read(ROOT/item["instance"]["path"])
        ops=data["operations"]
        for raw, comp in zip(archive(item),item["decomposition"]):
            if not comp["plus"]:
                continue
            records,timeline=recover_records(data,raw)
            by_machine=defaultdict(list)
            by_key={}
            for record in records:
                by_key[record["job"],record["op"]]=record
                by_machine[record["machine"]].append(record)
            for bid, part in sorted(comp["buffers"].items()):
                if not part["plus"]:
                    continue
                downstream=defaultdict(dict)
                puts={(t,j) for t,_,action,j in raw["trace"][bid] if action=="put"}
                for record in records:
                    if ops[record["job"]][record["op"]]["buffer_in"]==bid:
                        downstream[record["machine"]][record["start"]]=record
                for left,right,level in positive_segments(raw, comp,bid):
                    for machine, starts in sorted(downstream.items()):
                        first_start=min(r["start"] for r in by_machine[machine])
                        for a,b,status in timeline[machine]:
                            active=(status=="processing" and a<=left<right<=b)
                            target=starts.get(b)
                            waiting=(status=="supply" and a>first_start and target is not None
                                     and (b,target["job"]) in puts)
                            overlap=waiting and max(a,left)<min(b,right)
                            adjacent=waiting and right==a
                            for label, keep in (("continuous",active),("supply_overlap",overlap),
                                                ("supply_adjacent",adjacent)):
                                if keep and label not in chosen:
                                    picked=dict(**ref(item,comp),buffer=bid,machine=machine,
                                                positive_interval=[left,right,level],state_interval=[a,b,status],
                                                state_timing_verified=True,low=part["low"],buffer_components=part)
                                    if label.startswith("supply"):
                                        upstream=by_key[target["job"],target["op"]-1]
                                        picked.update(job=target["job"],upstream=upstream,downstream=target,
                                                      put=b,take=target["start"])
                                    chosen[label]=picked
                                    draw(label,raw,part,bid,timeline,machine,(left,right,a,b),picked)
                    if "continuous" in chosen and (("supply_adjacent" in chosen and full_eligibility)
                                                  or "supply_overlap" in chosen):
                        assert not(full_eligibility and "supply_overlap" in chosen)
                        chosen["all_input_buffers_shared_machine_eligibility"]=full_eligibility
                        return chosen
    chosen["all_input_buffers_shared_machine_eligibility"]=full_eligibility
    return chosen


def draw(label, raw, part, bid, timeline, machine, bounds, picked):
    span=max(bounds)-min(bounds)
    pad=max(10,span//2)
    lo=max(0,min(bounds)-pad)
    hi=min(raw["makespan"],max(bounds)+pad)
    fig,(wip,states)=plt.subplots(2,sharex=True,figsize=(10,4),
                                 gridspec_kw={"height_ratios":[2,1]})
    occupancy=sorted({t:level for t,level,_,_ in raw["trace"][bid]}.items())
    times, levels=zip(*occupancy)
    wip.step([*times, raw["makespan"]],[*levels,levels[-1]],where="post",color="#183655",linewidth=2)
    for left,right,level in intervals(raw["trace"][bid],[],max(e[1] for e in raw["trace"][bid]),raw["makespan"]):
        if max(left,lo)>=min(right,hi):
            continue
        left,right=max(left,part["start"]),min(right,part["end"])
        if left<right and level<part["low"]:
            wip.fill_between([left,right],level,part["low"],color="#90bee7" if level==0 else "#d8a9db")
    wip.axhline(part["low"],color="#555",linestyle="--",linewidth=1)
    wip.axvspan(bounds[0],bounds[1],facecolor="none",edgecolor="#845890",linestyle=":",linewidth=1.4)
    wip.set(ylabel=f"WIP in {bid}",title=f"{picked['candidate']} / schedule {raw['index']}")
    wip.legend(handles=[Patch(color="#90bee7",label="Weighted empty area"),
                        Patch(color="#d8a9db",label="Positive-stock deficit")],loc="upper right")
    machines=[machine]
    if "upstream" in picked:
        machines.append(picked["upstream"]["machine"])
    visible=set()
    for index,m in enumerate(machines):
        for a,b,status in timeline[m]:
            if max(a,lo)<min(b,hi):
                states.barh(index,b-a,left=a,height=.6,color=COLORS[status])
                visible.add(status)
    states.legend(handles=[Patch(color=COLORS[s],label=s) for s in sorted(visible)],
                  loc="upper center",bbox_to_anchor=(.5,-.44),ncol=len(visible))
    states.set_yticks(range(len(machines)),machines)
    states.set(xlabel="Model time",xlim=(lo,hi))
    fig.tight_layout()
    fig.savefig(FIGURES/f"{label}.png",dpi=170)
    plt.close(fig)


def summary_figures(items):
    associations=read(OUT/"incremental_association.json")
    fig,axs=plt.subplots(1,2,figsize=(10,4))
    for index,group in enumerate(("formal","unselected")):
        data=[r for r in items if r["instance"]["group"]==group]
        axs[0].hist([d["ratio"] for r in data for d in r["decomposition"] if d["ratio"] is not None],
                    bins=20,weights=[1/sum(d["ratio"] is not None for r in data for d in r["decomposition"])]*
                    sum(d["ratio"] is not None for r in data for d in r["decomposition"]),
                    alpha=.6,label=group)
        values=[r["association"]["partial"][METRICS[0]]["rho"] for r in associations
                if r["instance"]["group"]==group]
        axs[1].boxplot([v for v in values if v is not None],positions=[index+1])
    axs[0].set(xlabel="Positive-stock share of Shortage",ylabel="Schedule fraction")
    axs[0].legend()
    axs[1].set_xticks((1,2),("Formal","Unselected"))
    axs[1].set(ylabel="Partial rank correlation with post-start waiting")
    axs[1].axhline(0,color="#888",linewidth=.8)
    fig.tight_layout()
    fig.savefig(FIGURES/"composition_and_increment.png",dpi=170)
    plt.close(fig)


def main():
    items=read(OUT/"decomposition.json")
    primary=[r for r in items if r["instance"]["group"]=="unselected"]
    pairs={(r["instance"]["group"],r["instance"]["candidate"]):r["example_pairs"]
           for r in read(OUT/"ranking_reversal.json")}
    ordered=[(i,r) for i in primary for r in i["decomposition"]]
    high=max(ordered,key=lambda x:x[1]["ratio"] if x[1]["ratio"] is not None else -1)
    zero=next((i,r) for i,r in ordered if r["plus"]==0)
    cases=dict(high=ref(*high),zero=ref(*zero))
    for kind in ("agree","oppose"):
        for item in primary:
            indexes=pairs["unselected",item["instance"]["candidate"]].get(kind)
            if indexes:
                cases[f"reversal_{kind}"]=[ref(item,item["decomposition"][i]) for i in indexes]
                break
    cases.update(event_cases(primary))
    cases["unavailable"]=sorted(set(("continuous","supply_overlap","reversal_agree","reversal_oppose"))-cases.keys())
    dump(OUT/"examples.json",cases)
    summary_figures(items)
    summary=read(OUT/"summary.json")
    fig,ax=plt.subplots(figsize=(8.5,3.6))
    names=[]
    for index,(group,scope) in enumerate((g,s) for g in ("unselected","formal") for s in ("all","near")):
        d=summary[f"{group}:all"]["pairs"][scope]
        counts=[d.get("reversed_s_"+c,0) for c in ("agree","oppose","waiting_tie","undefined")]
        names.append(f"{group.title()} / {scope}")
        left=0
        for label,color,count in zip(("Full Shortage agrees","Weighted-empty agrees","Waiting tie","Unavailable"),
                                     ("#377aa9","#c25566","#aab2b9","#282828"),counts):
            part=count/sum(counts)
            ax.barh(index,part,left=left,color=color,label=label if index==0 else None)
            if part>.1:
                ax.text(left+part/2,index,f"{count:,}",ha="center",va="center",color="white")
            left+=part
    ax.set_yticks(range(len(names)),names)
    ax.set(xlim=(0,1),xlabel="Share of strict reversals")
    ax.legend(loc="upper center",bbox_to_anchor=(.5,1.22),ncol=2,fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES/"reversal_direction.png",dpi=170)
    plt.close(fig)


if __name__=="__main__":
    main()
