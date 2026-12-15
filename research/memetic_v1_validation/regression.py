"""仅使用历史输入和冻结输出，不导入旧算法。"""
from pathlib import Path
import json, gzip, sys, random, hashlib
from collections import Counter, defaultdict
H = Path(__file__).resolve().parent
R = H.parent
sys.path.insert(0, str(R.parent))
from src.algorithms import wip_dual_population_memetic as m


def plain(x):
    return json.loads(json.dumps(x))


def check(pid, label, x, y):
    if x != y:
        raise AssertionError((pid, label, str(x)[:350], str(y)[:350]))


def run():
    g = json.loads((R/'critical_temporal_neighborhood/candidate_sets.json').read_text())
    w = json.loads((R/'wip_neighborhood_efficiency/candidate_sets.json').read_text())
    scores = json.loads((R/'shortage_supply_guidance/local_supply_estimates.json').read_text())
    assert len(g) == 18 and g.keys() == w.keys()
    result, total, reasons = {}, Counter(), Counter()
    for pid,d in g.items():
        path = R/'wip_decision_controllability_stage_b/records'/d['source']
        assert hashlib.sha256(path.read_bytes()).hexdigest() == d['input']
        with gzip.open(path) as f:
            record = json.load(f)
        f = record['fixture']
        t = record['event_trace']
        ev = m.Evaluator(f['operations'],f['buffers'],random.Random(0),1)
        ms = {(j,i):v for j,i,v in f['MS']}
        key = tuple(map(tuple,f['OS'])), tuple(ms[v] for v in ev.index)
        x = ev.evaluate(key,'regression')
        check(pid,'objectives',list(x.objectives),d['point'])
        p = ev.resources(x)
        check(pid,'rows',p.rows,{tuple(u):tuple(row) for u,*row in t['rows']})
        check(pid,'events',list(map(vars,p.events.values())),t['events'])
        check(pid,'dependencies',list(map(vars,p.trace.active_dependencies)),t['edges'])
        check(pid,'inventory',p.logs,t['buffer_events'])
        check(pid,'triggers',p.unblock,{tuple(u):tuple(v) for u,v in t['triggers']})
        roles = p.dispatch()
        assert len(roles)==len(t['roles'])
        for row in t['roles']:
            u=tuple(row['chosen'])
            check(pid,'eligible',plain(roles[u]),row['eligible'])
            assert p.ids[u]['start']==row['start_id']
        gr=m.TemporalGraph(p)
        check(pid,'G1 nodes',sorted(gr.nodes),d['G1'])
        check(pid,'G1 arcs',gr.arcs,set(map(tuple,d['arcs'])))
        assert gr.added==sum(d['graph']['extra_nontight_edges'].values())
        # 独立检查实际机序及工艺弧，并沿全部弧重建最早时刻。
        incoming=defaultdict(list)
        for a,b,k in gr.edges:
            incoming[b].append((a,p.events[b].time-p.events[a].time-gr.slack[a,b,k]))
        reconstructed={}
        for i in sorted(p.events):
            reconstructed[i]=max((reconstructed[a]+cost for a,cost in incoming[i]),default=0)
            assert reconstructed[i]==p.events[i].time
        for (j,i),ids in p.ids.items():
            assert (ids['start'],ids['complete'],'processing') in gr.edges
            assert (ids['complete'],ids['release'],'completion_release') in gr.edges
            if i:
                assert (p.ids[j,i-1]['release'],ids['start'],'wip') in gr.edges
        for v,u in p.previous.items():
            assert (p.ids[u]['release'],p.ids[v]['start'],'machine') in gr.edges
        assert len(p.events)==3*len(p.ids)
        assert sum(len(v) for v in p.devices.values())==len(p.ids)
        summary=Counter(nodes=len(p.events),added=gr.added,dispatch=len(roles),roots=len(gr.roots))
        supply=m.Supply(p)
        for b,segments in supply.segments.items():
            assert sum((z-a)*max(0,p.low[b]-level) for a,z,level in segments)==p.stats['per_buffer_shortage_area'][b]
        # 以解码器实际检查序列做独立重放，验证成功与末次失败检查。
        ready,earlier=m.sites(p)
        observations={}
        micro=defaultdict(list)
        for e in t['events']+[e for log in p.logs.values() for e in log]:
            micro[e['time']].append(e)
        available={(j,0) for j in p.ops}
        busy=set()
        def checkpoint(tm,marker):
            for v in available:
                if p.rows[v][1]>tm:
                    for machine,_ in p.machine_choices(v):
                        if machine not in busy:
                            observations.setdefault((v,machine),(tm,marker))
        for tm,events in sorted(micro.items()):
            for e in sorted(events,key=lambda z:z['event_id']):
                if e.get('kind')=='start':
                    checkpoint(tm,2*e['event_id'])
                    available.remove((e['job'],e['op_idx']))
                    busy.add(e['machine'])
                if e.get('kind')=='release':
                    busy.remove(e['machine'])
                if e.get('action')=='put':
                    parent=p.events[e['cause_event_id']]
                    available.add((parent.job,parent.op_idx+1))
            assert not any(p.ms[v] not in busy for v in available)
            checkpoint(tm,2*max(e['event_id'] for e in events)+1)
        for v in p.ids:
            for machine,_ in p.machine_choices(v):
                q=earlier(v,machine,ready(v))
                check(pid,'earlier',q[:2] if q else None,observations.get((v,machine)))
        summary.update(sites=len(observations),last=sum(z%2 for _,z in observations.values()))
        diffs={}
        for label,pool in zip(('OS','MS','N3','N4'),m.neighborhoods(p,0)+m.neighborhoods(p,1)):
            temporal=label in ('OS','MS')
            expected=set(d[label]['pools']['G']) if temporal else set(w[pid]['pools']['L'+label[1]])
            found={}
            for c in pool.values():
                child=c.apply(key,ev.positions)
                ev.enc.validate_os(list(child[0]))
                ev.enc.build_ms_map(child[1])
                k=m.fingerprint(child)
                assert k not in found and child!=key
                found[k]=c
            diffs[label]=dict(extra=sorted(found.keys()-expected),missing=sorted(expected-found.keys()))
            check(pid,label,diffs[label],dict(extra=[],missing=[]))
            for k,c in found.items():
                if temporal:
                    a=c.sources[0]
                    check(pid,label+' source '+k,plain(a),d[label]['sources'][k])
                    summary[label+'A']+=int(bool(a['A']))
                    summary[label+'B']+=int(bool(a['B']))
                    summary[label+'AB']+=int(bool(a['A'] and a['B']))
                else:
                    check(pid,label+' supply '+k,sorted(plain(c.sources)),sorted(w[pid]['pools']['L'+label[1]][k]))
                if label=='N4':
                    pred=c.prediction
                    for j in ['ready','new','slot','S2','reliable','reasons']:
                        check(pid,k+j,plain(pred.get(j)),scores[pid][k].get(j))
                    reasons.update(pred['reasons'])
                    summary['reliable']+=int(pred['reliable'])
                    summary['positive']+=int(c.priority>0)
            if label=='N4':
                backup=sorted(found,key=lambda k:m.fingerprint([26121406,pid,'MS',k]))
                check(pid,'full order',sorted(backup,key=lambda k:-found[k].priority),w[pid]['ranking'])
            summary[label]=len(found)
        assert ev.fe==ev.decodes==1
        result[pid]=dict(counts=summary,objectives=d['point'],differences=diffs,source=d['input'])
        total.update(summary)
        print(pid,dict(summary),flush=True)
    expected=dict(nodes=25920,added=7025,OS=1403,OSA=880,OSB=992,OSAB=469,MS=1353,MSA=808,
                  MSB=1050,MSAB=505,N3=608,N4=3289,reliable=541,positive=540,sites=12945,last=1748)
    assert all(total[k]==v for k,v in expected.items()), total
    print(total,reasons)
    return dict(parents=result,totals=total,reasons=reasons)


if __name__=='__main__':
    (H/'regression.json').write_text(json.dumps(run(),indent=2))
