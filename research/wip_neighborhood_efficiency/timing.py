"""Measure parent-only paths using canonical edits. Assert identical pools."""
from build import *
from structure import key
def bench():
    stats=load('times.json')
    for pid,d in load('candidate_sets.json').items():
        p=parent(pid);p.ranks={v:i for i,v in enumerate(p.order)}
        t=stats[pid];tick=now()
        comp={advance(p,u,tuple(v)) for u,f in p.roles.items() for v in f['alternatives']['same_machine']}
        comp.discard(None); t['comp']=now()-tick
        def match(n,ed):
            assert ed=={tuple(d['edits'][k]) for k in d['pools'][n]},(pid,n,len(ed))
        match('comp',comp)
        for mode in 'LG':
            tick=now()
            targets=[u for u,(_,s,c,r) in p.rows.items() if r>c and (mode=='L' or p.eid[u,'release'] in p.critical)]
            t[mode+'query']=now()-tick
            for i in '12':
                tick=now();es=set()
                for u in targets:
                    b=p.ops[u[0]][u[1]]['buffer_out'];c=p.eid[u,'complete'];r=p.eid[u,'release']
                    markers=[(c,p.rows[u][2])]
                    for e in p.logs[b][bisect_right(p.buf_ids[b],c):]:
                        if e['event_id']>=r:break
                        if e['action']=='take' and p.take_event(e)!=p.unblock[u]:markers.append((e['event_id'],e['time']))
                    for id_,tm in markers:
                        for j in p.residents(b,id_):
                            v=(j,p.unblock[u][1]);m=p.ms[v]
                            if p.eid[v,'start']<id_:continue
                            if i=='1':
                                w=p.occupancy(m,id_)
                                if w:es.add(advance(p,w,v))
                            elif tm<p.rows[v][1]:
                                es.update(('MS',*v,m2) for m2,_ in p.machine_choices(v) if not p.occupancy(m2,id_))
                es.discard(None);t[mode+i]=now()-tick;match(mode+i,es)
        tick=now();links=[]
        for b,seg in p.gaps.items():
            gaps=[]
            for x,y,w in seg:
                if w>=p.low[b]:continue
                if gaps and gaps[-1][1]==x:gaps[-1][1]=y
                else:gaps.append([x,y])
            puts=[(e['time'],tuple(key(p.events[e['cause_event_id']]))) for e in p.logs[b] if e['action']=='put']
            for a,z in gaps:
                first=True
                for tm,v in puts:
                    if tm<a:continue
                    if tm<=z or first or p.rows[v][1]<=z:links.append((a,z,tm,v))
                    if tm>z:first=False
        t['gap']=now()-tick
        for n in ['L3','L4']:
            tick=now();es=set()
            for a,z,tm,v in links:
                if n=='L3':
                    u=p.previous.get(v)
                    if u and p.rows[u][1]<p.rows[v][1] and max(0,tm+p.rows[u][1]-p.rows[v][1])<z and tm>a:
                        es.add(advance(p,u,v))
                else:
                    es.update(('MS',*v,m) for m,delta in p.machine_choices(v) if delta<0 and tm>a and max(0,tm+delta)<z)
            es.discard(None);t[n]=now()-tick;match(n,es)
        tick=now();model=Local(p)
        for k in d['pools']['L4']:
            e=d['edits'][k];r=model.analyze(tuple(e[1:3]),e,Counter())
            assert [r['S2'],r['reliable']]==d['s2'][k]
        t['S2']=now()-tick
    out('compact_times.json',stats)
if __name__=='__main__':bench()
