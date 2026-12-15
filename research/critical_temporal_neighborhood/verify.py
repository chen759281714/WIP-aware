from freeze_plan import *
def verify():
    counts=Counter()
    for pid,d in get('candidate_sets.json').items():
        rec=read(B/'records'/d['source']);p,ids,g,arcs,stats,_,_=restore_graph(rec)
        tr=rec['event_trace'];events=defaultdict(list)
        for e in tr['events']+[e for log in p.logs.values() for e in log]:
            events[e['time']].append(e)
        ready={(j,0) for j in p.ops};busy=set();observed={}
        def check(t,marker):
            for v in ready:
                if p.rows[v][1]<=t:continue
                for m,_ in p.machine_choices(v):
                    if m not in busy:observed.setdefault((*v,m),[t,marker])
        for t,es in sorted(events.items()):
            for e in sorted(es,key=lambda e:e['event_id']):
                if e.get('kind')=='start':
                    check(t,2*e['event_id']);ready.remove(operation(e));busy.add(e['machine'])
                if e.get('kind')=='release':busy.remove(e['machine'])
                if e.get('action')=='put':
                    op=operation(p.events[e['cause_event_id']])
                    ready.add((op[0],op[1]+1))
            check(t,2*max(e['event_id'] for e in es)+1)
        q=d['MS']
        assert observed=={tuple(q['edits'][k][1:]):v['site'][:2] for k,v in q['sources'].items() if v['site']}
        counts['sites']+=len(observed);counts['last_dispatch']+=sum(y%2 for x,y in observed.values())
        for kind in ['OS','MS']:
            r=d[kind];z=r['pools']
            counts[kind+'WoutsideR']+=len(set(z['W'])-set(z['R']))
            assert set(z['U'])==set(z['G'])|set(z['W'])
            counts[kind+'G']+=len(z['G'])
    print(counts);save('checks.json',counts)
if __name__=='__main__':verify()
