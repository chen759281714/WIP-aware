from freeze_plan import *
def audit():
    out=[];sets=get('candidate_sets.json')
    for pid,d in sets.items():
        ev={x['code']:x for x in map(json.loads,(HOME/(pid+'.jsonl')).read_text().splitlines())}
        old=list(map(json.loads,(W/(pid+'.jsonl')).read_text().splitlines()))
        nodes={z['event_id']:z for z in read(B/'records'/d['source'])['event_trace']['events']}
        start={operation(nodes[x]) for x in d['G1'] if nodes[x]['kind']=='start'}
        proc={operation(nodes[x]) for x,y,t in d['arcs'] if t=='processing'}
        for kind,n in [('OS','L1'),('MS','L2')]:
            q=d[kind];src=q['sources'];g=set(q['pools']['G']);w=set(q['pools']['W'])
            assert w<=src.keys()
            non={k for k in w if tuple(src[k]['op']) not in start}
            chosen={x['code'] for x in old if any(sel[0]==n for sel in x['selected'])}
            assert chosen=={k for k,x in ev.items() if any(sel[0]==kind+'W' for sel in x['selected'])}
            sub=dict(Wprevious=chosen,WprevCaptured=chosen&g,noncriticalCovered=non&g,noncriticalMissed=non-g)
            if kind=='MS':
                sub['startNotProcNotFaster']={k for k in g if tuple(src[k]['op']) not in proc and src[k]['delta']>=0}
            else:
                sub['B_other']={k for k in g if src[k]['B'] and tuple(src[k]['op'])!=operation(nodes[src[k]['B'][1]])}
            for label,pool in sub.items():
                seen=[ev[k] for k in pool&ev.keys()]
                out.append(dict(parent=pid,category=kind+label,size=len(pool),evaluated=len(seen),M=sum(x['gain_M']>0 for x in seen),dom=sum(x['dom'] for x in seen) if seen and 'dom' in seen[0] else sum(min(x['gain_M'],x['gain_S'])>=0 and max(x['gain_M'],x['gain_S'])>0 for x in seen)))
    tab('details.csv',out)
    for label in sorted(set(r['category'] for r in out)):
        print(label,[sum(r[k] for r in out if r['category']==label) for k in ['size','evaluated','M','dom']])
if __name__=='__main__':audit()
