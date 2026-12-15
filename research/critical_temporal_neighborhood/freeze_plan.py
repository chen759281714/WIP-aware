from pathlib import Path
import sys,statistics as st
HOME=Path(__file__).resolve().parent
W=HOME.parent/'wip_neighborhood_efficiency'
sys.path.insert(0,str(W))
from build import advance,a,read,sha,supply,B,C,D,S,compact,digest,encode,resolve,SEEDS,BUDGETS,PolicyScheduler,now,Counter,defaultdict,json,csv
from views import operation
from bisect import bisect_right
def save(n,x):supply.save(HOME/n,x)
def tab(n,x):supply.table(HOME/n,x)
def get(n):return read(HOME/n)
def restore_graph(rec):
    tr=rec['event_trace'];nodes={e['event_id']:e for e in tr['events']}
    tick=now()
    stats,ids,_,g,*_=a.audit_graph(nodes,tr['edges'],rec['fixture'])
    arcs=[]
    for e in tr['edges']:
        x,y,k=a.edge_key(e)
        if y in g and (k=='processing' or nodes[x]['time']==nodes[y]['time']):
            assert x in g
            arcs.append((x,y,k))
    assert len(arcs)==stats['G1_edges']
    gt=now()-tick;tick=now()
    p=a.StateView(rec,nodes,*a.observed_state(tr,nodes),g)
    return p,ids,g,arcs,stats,gt,now()-tick
def sites(p,ids):
    # doubled event order: even = immediately before Start, odd = tick end
    ends=defaultdict(int);markers={};put={}
    for i,e in p.events.items():
        ends[e['time']]=max(ends[e['time']],i)
        if e['kind']=='start':markers[2*i]=e['time']
    for b,log in p.logs.items():
        for e in log:
            ends[e['time']]=max(ends[e['time']],e['event_id'])
            if e['action']=='put':put[b,e['job']]=e['event_id']
    for t,i in ends.items():markers[2*i+1]=t
    keys=sorted(markers)
    assert list(map(markers.get,keys))==sorted(markers.values())
    free=defaultdict(list)
    for m,vs in p.devices.items():
        last=-1
        for v in vs:
            free[m].append((last,2*ids[v]['start']))
            last=2*ids[v]['release']
        free[m].append((last,float('inf')))
    def ready(v):
        j,i=v;b=p.ops[j][i]['buffer_in']
        if b is None:
            assert i==0
            return -1
        z=put[b,j]
        assert ids[j,i-1]['release']<z<ids[v]['start'] and p.takes[v]['job']==j
        return 2*z
    def earlier(v,m,r):
        for start,end in free.get(m,[(-1,float('inf'))]):
            if end<=r:continue
            z=keys[bisect_right(keys,max(start,r))]
            if markers[z]>=p.rows[v][1]:break
            if z<=end:return [markers[z],z,start]
    return ready,earlier
def generate(p,ids,g,arcs,kind,strict):
    start={v for v,i in ids.items() if i['start'] in g}
    proc={operation(p.events[x]) for x,y,k in arcs if k=='processing'}
    hand={operation(p.events[x]):[x,y] for x,y,k in arcs if k=='machine'}
    pool={}
    if kind=='OS':
        for u,role in p.roles.items():
            for item in role['alternatives']['same_machine']:
                v=tuple(item)
                if strict and v not in start and u not in hand:continue
                edit=advance(p,u,v)
                if edit:
                    pool[edit]=dict(op=v,winner=u,dispatch=ids[u]['start'],A=ids[v]['start'] if v in start else None,B=hand.get(u))
    else:
        ready,earlier=sites(p,ids)
        for v,i in ids.items():
            if strict and v not in start:continue
            r=ready(v)
            for m,d in p.machine_choices(v):
                site=earlier(v,m,r)
                A=d<0 and v in proc
                B=site and v in start
                if (A or B) if strict else (d<0 or site):
                    pool[('MS',*v,m)]=dict(op=v,delta=d,ready=r,site=site,A=[i['start'],i['complete']] if A else None,B=i['start'] if B else None)
    return pool
def main():
    assert not (HOME/'frozen_selection.json').exists()
    prev=read(W/'frozen_selection.json')
    for n,h in prev['hashes'].items():assert sha(W/n)==h
    old=read(W/'candidate_sets.json');stats=read(W/'graph_validation.json')
    plans={};sets={};times={}
    for pid,d in old.items():
        path=B/'records'/d['source'];assert sha(path)==stats[pid]['input']
        rec=read(path);assert rec['policy']=='P1' and rec['id']==pid
        p,ids,g,arcs,graph,gt,it=restore_graph(rec)
        assert p.point==d['point'] and all(stats[pid][k]==v for k,v in graph.items())
        costs=times[pid]=dict(graph=gt,index=it)
        sets[pid]=dict(source=d['source'],input=sha(path),point=p.point,G1=sorted(g),arcs=arcs,graph=graph)
        plans[pid]={}
        for kind,n in [('OS','L1'),('MS','L2')]:
            for strict in (False,True):
                tick=now();pool=generate(p,ids,g,arcs,kind,strict)
                costs[kind+('G' if strict else 'R')]=now()-tick
                if not strict:full=pool
                else:assert pool=={e:x for e,x in full.items() if x['A'] or x['B']}
            tick=now()
            sources={};edits={}
            for e,w in full.items():
                k=encode(p,e);edits[k]=e;sources[k]=w
            assert len(full)==len(edits)
            G={k for k,w in sources.items() if w['A'] or w['B']}
            cap=d['pools'][n]
            for k in cap:
                e=d['edits'][k];assert encode(p,e)==k;edits[k]=e
            groups=dict(R=set(sources),G=G,W=set(cap),U=G|set(cap))
            if kind=='OS':assert groups['R']==set(d['pools']['comp'])
            costs[kind+'verify']=now()-tick
            sets[pid][kind]=dict(edits=edits,resource=cap,sources=sources,pools={j:sorted(v) for j,v in groups.items()})
            for j,keys in groups.items():
                tick=now()
                seq=[sorted(keys,key=lambda k:digest([seed,pid,kind,k]))[:10] for seed in SEEDS[:5]]
                costs[kind+j+'sample']=(now()-tick)/5
                plans[pid][kind+j]=seq
                if j=='W' or (j=='R' and kind=='OS'):assert seq==prev['parents'][pid][n if j=='W' else 'comp']
        print(pid,[[len(x) for x in sets[pid][k]['pools'].values()] for k in ['OS','MS']],flush=True)
    save('candidate_sets.json',sets);save('times.json',times)
    save('frozen_selection.json',dict(seeds=SEEDS[:5],budgets=BUDGETS,parents=plans,hashes={n:sha(HOME/n) for n in ['protocol.md','freeze_plan.py','candidate_sets.json']}))
if __name__=='__main__':main()
