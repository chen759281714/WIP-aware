from pathlib import Path
import sys,random,statistics as st
H=Path(__file__).resolve().parent
S=H.parent/'shortage_supply_guidance'
sys.path.insert(0,str(S))
from supply import *
import supply
sys.path.insert(0,str(D))
import audit as a
from structure import blocking,shortage
def out(n,x): supply.save(H/n,x)
def tab(n,x): supply.table(H/n,x)
def load(n):return read(H/n)
def canon(i,j):return ('OS',j,i) if i==j+1 else ('OS',i,j)
def advance(p,u,v):
    i,j=p.ranks[v],p.ranks[u]
    if i<=j or (v[1] and p.ranks[v[0],v[1]-1]>=j):return
    pool=p.roles[u]['eligible']
    if not any(tuple(x[0])==v for x in pool):return
    assert p.ms[u]==p.ms[v] and all(a.switched_rank(x[3],i,j)>=j for x in pool)
    return canon(i,j)
def build():
    ref=defaultdict(dict)
    for r in csv.DictReader((D/'candidate_recovery.csv').open()):
        if r['level']=='candidate':
            ref[r['parent']][r['kind'],r['target'],r['selected'],r['alternative'],tuple(json.loads(r['edit']))]=(r['encoding_sha256'],int(r['reference']))
    hist=read(S/'frozen_selection.json')
    scores=read(S/'local_supply_estimates.json')
    assert hist['seeds']==SEEDS
    results={}; checks=[]; graphs={}; plans={}; timings={}
    for pid in sorted(ref):
        path=B/'records'/(pid+'_P1.json.gz')
        assert sha(path)==hist['parent_sha256'][path.name]
        rec=read(path);tr=rec['event_trace']; assert rec['policy']=='P1'
        cost=timings[pid]=Counter()
        t=now()
        nodes={e['event_id']:e for e in tr['events']}
        stats,ids,_,g,_,_,_=a.audit_graph(nodes,tr['edges'],rec['fixture'])
        cost['graph']=now()-t
        t=now()
        obs=a.observed_state(tr,nodes)
        p=a.StateView(rec,nodes,*obs,g)
        cost['index']=now()-t
        projection=a.project(rec['fixture'],nodes)
        for d in projection.roles.values():d['alternatives']=a.classify(d)
        stats.update(a.verify_projection(projection,obs,tr))
        assert p.point==rec['point'][:2]
        p.critical=None
        ph,opts,codes,_,blocks,caps,gaps=a.operation_candidates(p)
        p.critical=g
        strict={u for u in p.unblock if p.rows[u][3]>p.rows[u][2] and p.eid[u,'release'] in g}
        assert {k:(codes[k[-1]],int(not k[0].startswith('III') or tuple(json.loads(k[1])) in strict)) for k in opts}==ref[pid]
        assert strict=={tuple(json.loads(r['op'])) for r in csv.DictReader((C/'critical_blocking.csv').open()) if r['parent']==pid and r['strict']=='True'}
        graphs[pid]=dict(stats,strict=sorted(strict),positive=len(blocks),gaps=len(gaps),input=sha(path))
        old=defaultdict(set); new=defaultdict(set)
        labels={'I-1':'comp','III-1':'L1','III-2':'L2','IV-1':'L3','IV-2':'L4'}
        for (lab,target,u,v,e),w in opts.items():
            if lab in labels:
                name=labels[lab]; key=(target,u,v,codes[e])
                old[name].add(key)
                if name in ('L1','L2') and tuple(json.loads(target)) in strict:old['G'+name[1]].add(key)
        pools={n:defaultdict(list) for n in ('comp','L1','L2','G1','G2','L3','L4')}
        edits={}
        def put(n,target,u,v,e,w):
            if not e:return
            k=encode(p,e); edits[k]=e
            pools[n][k].append([target,u,v,w])
            new[n].add((compact(target),compact(u),compact(v),k))
        t=now()
        for u,d in p.roles.items():
            for item in d['alternatives']['same_machine']:
                v=tuple(item);put('comp',(u,v),u,v,advance(p,u,v),d['start_id'])
        cost['comp']=now()-t
        for mode in ['L','G']:
            t=now()
            targets=[x for x in caps if mode=='L' or x['op'] in strict]
            cost[mode+'query']=now()-t
            for idx in '12':
                n=mode+idx;t=now()
                for x in targets:
                    b=x['buffer'];z=x['op']
                    markers=[(p.eid[z,'complete'],x['complete'])]+[(q['event'],q['time']) for q in x['opportunities'] if not q['won']]
                    for marker,time in markers:
                        for job in p.residents(b,marker):
                            v=(job,x['actual_trigger'][1])
                            if p.eid[v,'start']<marker:continue
                            m,s,c,r=p.rows[v];u=p.occupancy(m,marker)
                            w=[b,marker,time,m,u]
                            if idx=='1' and u:
                                put(n,z,u,v,advance(p,u,v),w)
                            if idx=='2' and time<s:
                                for m2,_ in p.machine_choices(v):
                                    if not p.occupancy(m2,marker):put(n,z,None,v,('MS',*v,m2),w)
                cost[n]=now()-t
        t=now(); rows=[]
        shortage(p,lambda r:rows.append(r) if r['family']=='C3_supply' else None)
        cost['gap']=now()-t
        for n in ['L3','L4']:
            t=now()
            for r in rows:
                e=tuple(r['alternative']);u,v=a.source_relation(p,r)
                if e[0]=='OS' and n=='L3':
                    assert u==p.previous[v]
                    if e!=advance(p,u,v):continue
                elif e[0]=='MS' and n=='L4':assert dict(p.machine_choices(v))[e[-1]]<0
                else:continue
                put(n,r['target'],u,v,e,[r['buffer'],r['episode'],r['episode_area']])
            cost[n]=now()-t
        for n in pools:
            if n in ('G1','G2'):assert new[n]<=new['L'+n[1]]
            if n in ('L1','L3'):assert pools[n].keys()<=pools['comp'].keys()
            for k in sorted(old[n]|new[n]):
                status='same' if k in old[n]&new[n] else 'added' if k in new[n] else 'removed'
                checks.append(dict(parent=pid,group=n,target=k[0],winner=k[1],controlled=k[2],code=k[3],status=status))
        t=now(); model=Local(parent(pid)); s2={}
        for k in pools['L4']:
            r=scores[pid][k];assert not r['extension']
            z=model.analyze(tuple(r['target']),edits[k],Counter())
            assert all(z[j]==r[j] for j in ['S2','reliable'])
            s2[k]=[z['S2'],z['reliable']]
        cost['S2']=now()-t
        seq=plans[pid]={}; sizes={}
        for n,pool in pools.items():
            t=now();sizes[n]=len(pool)
            kind='OS' if n in ('comp','L1','G1','L3') else 'MS'
            seq[n]=[sorted(pool,key=lambda k:digest([seed,pid,kind,k]))[:10] for seed in SEEDS[:5]]
            cost[n+'sample']=(now()-t)/5
        t=now()
        ranking=sorted(sorted(s2,key=lambda k:digest([SEEDS[5],pid,'MS',k])),key=lambda k:-max(0,s2[k][0]) if s2[k][1] else 0)
        cost['sort']=now()-t
        assert ranking==hist['parents'][pid]['MS']['order']['S2']
        assert seq['L4']==[hist['parents'][pid]['MS']['order']['S0.'+str(i)][:10] for i in range(1,6)]
        seq['S4']=[ranking[:10]];sizes['S4']=len(ranking)
        for n in ['OS','MS','short']:
            t=now();space=[];ends=[];size=0
            for i,v in enumerate(p.order):
                if n=='OS':
                    lo=1+p.ranks[v[0],v[1]-1] if v[1] else 0
                    size+=i-lo;ends.append(size)
                else:space.extend(('MS',*v,m) for m,d in p.machine_choices(v) if n=='MS' or d<0)
            if n!='OS':size=len(space)
            sizes[n]=size;cost[n]=now()-t;t=now();seq[n]=[]
            for seed in SEEDS[:5]:
                line=[]
                for j in random.Random(digest([seed,pid,n])).sample(range(size),min(size,10)):
                    i=bisect_right(ends,j)
                    e=canon(i,i+j-ends[i]) if n=='OS' else space[j]
                    k=encode(p,e);edits[k]=e;line.append(k)
                seq[n].append(line)
            cost[n+'sample']=(now()-t)/5
        results[pid]=dict(point=p.point,source=path.name,sizes=sizes,pools=pools,edits=edits,s2=s2,ranking=ranking)
        print(pid,sizes,flush=True)
    tab('candidate_consistency.csv',checks)
    out('graph_validation.json',graphs);out('candidate_sets.json',results);out('times.json',timings)
    out('frozen_selection.json',dict(seeds=SEEDS,budgets=BUDGETS,parents=plans,hashes={n:sha(H/n) for n in ['protocol.md','build.py','candidate_sets.json','graph_validation.json','candidate_consistency.csv']}))
if __name__=='__main__':
    assert not (H/'frozen_selection.json').exists()
    build()
