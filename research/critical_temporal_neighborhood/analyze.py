from freeze_plan import *
from functools import lru_cache
def mean(xs):
    xs=[x for x in xs if x!=None]
    return st.mean(xs) if xs else None
def means(rows):
    return {k:mean(r[k] for r in rows) for k in rows[0]} if rows else {}
def main():
    sets=get('candidate_sets.json');plan=get('frozen_selection.json');cost=get('times.json');prior=read(W/'compact_times.json')
    for n,h in plan['hashes'].items():assert sha(HOME/n)==h
    data={};rows=[];ov=[];triggers=[];examples={};budget=[];pairs=[];grouped=[];comparisons=[]
    for pid,d in sets.items():
        rs=list(map(json.loads,(HOME/(pid+'.jsonl')).read_text().splitlines()))
        assert len(rs)==len(get('tasks/'+pid+'.json'))
        data[pid]={x['code']:x for x in rs};assert len(data[pid])==len(rs)
        t=cost[pid];new=[r for r in rs if not r['history']]
        t['decode']=mean(r['decode'] for r in new);t['analysis']=mean(r['analysis'] for r in new)
        t['L1']=prior[pid]['L1']+prior[pid]['Lquery'];t['L2']=prior[pid]['L2']+prior[pid]['Lquery']
        rec=read(B/'records'/d['source'])
        nodes={e['event_id']:e for e in rec['event_trace']['events']}
        proc={x for x,y,j in d['arcs'] if j=='processing'}
        unb={x:y for x,y,j in d['arcs'] if j=='unblocking'}
        starts={operation(nodes[x]):x for x in d['G1'] if nodes[x]['kind']=='start'}
        for r in rs:
            m,s=r['gain_M'],r['gain_S']
            r.update(dom=min(m,s)>=0 and max(m,s)>0,trade=m*s<0,loss=max(m,s)<=0 and min(m,s)<0,equal=m==s==0)
        for kind in ['OS','MS']:
            q=d[kind];src=q['sources'];z={j:set(v) for j,v in q['pools'].items()}
            G=z['G'];w=z['W']
            A={k for k,x in src.items() if x['A']};Bset={k for k,x in src.items() if x['B']}
            controlled=defaultdict(set)
            for k in G:controlled[tuple(src[k]['op'])].add(k)
            z.update(A=A,B=Bset,AB=A&Bset,Aonly=A-Bset,Bonly=Bset-A,shared=G&w,Gonly=G-w,Wonly=w-G,
                     Wnoncritical={k for k in w if tuple(src[k]['op']) not in starts},
                     startNoProcessing={k for k in G if tuple(src[k]['op']) in starts and starts[tuple(src[k]['op'])] not in proc},
                     trigger={k for k in G if starts.get(tuple(src[k]['op'])) in unb})
            z['triggerOnly']=z['trigger']&z['startNoProcessing']
            for x,y in unb.items():
                v=operation(nodes[x]);ks=controlled[v]
                triggers.append(dict(parent=pid,kind=kind,start=x,release=y,taker=v,blocked=operation(nodes[y]),processing=x in proc,codes=sorted(ks),W=sorted(w&ks),evaluated=sorted(ks&data[pid].keys()),improved=sorted(k for k in ks&data[pid].keys() if data[pid][k]['gain_M']>0)))
            for label,pool in z.items():
                for scope in ['history','combined','main']:
                    obs=[data[pid][k] for k in sorted(pool&data[pid].keys()) if scope=='combined' or data[pid][k]['history' if scope=='history' else 'selected']]
                    ov.append(dict(parent=pid,kind=kind,label=label,scope=scope,size=len(pool),available=int(bool(pool)),evaluated=len(obs),improved=sum(r['gain_M']>0 for r in obs),dom=sum(r['dom'] for r in obs),trade=sum(r['trade'] for r in obs)))
                    if scope=='combined':
                        for r in obs:
                            k=r['code'];r.setdefault('labels',[]).append(label)
                            if label in ('Gonly','Wonly','triggerOnly','shared','Bonly') and r['gain_M']!=0:
                                name=kind+'_'+label+('_success' if r['gain_M']>0 else '_failure')
                                examples.setdefault(name,dict(**r,source=src[k],capacity=q['resource'].get(k),point=d['point']))
        rows.extend(rs)
    count=get('counts.json')
    assert sum(len(r['selected']) for r in rows)==count['logical']
    assert sum(not r['history'] for r in rows)==count['new']
    tab('evaluation_results.csv',rows);tab('candidate_overlap.csv',ov);tab('unblocking.csv',triggers);save('counterexamples.json',examples)
    sums=[]
    for kind,label,scope in dict.fromkeys((r['kind'],r['label'],r['scope']) for r in ov):
        subset=[r for r in ov if (r['kind'],r['label'],r['scope'])==(kind,label,scope)]
        sums.append(dict(kind=kind,label=label,scope=scope,**{j:sum(r[j] for r in subset) for j in list(subset[0])[4:]}))
    tab('overlap_summary.csv',sums)
    @lru_cache(None)
    def metric(pid,n,b):
        t=cost[pid];kind=n[:2];mode=n[2];res=[]
        shared=t['index']+(t['graph'] if mode in 'GU' else 0)
        gen=(t[kind+('G' if mode=='U' else mode)] if mode!='W' else 0)+(t['L1' if kind=='OS' else 'L2'] if mode in 'WU' else 0)
        prep=shared+gen+t[n+'sample'];fe=t['decode']+t['analysis']
        for line in plan['parents'][pid][n]:
            vals=[data[pid][k] for k in line[:b]]
            f=len(vals);gains=[r['gain_M'] for r in vals];best=max([0]+gains)
            sec=prep+f*fe
            res.append(dict(FE=f,best=best,relative=best/sets[pid]['point'][0],hit=mean(m>0 for m in gains),signed=mean(gains),perFE=best/f if f else None,
                seconds=sec,perSec=best/sec,prep=prep,extraFE=prep/fe,**{k:mean(r[k] for r in vals) for k in ['dom','trade','equal','loss']}))
        return means(res)
    insts=['all']+sorted({pid.rsplit('_',1)[0] for pid in sets})
    for kind in ['OS','MS']:
        for b in BUDGETS:
            for j in 'RGWU':
                n=kind+j
                for pid in sets:budget.append(dict(parent=pid,group=n,budget=b,**metric(pid,n,b)))
                for inst in insts:
                    vals=[metric(pid,n,b) for pid in sets if inst=='all' or pid.startswith(inst)]
                    grouped.append(dict(group=n,budget=b,instance=inst,available=sum(x['FE']>0 for x in vals),full=sum(x['FE']==b for x in vals),median=st.median(x['best'] for x in vals),**means(vals)))
            for pair in ['GR','GW','UG','UW','WR','UR']:
                for mode in ['call','common','full']:
                    tmp=[]
                    for pid,d in sets.items():
                        f=min(b,*(len(d[kind]['pools'][j]) for j in pair))
                        if (mode=='common' and not f) or (mode=='full' and f!=b):continue
                        x,y=[metric(pid,kind+j,b if mode=='call' else f) for j in pair]
                        row=dict(parent=pid,kind=kind,pair=pair,mode=mode,budget=b,diff=x['best']-y['best'],**{s+k:v for s,q in [('a',x),('b',y)] for k,v in q.items()})
                        pairs.append(row);tmp.append(row)
                    for inst in insts:
                        z=[r for r in tmp if inst=='all' or r['parent'].startswith(inst)]
                        ds=[r['diff'] for r in z]
                        comparisons.append(dict(instance=inst,kind=kind,pair=pair,mode=mode,budget=b,N=len(z),win=sum(v>0 for v in ds),tie=ds.count(0),loss=sum(v<0 for v in ds),delta=mean(ds),median=st.median(ds) if ds else None,**{k:mean(r[k] for r in z) for k in ['abest','bbest','ahit','bhit','adom','bdom']}))
    tab('budget_comparison.csv',budget);tab('paired_comparison.csv',pairs);tab('groups.csv',grouped);tab('pairs.csv',comparisons)
    save('runtime_summary.json',dict(costs=cost,groups=grouped))
    save('measures.json',dict(**count,new_decodes=count['new'],checks=get('checks.json'),groups=[r for r in grouped if r['instance']=='all'],pairs=[r for r in comparisons if r['instance']=='all'],overlap=sums))
if __name__=='__main__':main()
