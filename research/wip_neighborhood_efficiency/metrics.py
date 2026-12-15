from build import *
from itertools import combinations
def avg(x):
    z=[v for v in x if v!=None];return st.mean(z) if z else None
def means(rows):
    return {k:avg(r[k] for r in rows) for k in rows[0]} if rows else {}
def evaluate():
    req=load('requests.json');plans=load('frozen_selection.json')['parents'];sets=load('candidate_sets.json');times=load('compact_times.json');graphs=load('graph_validation.json')
    data={};ev=[];availability=[];over=[];budget=[];paired=[];agg=[];pairs=[];perinst=[]
    for pid,d in sets.items():
        rs=[json.loads(l) for l in (H/(pid+'.jsonl')).read_text().splitlines()]
        ev.extend(rs);data[pid]={x['code']:x for x in rs}
        assert len(rs)==len(data[pid])==len(req['tasks'][pid])
        t=times[pid]
        t['decode'],t['analyze']=[avg(x['time'][i] for x in rs if x['time'] and not x['cap']) for i in range(2)]
        t['audit_FE']=avg(sum(x['time']) for x in rs if x['time'] and x['cap'])
        g=graphs[pid]
        for n,size in d['sizes'].items():
            src=d['pools'].get('L4' if n=='S4' else n,{})
            availability.append(dict(parent=pid,group=n,positive=g['positive'],critical=len(g['strict']),gaps=g['gaps'],codes=size,links=sum(len(set(compact(i[:3]) for i in v)) for v in src.values()) if src else size,witnesses=sum(map(len,src.values())) if src else size,
             reason='available' if size else 'no_block' if not g['positive'] else 'no_critical' if n.startswith('G') and not g['strict'] else 'no_edit',**{'reach'+str(b):int(size>=b) for b in BUDGETS}))
        for x,y in combinations(d['pools'],2):
            A=set(d['pools'][x]);Z=set(d['pools'][y])
            for n,m,group in [(x,y,A-Z),(y,x,Z-A),(x+'='+y,'shared',A&Z)]:
                seen=[data[pid][k] for k in sorted(group&data[pid].keys()) if data[pid][k]['selected']]
                over.append(dict(parent=pid,group=n,against=m,count=len(group),main_seen=len(seen),M=sum(r['gain_M']>0 for r in seen),S=sum(r['gain_S']>0 for r in seen),examples=[r['code'] for r in seen if max(r['gain_M'],r['gain_S'])>0][:3]))
    tab('evaluation_results.csv',ev);tab('availability_summary.csv',availability);tab('candidate_overlap.csv',over)
    def metric(pid,n,b):
        t=times[pid];fe=t['decode']+t['analyze']
        z='L4' if n=='S4' else n
        shared=0 if n in ['OS','MS','short'] else t['index']+(t['graph'] if n.startswith('G') else 0)
        marginal=t[z]+(t['S2']+t['sort'] if n=='S4' else t[z+'sample'])
        if z in ['L3','L4']:marginal+=t['gap']
        if z in ['G1','G2','L1','L2']:marginal+=t[z[0]+'query']
        rows=[]
        for line in plans[pid][n]:
            values=[(data[pid][k]['gain_M'],data[pid][k]['gain_S']) for k in line[:b]]
            f=len(values);sec=shared+marginal+fe*f
            r=dict(FE=f,seconds=sec,marginal=marginal,shared=shared,equiv=(shared+marginal)/fe)
            for i,j in enumerate('MS'):
                gains=[v[i] for v in values];best=max([0]+gains);base=sets[pid]['point'][i]
                r.update({j+'best':best,j+'rel':best/base if base else None,j+'signed':avg(gains),j+'hit':avg(x>0 for x in gains),j+'perFE':best/f if f else None,j+'perSec':best/sec})
            for key,fun in dict(Msafe=lambda x,y:x>0 and y>=0,Ssafe=lambda x,y:y>0 and x>=0,both=lambda x,y:min(x,y)>0,dom=lambda x,y:min(x,y)>=0 and max(x,y)>0,loss=lambda x,y:max(x,y)<=0 and min(x,y)<0,trade=lambda x,y:x*y<0,equal=lambda x,y:x==y==0).items():
                r[key]=avg(fun(*v) for v in values)
            rows.append(r)
        return means(rows)
    from functools import lru_cache
    metric=lru_cache(None)(metric)
    instances=sorted({p.rsplit('_',1)[0] for p in plans})
    for b in BUDGETS:
        for n in next(iter(plans.values())):
            for pid in plans:budget.append(dict(parent=pid,group=n,budget=b,**metric(pid,n,b)))
            for inst in ['all']+instances:
                rr=[metric(p,n,b) for p in plans if inst=='all' or p.startswith(inst)]
                a=means(rr)
                agg.append(dict(instance=inst,group=n,budget=b,available=sum(r['FE']>0 for r in rr),full=sum(r['FE']==b for r in rr),**a,**{j+'median':st.median(r[j+'best'] for r in rr) for j in 'MS'}))
        for j,comparisons in [('M','L1/OS L1/comp G1/L1 G1/OS G1/comp L2/MS G2/L2 G2/MS G1/G2 L1/L2'),('S','L3/OS L3/comp L4/MS L4/short S4/L4 S4/short L3/L4 L3/S4')]:
            for pair in comparisons.split():
                n,m=pair.split('/')
                for mode in ['call','common','full']:
                    results=[]
                    for pid,d in sets.items():
                        f=min(b,d['sizes'][n],d['sizes'][m])
                        if mode=='common' and not f or mode=='full' and f<b:continue
                        x,y=[metric(pid,k,b if mode=='call' else f) for k in (n,m)]
                        r=dict(parent=pid,pair=pair,budget=b,mode=mode,objective=j,delta=x[j+'best']-y[j+'best'])
                        for s,h in [('a',x),('b',y)]:
                            for col in ['FE','dom','seconds',j+'best',j+'rel',j+'hit',j+'perFE']:r[s+col]=h[col]
                        paired.append(r);results.append(r)
                    for inst in ['all']+instances:
                        rows=[r for r in results if inst=='all' or r['parent'].startswith(inst)]
                        ds=[r['delta'] for r in rows]
                        pairs.append(dict(pair=pair,instance=inst,mode=mode,budget=b,N=len(rows),win=sum(x>0 for x in ds),tie=ds.count(0),loss=sum(x<0 for x in ds),median=st.median(ds) if ds else None,**{k:avg(r[k] for r in rows) for k in (rows[0] if rows else {}) if k[0] in 'ab' and k!='budget' or k=='delta'}))
    tab('budget_comparison.csv',budget);tab('paired_comparison.csv',paired);tab('groups.csv',agg);tab('pairs.csv',pairs)
    out('runtime_summary.json',dict(parents=times,results=agg))
    summary=dict(logical=sum(req['logical'].values()),extra=len(req['diagnostics']),unique=len(ev),new_decodes=sum(bool(r['time']) for r in ev),cached=sum(bool(r['cache']) for r in ev),checks=sum(bool(r['cache'] and r['time']) for r in ev),history=Counter('+'.join(r['cache']) for r in ev if r['cache']),overall=[r for r in agg if r['instance']=='all'],pairs=[r for r in pairs if r['instance']=='all'])
    out('results.json',summary)
    print({k:v for k,v in summary.items() if k not in ['overall','pairs']})
if __name__=='__main__':evaluate()
