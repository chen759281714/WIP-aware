from freeze_plan import *
from concurrent.futures import ProcessPoolExecutor
def evaluate(pid):
    f=HOME/(pid+'.jsonl')
    done={r['code'] for r in map(json.loads,f.read_text().splitlines())} if f.exists() else set()
    pending=read(HOME/'tasks'/(pid+'.json'))
    rec=read(B/'records'/(pid+'_P1.json.gz'));fixture=rec['fixture']
    dec=PolicyScheduler(fixture['operations'],fixture['buffers'],'P1')
    order=list(map(tuple,fixture['OS']));ms={(j,i):m for j,i,m in fixture['MS']}
    with f.open('a') as stream:
        for k,x in pending.items():
            if k in done:continue
            if not x['history']:
                o,m=resolve(order,ms,x['edit'])
                t=now();M,s,b=dec.decode(o,m);mid=now()
                S=dec.analyze(s,b,M)['shortage']['total_shortage_area']
                x.update(M=M,S=S,decode=mid-t,analysis=now()-mid)
                assert M==max(i['release'] for i in s) and S>=0
            x['gain_M']=rec['point'][0]-x['M'];x['gain_S']=rec['point'][1]-x['S']
            stream.write(compact(x)+'\n');stream.flush()
    return pid,len(pending)
def prepare():
    plan=get('frozen_selection.json')
    for n,h in plan['hashes'].items():assert sha(HOME/n)==h
    samples=get('candidate_sets.json');cache=defaultdict(list)
    tag=sha(S/'frozen_selection.json')
    for x in map(json.loads,(S/'cache.jsonl').read_text().splitlines()):
        assert x['plan']==tag
        cache[x['parent']].append(x)
    (HOME/'tasks').mkdir(exist_ok=True)
    nFE=0;count=Counter()
    for pid,d in samples.items():
        path=B/'records'/d['source'];assert sha(path)==d['input']
        rec=read(path);assert rec['id']==pid and rec['policy']=='P1'
        code={tuple(e):k for kind in ['OS','MS'] for k,e in d[kind]['edits'].items()}
        sel=defaultdict(list)
        for group,seq in plan['parents'][pid].items():
            assert len(seq)==5
            for i,line in enumerate(seq):
                assert len(line)==len(set(line))==min(10,len(d[group[:2]]['pools'][group[2]]))
                for j,k in enumerate(line):sel[k].append((group,i+1,j+1));nFE+=1
        tasks={}
        def record(e,src=None,point=None,known=None):
            e=tuple(e)
            if e not in code:return
            k=code[e];assert not known or known==k
            x=tasks.setdefault(k,dict(parent=pid,code=k,edit=e,selected=sel.get(k,[]),history=[],decode=None,analysis=None))
            if src:
                if x['history']:assert [x['M'],x['S']]==point[:2]
                x.update(M=point[0],S=point[1]);x['history'].append(src)
        for x in rec['catalog']:record(x['edit'],'B',x['outcome'])
        for x in read(C/'validation_records'/(pid+'.json.gz'))['replays']:record(x['edit'],'C',x['point'])
        for src,rs in [('supply',cache[pid]),('efficiency',map(json.loads,(W/(pid+'.jsonl')).read_text().splitlines()))]:
            for x in rs:
                assert x['parent']==pid and [x['M']+x['gain_M'],x['S']+x['gain_S']]==d['point']
                record(x['edit'],src,[x['M'],x['S']],x['code'])
        for k in sel:record(d[sel[k][0][0][:2]]['edits'][k])
        assert all(x['history'] or x['selected'] for x in tasks.values())
        count.update('new' if not x['history'] else 'reuse' if x['selected'] else 'history_only' for x in tasks.values())
        save('tasks/'+pid+'.json',tasks)
    assert nFE<=7200
    print(nFE,count,flush=True);save('counts.json',dict(logical=nFE,**count))
    return list(samples)
if __name__=='__main__':
    ids=prepare()
    with ProcessPoolExecutor(3) as jobs:
        for info in jobs.map(evaluate,ids):print(info,flush=True)
