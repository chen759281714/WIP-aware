from build import *
import gzip
from dataclasses import asdict
from concurrent.futures import ProcessPoolExecutor
def prepare():
    plan=load('frozen_selection.json')
    for n,h in plan['hashes'].items():assert sha(H/n)==h
    sets=load('candidate_sets.json')
    historic=defaultdict(dict)
    fingerprint=sha(S/'frozen_selection.json')
    for line in (S/'cache.jsonl').read_text().splitlines():
        r=json.loads(line);assert r['plan']==fingerprint
        historic[r['parent']][tuple(r['edit'])]=r
    count=Counter();extra=[];tasks={}
    for pid,seq in plan['parents'].items():
        d=sets[pid];p=parent(pid)
        b={tuple(x['edit']):x['outcome'] for x in read(B/'records'/d['source'])['catalog']}
        c={tuple(x['edit']):x['point'] for x in read(C/'validation_records'/(pid+'.json.gz'))['replays']}
        sel=defaultdict(list)
        for n,lines in seq.items():
            for i,line in enumerate(lines):
                assert len(set(line))==len(line)==min(10,d['sizes'][n])
                count[n]+=len(line)
                for j,k in enumerate(line):sel[k].append([n,i+1,j+1])
        for k in sorted(set(sel)|set(d['pools']['G1'])|set(d['pools']['G2'])):
            e=tuple(d['edits'][k]);assert encode(p,e)==k
            cap=[n for n in ['G1','G2','L1','L2'] if k in d['pools'][n] and (n.startswith('G') or any(q[0]==n for q in sel[k]))]
            sup=any(q[0] in ['L3','L4','S4'] for q in sel[k])
            r=historic[pid].get(e);source={}
            if e in b:source['B']=b[e][:2]
            if e in c:source['C']=c[e][:2]
            if r:
                assert r['code']==k and [r['parent_M'],r['parent_S']]==d['point']
                source['supply']=[r['M'],r['S']]
            assert len(set(map(tuple,source.values())))<=1
            if not sel[k] or (source and (cap or (sup and not (r or {}).get('actual_scr')))):
                extra.append((['G1','G2','L1','L2','supply'].index(cap[0] if cap else 'supply'),pid,k))
            tasks.setdefault(pid,{})[k]=dict(edit=e,cap=cap,sup=sup,selected=sel[k],cache=source,extra=False)
    for _,pid,k in sorted(extra)[:200]:tasks[pid][k]['extra']=True
    assert sum(count.values())<=9180
    print(count,sum(count.values()),len(extra),len(sorted(extra)[:200]),flush=True)
    out('requests.json',dict(logical=count,diagnostics=sorted(extra)[:200],tasks=tasks))
def work(item):
    pid,tasks=item
    path=H/(pid+'.jsonl')
    p=parent(pid);done=set()
    if path.exists():done={json.loads(z)['code'] for z in path.read_text().splitlines()}
    with path.open('a') as f:
        for k,q in tasks.items():
            if k in done or not(q['selected'] or q['extra']):continue
            point=next(iter(q['cache'].values()),None);details={};tm=None
            if point is None or q['extra']:
                order,ms=resolve(p.order,p.ms,q['edit'])
                audit=bool(q['cap'])
                dec=PolicyScheduler(p.ops,p.cfg,'P1',audit='summary' if audit else None)
                t=now();m,s,b,*prov=dec.decode(order,ms,return_provenance=audit)
                middle=now();stats=dec.analyze(s,b,m);tm=[middle-t,now()-middle]
                y=[m,stats['shortage']['total_shortage_area']]
                assert not point or point==y
                point=y
                if audit or q['sup']:
                    details=dict(rows=[[(x['job'],x['op']),x['machine'],x['start'],x['end'],x['release']] for x in s],buffers=b)
                    if audit:
                        pv=prov[0]
                        details.update(logs={b:[asdict(e) for e in log] for b,log in pv.buffer_events.items()},fifo=dec.admissions,
                            ids=[[u,ids] for u,ids in pv.op_events.items()])
                    with gzip.open(H/'traces'/(k+'.gz'),'wt',compresslevel=1) as file:file.write(compact(details))
            assert point[0]>0 and point[1]>=0
            f.write(compact(dict(parent=pid,code=k,M=point[0],S=point[1],gain_M=p.point[0]-point[0],gain_S=p.point[1]-point[1],time=tm,trace=bool(details),**q))+'\n');f.flush()
    return pid,len(tasks)
if __name__=='__main__':
    if not (H/'requests.json').exists():prepare()
    (H/'traces').mkdir(exist_ok=True)
    tasks=load('requests.json')['tasks']
    with ProcessPoolExecutor(3) as executor:
        for row in executor.map(work,tasks.items()): print(row,flush=True)
