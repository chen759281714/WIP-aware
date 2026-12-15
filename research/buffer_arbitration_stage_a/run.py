"""Run, validate and record the isolated buffer arbitration study."""
from collections import Counter, defaultdict
from dataclasses import asdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
from random import Random
from statistics import mean,median
import subprocess
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0,str(ROOT))
from src.solution.decoder import StageBufferWIPScheduler
from src.solution.encoder import Encoder
from policy_decoder import POLICIES, PolicyScheduler
from case_specs import cases

DESIGN = json.loads((HERE/'design.json').read_text())
FORMAL = ROOT/'experiments/results/formal_comparison'
PARENTS = ROOT/'research/mgs_neighborhood_stage2a/parents.json'
PAIRS = [('P1','P0'),('P2','P0'),('P2','P1')]


def save(name,value):
    path = HERE/name
    tmp = path.with_suffix(path.suffix+'.tmp')
    encoded = json.dumps(value,ensure_ascii=False,indent=2)+'\n'
    if path.suffix=='.gz':
        with gzip.open(tmp,'wt',encoding='utf-8') as handle:
            handle.write(encoded)
    else:
        tmp.write_text(encoded,encoding='utf-8')
    tmp.replace(path)


def protection():
    previous = ('resource_decision_audit','mgs_neighborhood_stage2a',
                'mgs_neighborhood_stage2b_os','mgs_neighborhood_stage2c')
    files = sorted((ROOT/'src').rglob('*.py'))
    files.extend(sorted((ROOT/'data/final_benchmark/instances').glob('*.json')))
    files.append(ROOT/'experiments/run_formal_comparison.py')
    for sub in previous:
        files.extend(x for x in sorted((ROOT/'research'/sub).rglob('*'))
                     if x.is_file() and '__pycache__' not in x.parts)
    digests = {str(x.relative_to(ROOT)):hashlib.sha256(x.read_bytes()).hexdigest() for x in files}
    formal = {}
    for x in sorted(FORMAL.rglob('*')):
        if x.is_file():
            info = x.stat()
            formal[str(x.relative_to(FORMAL))] = [info.st_size,info.st_mtime_ns]
    return dict(sha256=digests,formal_metadata=formal,
                git=subprocess.check_output(['git','status','--porcelain=v1'],cwd=ROOT,text=True).splitlines())


def args(f):
    return list(map(tuple,f['OS'])),{(j,k):m for j,k,m in f['MS']}


def compute(sched,f):
    os,ms = args(f)
    m,s,t,p = sched.decode(os,ms,return_provenance=True)
    return m,s,t,p,sched.analyze(s,t,m)


def validated(f, data):
    m,rows,logs,p,stats = data
    _,ms = args(f)
    ops = f['operations']
    records = {(r['job'],r['op']):r for r in rows}
    assert len(records)==len(rows) and records.keys()==ms.keys()==p.op_events.keys()
    machines = defaultdict(list)
    tagged = {}
    for key,row in records.items():
        assert row['machine']==ms[key] and row['end']-row['start']==ops[key[0]][key[1]]['machines'][ms[key]]
        assert row['start']>=0 and row['start']<row['end']<=row['release']
        machines[row['machine']].append(row)
        for stage,field in [('start','start'),('complete','end'),('release','release')]:
            event = p.events[p.op_events[key][stage]]
            assert (event.job,event.op_idx,event.machine,event.kind,event.time)==(*key,ms[key],stage,row[field])
        if key[1]:
            assert records[key[0],key[1]-1]['release']<=row['start']
        for action,edge,kind in [('put','buffer_out','release'),('take','buffer_in','start')]:
            if row[edge] is not None:
                tagged[p.op_events[key][kind]] = (action,row[edge],key[0])
    for seq in machines.values():
        order = sorted(seq,key=lambda r:r['start'])
        assert all(u['release']<=v['start'] for u,v in zip(order,order[1:]))
    assert m==max(r['release'] for r in rows)
    assert len(p.events)==3*len(rows)

    manual_shortage = 0
    used = set()
    for buffer, config in f['buffers'].items():
        occupants=set(config.get('init_content') or ())
        events=p.buffer_events[buffer]
        assert events[0].action=='init' and events[0].time==0
        assert events[0].level_before==events[0].level_after==len(occupants)
        assert [(e.time,e.level_after,e.action,e.job) for e in events]==logs[buffer]
        assert all(a.time<=b.time and a.event_id<b.event_id for a,b in zip(events,events[1:]))
        onset=0 if occupants else min(
            sum(min(k['machines'].values()) for k in seq[:i+1])
            for seq in ops.values() for i,op in enumerate(seq) if op['buffer_out']==buffer)
        closing=max((e.time for e in events if e.action=='take'),default=onset)
        low=config.get('low_wip',(config['capacity']+2)//3)
        for e in events[1:]:
            assert e.cause_event_id not in used
            used.add(e.cause_event_id)
            cause=p.events[e.cause_event_id]
            assert cause.time==e.time and cause.event_id<e.event_id
            assert tagged[cause.event_id]==(e.action,buffer,e.job)
            assert len(occupants)==e.level_before
            if e.action=='put':
                assert e.job not in occupants and len(occupants)<config['capacity']
                occupants.add(e.job)
            else:
                assert e.action=='take' and e.job in occupants
                occupants.remove(e.job)
            assert len(occupants)==e.level_after
        for left,right in zip(events,events[1:]):
            manual_shortage+=max(0,min(closing,right.time)-max(onset,left.time))*max(0,low-left.level_after)
    assert used==set(tagged)
    triggers={}
    edges={(e.kind,e.src_event_id,e.dst_event_id) for e in p.active_dependencies}
    for key,row in records.items():
        event = p.op_events[key]
        assert ('processing',event['start'],event['complete']) in edges
        assert ('completion_release',event['complete'],event['release']) in edges
    for e in p.active_dependencies:
        a,b=p.events[e.src_event_id],p.events[e.dst_event_id]
        assert a.event_id<b.event_id and a.time<=b.time
        if e.kind=='unblocking':
            assert a.kind=='start' and b.kind=='release' and a.time==b.time
            assert ops[a.job][a.op_idx]['buffer_in']==e.buffer_id==ops[b.job][b.op_idx]['buffer_out']
            triggers[b.job,b.op_idx]=(a.job,a.op_idx)
    assert all((r['job'],r['op']) in triggers for r in rows if r['release']>r['end'])
    assert manual_shortage==stats['shortage']['total_shortage_area']
    assert stats['blocking']['total_blocking_time']==sum(r['release']-r['end'] for r in rows)


def physical(data, sched, inv=None):
    inv = inv or {}
    m,series,trace,p,stats=data
    row = {(r['job'],r['op']):(inv.get(r['machine'],r['machine']),r['start'],r['end'],r['release']) for r in series}
    edges = []
    def meaning(e):
        return (e.job,e.op_idx,e.kind,e.time,inv.get(e.machine,e.machine))
    for e in p.active_dependencies:
        edges.append((e.kind,meaning(p.events[e.src_event_id]),meaning(p.events[e.dst_event_id]),e.buffer_id))
    triggers = { (dst[0],dst[1]):(src[0],src[1],src[3],buffer)
                for k,src,dst,buffer in edges if k=='unblocking'}
    winners = [(x['time'],x['buffer'],x['trigger'],tuple(sorted(y['op'] for y in x['candidates'] if y['won'])))
               for x in sched.admissions]
    return dict(rows=row,trace=trace,triggers=triggers,admissions=sorted(winners),makespan=m,
                shortage=stats['shortage']['total_shortage_area'],
                graph=set(edges),event_order=[meaning(e) for _,e in sorted(p.events.items())])


def rename(f, rule):
    machines=sorted({m for seq in f['operations'].values() for op in seq for m in op['machines']})
    if rule=='reverse':
        renamed=list(reversed(machines))
    else:
        renamed=machines[1:]+machines[:1]
    mapping=dict(zip(machines,renamed))
    result=dict(f,operations={j:[dict(o,machines={mapping[m]:p for m,p in o['machines'].items()}) for o in seq]
                              for j,seq in f['operations'].items()},
                MS=[(j,k,mapping[m]) for j,k,m in f['MS']])
    return result,mapping


def comparability(before,after):
    keys=['rows','trace','triggers','admissions','makespan','shortage','graph','event_order']
    return {key:before[key]==after[key] for key in keys}


def run_policy(f, policy, audit='summary', assert_p0=True):
    scheduler=PolicyScheduler(f['operations'],f['buffers'],policy,audit)
    data=compute(scheduler,f)
    validated(f,data)
    if policy=='P0' and assert_p0:
        assert data==compute(StageBufferWIPScheduler(f['operations'],f['buffers']),f)
    return data,scheduler


def track(data,scheduler):
    m,rows,trace,prov,stats=data
    out=dict(makespan=m,shortage=stats['shortage']['total_shortage_area'],
             total_block=stats['blocking']['total_blocking_time'],
             max_block=max(r['release']-r['end'] for r in rows),
             block_ops=sum(r['release']>r['end'] for r in rows),
             schedule=rows,buffer_trace=trace,
             state_events={b:[asdict(e) for e in rows] for b,rows in prov.buffer_events.items()},
             events=[asdict(v) for v in prov.events.values()],
             edges=[asdict(e) for e in prov.active_dependencies],admissions=scheduler.admissions,
             simultaneous_waiting=scheduler.simultaneous_waiting)
    contested=[a for a in scheduler.admissions if a['contested']]
    out['competitive_sweeps']=len(contested)
    out['candidate_counts']=[len(a['candidates']) for a in contested]
    out['earlier_waiter_bypasses']=sum(any(c['won'] and other['completed']<c['completed'] and not other['won']
                                          for c in a['candidates'] for other in a['candidates'])
                                      for a in contested)
    out['scan_audit_ms']=scheduler.scan_seconds*1000
    out['policy_order_audit_ms']=scheduler.arbitration_seconds*1000
    out['scan_calls']=scheduler.scans
    return out


def compare(left,right, l_phys,r_phys):
    def admission_key(row):
        return row['buffer'],row['trigger'] if row['trigger'] else ('none',row['time'])
    l={admission_key(a):a for a in left['admissions']}
    r={admission_key(a):a for a in right['admissions']}
    assert len(l)==len(left['admissions']) and len(r)==len(right['admissions'])
    details=[]
    counts=Counter()
    def state(entry):
        return {(z['op'],z['machine'],z['completed'],z['os_rank']) for z in entry['candidates']},entry['free']
    def winners(entry):
        return {z['op'] for z in entry['candidates'] if z['won']}
    for key in sorted(l.keys()|r.keys()):
        a,b=l.get(key),r.get(key)
        if not ((a and a['contested']) or (b and b['contested'])):
            continue
        if a is None or b is None:
            kind = 'one_sided'
        elif state(a)!=state(b):
            kind = 'different_state'
        elif winners(a)==winners(b):
            kind = 'same_context_same_winner'
        else:
            kind = 'same_context_different_winner'
        counts[kind]+=1
        details.append(dict(key=key,classification=kind,left=a,right=b))
    changed=[k for k in l_phys['rows'] if l_phys['rows'][k]!=r_phys['rows'][k]]
    released=[k for k in changed if l_phys['rows'][k][3]!=r_phys['rows'][k][3]]
    ltake={b:[(t,j) for t,_,a,j in es if a=='take'] for b,es in l_phys['trace'].items()}
    rtake={b:[(t,j) for t,_,a,j in es if a=='take'] for b,es in r_phys['trace'].items()}
    return dict(delta_m=left['makespan']-right['makespan'],delta_s=left['shortage']-right['shortage'],
                delta_block=left['total_block']-right['total_block'],rows_changed=len(changed),
                releases_changed=len(released),take_buffers_changed=sum(ltake[b]!=rtake[b] for b in ltake),
                take_order_buffers_changed=sum([j for _,j in ltake[b]]!=[j for _,j in rtake[b]] for b in ltake),
                timeline_changed=any(not v for k,v in comparability(l_phys,r_phys).items() if k in ('rows','trace','triggers')),
                objective_tie_with_winner_change=(left['makespan'],left['shortage'])==(right['makespan'],right['shortage'])
                                                 and bool(counts['same_context_different_winner']),
                counts=dict(counts), details=details)


def analyze_fixture(f,full=False):
    normal,phys,exact = {},{},{}
    for policy in POLICIES:
        data,sched = run_policy(f,policy,'full' if full else 'summary')
        normal[policy]=track(data,sched)
        phys[policy]=physical(data,sched)
        exact[policy]=data
    checks=[]
    for label in ('reverse','cyclic'):
        variant,mapping=rename(f,label)
        inv={v:k for k,v in mapping.items()}
        for policy in POLICIES:
            data,sched=run_policy(variant,policy)
            next_phys=physical(data,sched,inv)
            same=comparability(phys[policy],next_phys)
            discrepancy = None
            if not same['rows']:
                key = next(k for k,v in phys[policy]['rows'].items() if v!=next_phys['rows'][k])
                discrepancy = dict(op=key,before=phys[policy]['rows'][key],after=next_phys['rows'][key])
            checks.append(dict(rule=label,policy=policy,mapping=mapping,same=same,
                               point=[next_phys['makespan'],next_phys['shortage']],
                               first_changed_op=discrepancy))
    comparisons={a+'_'+b:compare(normal[a],normal[b],phys[a],phys[b]) for a,b in PAIRS}
    if not full:
        times=defaultdict(list)
        for repeat in range(5):
            for policy in POLICIES[repeat%3:]+POLICIES[:repeat%3]:
                st=perf_counter()
                data=compute(PolicyScheduler(f['operations'],f['buffers'],policy),f)
                times[policy].append((perf_counter()-st)*1000)
                assert data==exact[policy]
        for policy in POLICIES:
            normal[policy]['clean_ms']=median(times[policy])
            normal[policy]['clean_repetitions_ms']=times[policy]
    return dict(fixture=f,results=normal,renames=checks,pairs=comparisons)


def benchmark_fixtures(extra=False):
    for index,frozen in enumerate(json.loads(PARENTS.read_text())):
        iid=frozen['instance']
        path=ROOT/'data/final_benchmark/instances'/f'{iid}.json'
        raw=path.read_bytes()
        assert hashlib.sha256(raw).hexdigest()==frozen['input_sha256']
        ins=json.loads(raw)
        enc=Encoder(ins['operations'],rng=Random(26120800+index))
        if extra:
            choices=[(f'random{i}',dict(os=enc.generate_random_os(),ms=enc.generate_random_ms())) for i in range(3)]
        else:
            choices=[(reg,frozen['draws'][frozen['selected'][reg]]) for reg in ('M','S','trade')]
        for region,row in choices:
            ms=enc.build_ms_map(row['ms'])
            yield dict(id=f'{iid}_{region}',instance=iid,region=region,cohort='extra' if extra else 'frozen',
                       seed=26120800+index if extra else frozen['seed'],
                       frozen_point=row.get('point'),operations=ins['operations'],buffers=ins['buffers'],
                       OS=list(map(tuple,row['os'])),MS=[(*k,m) for k,m in sorted(ms.items())])


def check_cases(results):
    def first(r,p):
        return next(i for i in r['results'][p]['admissions'] if i['contested'])
    def winners(row):
        return [j['op'][0] for j in row['candidates'] if j['won']]
    assert [winners(first(results['different_arrivals'],p)) for p in POLICIES]==[['C'],['D'],['E']]
    assert [winners(first(results['fifo_tie'],p)) for p in POLICIES]==[['D'],['C'],['E']]
    for p in POLICIES:
        assert results['independent_buffers']['results'][p]['simultaneous_waiting']
        assert all(a['buffer'] in ('Q0','Q1') for a in results['independent_buffers']['results'][p]['admissions'])
        trace=results['same_tick']['results'][p]['buffer_trace']['Q0']
        assert any(sum(tt==t and act=='take' for tt,_,act,_ in trace)>=2 and
                   sum(tt==t and act=='put' for tt,_,act,_ in trace)>=2 for t,_,_,_ in trace)
        assert results['single_waiter']['results'][p]['competitive_sweeps']==0
    assert not any(x['timeline_changed'] for x in results['single_waiter']['pairs'].values())


def pair_stats(records):
    output={}
    for left,right in PAIRS:
        key=left+'_'+right
        rows=[r['pairs'][key] for r in records]
        has_competition = [any(r['results'][p]['competitive_sweeps'] for p in (left,right)) for r in records]
        effective=[w for w,ok in zip(rows,has_competition) if ok]
        inactive=[w for w,ok in zip(rows,has_competition) if not ok]
        assert all(not w['timeline_changed'] and w['delta_m']==w['delta_s']==w['delta_block']==0 for w in inactive)
        def counts(vals):
            summary = Counter()
            for w in vals:
                summary.update(w['counts'])
            joint=Counter()
            for w in vals:
                m,s=w['delta_m'],w['delta_s']
                joint[(('better' if m<0 else 'worse' if m>0 else 'equal')+'_'+
                       ('better' if s<0 else 'worse' if s>0 else 'equal'))]+=1
            return dict(n=len(vals),joint=dict(joint),
                        objective={k:dict(better=sum(w[k]<0 for w in vals),worse=sum(w[k]>0 for w in vals),
                                          equal=sum(w[k]==0 for w in vals),mean=mean(w[k] for w in vals) if vals else None,
                                          median=median(w[k] for w in vals) if vals else None,
                                          range=[min(w[k] for w in vals),max(w[k] for w in vals)] if vals else None)
                                   for k in ('delta_m','delta_s','delta_block')},
                        winner_changed=sum(bool(w['counts'].get('same_context_different_winner')) for w in vals),
                        tie_and_different_winner=sum(w['objective_tie_with_winner_change'] for w in vals),
                        timeline_changed=sum(w['timeline_changed'] for w in vals),contests=dict(summary))
        output[key]=dict(all=counts(rows),competitive=counts(effective),noncompetitive=counts(inactive))
    return output


def aggregate(records):
    out={}
    for p in POLICIES:
        vals=[r['results'][p] for r in records]
        counts=[i for r in vals for i in r['candidate_counts']]
        out[p]=dict(competitive_parents=sum(v['competitive_sweeps']>0 for v in vals),
                    contests=len(counts),sizes=dict(sorted(Counter(counts).items())),
                    bypass=sum(v['earlier_waiter_bypasses'] for v in vals),
                    clean_median_ms=median(v['clean_ms'] for v in vals),
                    clean_mean_ms=mean(v['clean_ms'] for v in vals),
                    scan_audit_mean_ms=mean(v['scan_audit_ms'] for v in vals),
                    policy_order_audit_total_ms=sum(v['policy_order_audit_ms'] for v in vals),
                    total_scan_calls=sum(v['scan_calls'] for v in vals),
                    max_wait=max(v['max_block'] for v in vals))
    return dict(n=len(records),policy=out,paired=pair_stats(records))


def export_csv(records):
    rows=[]
    for record in records:
        f=record['fixture']
        for left,right in PAIRS:
            key=left+'_'+right
            rr={p:record['results'][p] for p in (left,right)}
            comparison=record['pairs'][key]
            rows.append(dict(id=f['id'],instance=f['instance'],region=f['region'],cohort=f['cohort'],left=left,right=right,
                             **{p+'_'+k:rr[p][k] for p in (left,right) for k in
                                ('makespan','shortage','total_block','max_block','competitive_sweeps','clean_ms')},
                             **{k:v for k,v in comparison.items() if k not in ('counts','details')},**comparison['counts']))
    keys=['id','instance','region','cohort','left','right']
    keys+=sorted(set().union(*(x.keys() for x in rows))-set(keys))
    with (HERE/'paired_results.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def main():
    start=protection()
    suite={name:analyze_fixture(f,full=True) for name,f in cases()}
    save('cases.json',suite)
    check_cases(suite)
    print('mechanism fixtures pass',flush=True)
    records=[]
    for f in benchmark_fixtures():
        record=analyze_fixture(f)
        p0=record['results']['P0']
        assert [p0['makespan'],p0['shortage']]==f['frozen_point']
        records.append(record)
        print(f['id'],[record['results'][p]['competitive_sweeps'] for p in POLICIES],flush=True)
    eligible=[r for r in records if any(r['results'][p]['competitive_sweeps'] for p in POLICIES)]
    rule=DESIGN['extra_if_below']
    if len(eligible)<rule['competitive_parents'] or len({r['fixture']['instance'] for r in eligible})<rule['competitive_instances']:
        records.extend(analyze_fixture(f) for f in benchmark_fixtures(extra=True))
    results={r['fixture']['id']:r['renames'] for r in records}
    save('rename_invariance.json',dict(benchmark=results,mechanism={k:r['renames'] for k,r in suite.items()}))
    save('benchmark_raw.json.gz',records)
    groups={c:aggregate(rr) for c in ('frozen','extra') if (rr:=[r for r in records if r['fixture']['cohort']==c])}
    frozen=[r for r in records if r['fixture']['cohort']=='frozen']
    instances=sorted({r['fixture']['instance'] for r in frozen})
    by_instance={i:aggregate([r for r in frozen if r['fixture']['instance']==i]) for i in instances}
    invariance={}
    for p in POLICIES:
        vals=[t for rr in results.values() for t in rr if t['policy']==p]
        invariance[p]=dict(n=len(vals),same={k:sum(q['same'][k] for q in vals) for k in vals[0]['same']},
                           physical_same=sum(all(q['same'][k] for k in ('rows','trace','triggers','admissions','makespan','shortage'))
                                             for q in vals))
    save('summary.json',dict(cohorts=groups,instances=by_instance,
                             competitive_parents=len(eligible),invariance=invariance,
                             mechanisms={k:{p:{i:w['results'][p][i] for i in ('makespan','shortage','total_block','competitive_sweeps')}
                                            for p in POLICIES} for k,w in suite.items()}))
    export_csv(records)
    end=protection()
    assert start==end
    save('protection.json',dict(branch=subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip(),
                               commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                               unchanged=True,**start))
    print('benchmark',len(records),'competitive',len(eligible),'protected source and history hashes',len(start['sha256']),
          'formal metadata files',len(start['formal_metadata']),flush=True)


if __name__=='__main__':
    main()
