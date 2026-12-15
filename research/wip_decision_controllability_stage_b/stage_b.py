"""Prespecified paired resource interventions with the Stage-A P1/P2 decoder."""
from argparse import ArgumentParser
from collections import defaultdict,Counter
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
import json
from random import Random
from statistics import mean
import subprocess

from observe import A,HERE,ROOT,actual,protected,digest
from src.algorithms.wip_graph_dual_population import WIPGraphDualPopulation,Individual
from src.solution.encoder import Encoder

REGIONS=('M','S','trade')
TYPES=('B1','B2','B3A','B3B','B4_P1','B4_P2')


def save(path,data):
    tmp=path.with_suffix(path.suffix+'.tmp')
    with (gzip.open(tmp,'wt',encoding='utf8') if path.suffix=='.gz' else tmp.open('w',encoding='utf8')) as f:
        json.dump(data,f,ensure_ascii=False,separators=(',',':'))
        f.write('\n')
    tmp.replace(path)


def spread(items):
    if len(items)<=5:
        return items
    return [items[i*(len(items)-1)//4] for i in range(5)]


def alternatives(d):
    return [x[0] for x in sorted(d['eligible'][1:],
                                key=lambda x:(x[1]!=d['machine'],x[3]))
            if x[2] is not None and x[2]==d['buffer']][:2]


def target(kind,parent,trigger,alt=None,admission=None):
    d=parent['roles'][trigger]
    take=parent['took'][trigger]
    return dict(kind=kind,trigger=trigger,alternative=alt,buffer=take['buffer'],time=take['time'],
                index=take['index'],admission=admission,dispatch_id=d['start_id'])


def make_plans(f,parent,policy):
    declared=[]
    total=Counter()
    by_machine=defaultdict(list)
    for _,j,k,m in parent['sequence']:
        by_machine[m].append((j,k))
    prev={v:u for l in by_machine.values() for u,v in zip(l,l[1:])}

    def predecessor(key,require_tight=False):
        prior=prev.get(key)
        if prior is not None and (not require_tight or parent['rows'][prior][3]==parent['rows'][key][1]):
            if key in {a[0] for a in parent['roles'][prior]['eligible']}:
                return prior
        return None

    def direct(row,pair,method,preferred_take):
        declared.append(dict(row,method=method,os_pair=pair,expected_take=preferred_take))

    def no_control(row, reason='no_identified_predecessor'):
        declared.append(dict(row,method='none',reason=reason))

    relevant=[r for r in parent['roles'].values() if r['buffer'] is not None]
    for row in relevant:
        for key,alts in row['alternatives'].items():
            if alts:
                total['D1_'+key]+=1
        if alternatives(row):
            total['B1']+=1
    d3=[a for a in parent['admissions'].values() if a['contested'] and a['trigger'] is not None]
    total['D2_all']=len(parent['took'])
    total['D3']=len(d3)
    if policy=='P1':
        for d in spread([r for r in relevant if alternatives(r)]):
            for v in alternatives(d):
                row=target('B1',parent,d['chosen'],v)
                direct(row,(d['chosen'],v),'take_priority',v)

        causing=[parent['roles'][k] for k,v in parent['took'].items() if v['released']]
        total['B2']=len(causing)
        for d in spread(causing):
            u=d['chosen']
            if alternatives(d):
                for v in alternatives(d):
                    row=target('B2',parent,u,v)
                    direct(row,(u,v),'take_priority',v)
            else:
                row=target('B2',parent,u)
                earlier=predecessor(u,True)
                if earlier:
                    direct(row,(earlier,u),'pull_trigger',u)
                else:
                    no_control(row)

    for adm in spread(d3):
        u=adm['trigger']
        first=next(x for x in adm['candidates'] if x['won'])
        losers=sorted([x for x in adm['candidates'] if not x['won']],key=lambda x:(x['completed'],x['op']))[:2]
        for candidate in losers:
            v=candidate['op']
            b4=target('B4_'+policy,parent,u,v,adm)
            if candidate['os_rank']<first['os_rank']:
                no_control(b4,'already_higher_rank')
            else:
                direct(b4,(first['op'],v),'blocked_rank_only',u)
            if policy!='P1':
                continue

            a=target('B3A',parent,u,v,adm)
            found=False
            for entry,sign in ((candidate,1),(first,-1)):
                op,m=entry['op'],entry['machine']
                options=f['operations'][op[0]][op[1]]['machines']
                choices=sorted((sign*p,m2) for m2,p in options.items() if sign*(p-options[m])<0)
                for _,m2 in choices[:2]:
                    declared.append(dict(a,method='faster_waiter' if sign==1 else 'slower_original_winner',
                                         ms_op=op,new_machine=m2,expected_take=u))
                    found=True
            earlier=predecessor(v)
            if earlier:
                direct(a,(earlier,v),'pull_waiter',u)
                found=True
            if not found:
                no_control(a)
            b=target('B3B',parent,u,v,adm)
            direct_takes=alternatives(parent['roles'][u])
            if direct_takes:
                for take in direct_takes:
                    direct(b,(u,take),'take_priority',take)
            else:
                earlier=predecessor(u,True)
                if earlier:
                    direct(b,(earlier,u),'pull_trigger',u)
                else:
                    no_control(b)
    return declared,dict(total)


def moves(plan,engine,ind,rank,encoder):
    if plan['method']=='none':
        return [],plan['reason']
    if plan.get('ms_op'):
        op=plan['ms_op']
        return [(('MS',*op,plan['new_machine']),['reassign'],0)],None
    u,v=plan['os_pair']
    outfits={}
    for method,item,mover in [('advance_loser',engine._move_before(ind,v,u),v),
                              ('delay_winner',engine._move_after(ind,u,v),u)]:
        if item is None:
            continue
        encoder.validate_os(item.os_seq)
        old,new=rank[mover],item.os_seq.index(mover)
        # An adjacent swap is the only duplicate for a single remove/insert.
        key=('OS',new,old) if new==old-1 else ('OS',old,new)
        if key not in outfits:
            outfits[key]=([],abs(new-old))
        outfits[key][0].append(method)
    return [(k,m,n) for k,(m,n) in outfits.items()],None if outfits else 'no_legal_rank_inversion'


def resolve(order,ms,key):
    new_order,new_ms=order,ms
    if key[0]=='OS':
        _,a,b=key
        new_order=order[:]
        new_order.insert(b,new_order.pop(a))
    else:
        _,j,i,m=key
        new_ms=dict(ms)
        new_ms[j,i]=m
    return new_order,new_ms


def fifo_state(adm):
    if not adm:
        return None
    return adm['free'], sorted((v['op'],v['machine'],v['completed']) for v in adm['candidates'])


def winners(adm):
    return sorted(v['op'] for v in adm['candidates'] if v['won']) if adm else []


def eligibility(d):
    return {tuple(x[0]) for x in d['eligible']} if d else set()


def evaluate_target(plan,parent,child,diff):
    kind,u,b,t=plan['kind'],plan['trigger'],plan['buffer'],plan['time']
    direct_target=plan['expected_take']
    starts=child['takes'][b]
    index=plan['index']
    prefix=parent['takes'][b][:index]
    comparable=starts[:index]==prefix and len(starts)>index
    after=starts[index] if comparable else None
    pre=parent['roles'][u]
    compare_take = (after if kind in ('B1','B2','B3B') else u)
    current=child['roles'].get(compare_take)
    a=plan['admission']
    new_adm=child['admissions'].get((b,compare_take))
    old_take=parent['took'][u]
    new_take=child['took'].get(compare_take)
    equality=(current is not None and pre['time']==current['time'] and
              pre['physical_key']==current['physical_key'] and eligibility(pre)==eligibility(current))
    preserved_set=eligibility(pre)==eligibility(current) if current else False
    same_pool=(fifo_state(a)==fifo_state(new_adm)) if a else None
    hit=False
    evidence={}
    bridge=False
    if kind in ('B1','B2'):
        retime=plan['method']=='pull_trigger'
        hit=(after==direct_target and (not retime or new_take['time']<t))
        changed_release=bool(new_take and (new_take['released']!=old_take['released'] or
                                          new_take['op']!=old_take['op'] and (new_take['released'] or old_take['released'])))
        if kind=='B2':
            hit=hit and changed_release
        bridge=hit and (after!=u or new_take['time']!=t)
        evidence=dict(release_changed=changed_release)
    elif kind=='B3A':
        hit=plan['alternative'] in winners(new_adm)
        # Both actual traces must show a changed FIFO ordering or membership at the same trigger.
        bridge=hit and not same_pool and (new_take is not None)
        evidence=dict(wait_state_changed=not same_pool)
    elif kind=='B3B':
        retime=plan['method']=='pull_trigger'
        hit=(after==direct_target and plan['alternative'] in winners(new_adm) and
             (not retime or new_take['time']<t))
        bridge=hit and (compare_take!=u or new_take['time']!=t) and not equality
        evidence=dict(trigger_changed=compare_take!=u,take_retimed=bool(new_take and new_take['time']!=t))
    else:
        hit=plan['alternative'] in winners(new_adm)
        bridge=hit and not same_pool
        evidence=dict(wait_state_changed=not same_pool,
                      first_upstream_changed=bool(diff['first_physical'] is not None and diff['first_physical']<t))

    first=diff['first_dispatch']
    aligned=False
    if first and diff['first_physical'] is not None:
        x,y=first
        pivot=min(x[0],y[0])
        if pivot==diff['first_physical']:
            if 'os_pair' in plan:
                l,r=plan['os_pair']
                aligned=(x[1:3],y[1:3])==(l,r)
                if aligned:
                    left=parent['roles'].get(l)
                    right=child['roles'].get(r)
                    aligned=bool(left and right and r in eligibility(left) and l in eligibility(right))
            else:
                selected=plan['ms_op']
                aligned=selected in (x[1:3],y[1:3]) and parent['rows'][selected][0]!=child['rows'][selected][0]

    same_exact=equality and (same_pool if a else True)
    if hit and same_exact:
        status='S1'
    elif hit and aligned and bridge:
        status='S2'
    elif hit:
        status='S3'
    else:
        status='S4'
    lost=(not new_adm or not new_adm['contested']) if a else (
        current is None or not {u,direct_target}<=eligibility(current))
    return dict(status=status,hit=hit,same_state=same_exact,same_dispatch_state=equality,
                same_candidates=preserved_set,same_wait_state=same_pool,
                original_competition_disappears=lost,earliest_aligned=aligned,
                prefix_comparable=comparable,new_take=new_take,new_admission=new_adm,
                child_dispatch=current,**evidence)


def serialize_trace(parent):
    return {**parent, 'rows':[[k,*v] for k,v in parent['rows'].items()],
            'roles':list(parent['roles'].values()),'admissions':list(parent['admissions'].values()),
            'took':list(parent['took'].values()),'triggers':[[k,v] for k,v in parent['triggers'].items()]}


def work(item):
    fid,f,cohort,policy=item
    order=list(map(tuple,f['OS']))
    ms={(j,k):m for j,k,m in f['MS']}
    encoder=Encoder(f['operations'])
    engine=WIPGraphDualPopulation(f['operations'],f['buffers'],variant='HLNS_FULL',N=1,N_A=2,FE_max=2,seed=0)
    ind=Individual(order,ms)
    parent=actual(f,policy,order,ms,all_states=True)
    prior=f.get('phase_a_expected',{}).get(policy)
    if prior is not None:
        assert prior==parent['point']
    plans,coverage=make_plans(f,parent,policy)
    rank={key:i for i,key in enumerate(order)}
    attempts=[]
    unique=defaultdict(list)
    for index,plan in enumerate(plans):
        opts,reason=moves(plan,engine,ind,rank,encoder)
        if not opts:
            attempts.append(dict(plan_id=index,plan=plan,status='UNTESTED',reason=reason))
        for key,names,span in opts:
            unique[key].append((index,plan,names,span))
    catalog=[]
    for key,associated in unique.items():
        edit_os,edit_ms=resolve(order,ms,key)
        times=set()
        chosen=set()
        for _,plan,_,_ in associated:
            times.add(plan['time'])
            chosen.update((plan['trigger'],plan['expected_take']))
            for op in plan.get('os_pair',()):
                chosen.add(op)
                times.add(parent['rows'][op][1])
        child=actual(f,policy,edit_os,edit_ms,wanted=(times,chosen))
        from observe import physical_diff
        diff=physical_diff(parent,child)
        catalog.append(dict(edit=key,outcome=child['point'],schedule_digest=digest(sorted(child['rows'].items())),
                            trace_digest=digest(child['buffers']),diff=diff))
        for index,plan,names,span in associated:
            out=evaluate_target(plan,parent,child,diff)
            attempts.append(dict(plan_id=index,plan=plan,edit=key,directions=names,span=span,
                                 outcome=child['point'],diff=diff,**out))
    value=dict(id=fid,instance=f['instance'],region=f['region'],cohort=cohort,policy=policy,
               point=parent['point'],coverage=coverage,unique_children=len(unique),attempts=attempts,
               event_trace=serialize_trace(parent),fixture=f,catalog=catalog)
    path=HERE/'records'/f'{fid}_{policy}.json.gz'
    save(path,value)
    print(fid,policy,len(plans),len(unique),dict(Counter(a['status'] for a in attempts)),flush=True)
    return len(unique)


def fixtures():
    with gzip.open(A/'benchmark_raw.json.gz','rt',encoding='utf8') as handle:
        old=json.load(handle)
    assert len(old)==18
    for row in old:
        f=row['fixture']
        f['phase_a_expected']={p:[row['results'][p][k] for k in ('makespan','shortage','total_block')]
                               for p in ('P1','P2')}
        yield f['id'],f,'main'
    cases=json.loads((A/'cases.json').read_text())
    for label in ('different_arrivals','fifo_tie','same_tick'):
        f=cases[label]['fixture']
        yield label,dict(f,instance='mechanism',region=label),'mechanism'


def main():
    parser=ArgumentParser()
    parser.add_argument('--workers',type=int,default=4)
    ar=parser.parse_args()
    baseline=protected()
    (HERE/'records').mkdir(exist_ok=True)
    jobs=[(fid,f,c,p) for fid,f,c in fixtures() for p in ('P1','P2')]
    jobs=[x for x in jobs if not (HERE/'records'/f'{x[0]}_{x[3]}.json.gz').exists()]
    with ProcessPoolExecutor(ar.workers) as pool:
        print('Additional child decodes',sum(pool.map(work,jobs)),flush=True)
    assert protected()==baseline
    save(HERE/'protection.json',dict(branch=subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip(),
                                    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                                    unchanged=True,**baseline))


if __name__=='__main__':
    main()
