"""Validate the frozen candidate list without filtering on child objectives."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean
import gzip
import json
import sys

from structure import HERE,B,ROOT,Parent,read,dump,csv_out,area,portions,filehash,protected
from observe import actual, physical_diff
from stage_b import resolve

FAMILIES=('C1','C2','C3_supply','C3_demand')


def choose(all_candidates):
    chosen=[]
    for family in FAMILIES:
        targets=defaultdict(list)
        for c in all_candidates:
            if c['family']==family:
                targets[json.dumps(c['target'])].append(c)
        if not targets:
            continue
        ordered=sorted(targets,key=lambda k:(targets[k][0]['sort_time'],k))
        for t in dict.fromkeys((ordered[0],ordered[-1])):
            used=set()
            for c in sorted(targets[t],key=lambda x:(x['path']['method'],x['path']['op'],x['alternative'])):
                edit=tuple(c['alternative'])
                if edit in used:
                    continue
                chosen.append(c)
                used.add(edit)
                if len(used)==2:
                    break
    return chosen


def parent_semantic(p,r):
    trace=r['event_trace']
    return dict(rows=p.rows,triggers=p.unblock,sequence=[tuple(x) for x in trace['sequence']],
                buffers={b:[tuple(e) for e in arr] for b,arr in trace['buffers'].items()})


def original_triggers(p):
    return {op for op in p.unblock if p.info(op)['strict']}


def stage_b_evidence(p,r,cache):
    """Exploratory full Stage-B overlap, data observed only after Stage C froze."""
    all_rows=[]
    strict_orig=original_triggers(p)
    cedit=defaultdict(set)
    for c in cache:
        cedit[tuple(c['alternative'])].add(c['family'])
    for item in r['attempts']:
        if item['status']=='UNTESTED':
            continue
        plan=item['plan']
        u=tuple(plan['trigger'])
        actual_take=item['new_take']
        b2_same=item['status']=='S1' and plan['kind']=='B2'
        original_take=p.takes[u]
        original_rel=original_take['released']
        strict_target=any(tuple(x[0]) in strict_orig for x in original_rel)
        exactly_identity=bool(b2_same and actual_take and actual_take['op']!=original_take['op'] and
                            actual_take['time']==original_take['time'] and actual_take['released']==original_rel)
        if not (b2_same or tuple(item['edit']) in cedit or (plan['kind']=='B3A' and item['status']=='S2')):
            continue
        all_rows.append(dict(parent=p.id,instance=p.instance,region=p.region,source='stage_B_exploratory',
                             kind=plan['kind'],control_status=item['status'],edit=item['edit'],trigger=u,
                             frozen_families=sorted(cedit[tuple(item['edit'])]),training_only=True,
                             identity_only=exactly_identity,strict_parent_release=strict_target,
                             original_released=original_rel,new_released=actual_take['released'] if actual_take else [],
                             old_take=original_take,new_take=actual_take,
                             delta_M=item['outcome'][0]-p.point[0],delta_S=item['outcome'][1]-p.point[1]))
    return all_rows


def reuse(c,p,matching):
    """Only reuse a child where the exact target semantics are recorded."""
    if c['family']!='C2':
        return None
    op=tuple(c['target_op'])
    for att in matching:
        take=att.get('new_take')
        if take and tuple(take['op'])==tuple(c['trigger']):
            release=next((t for k,_,t in take['released'] if tuple(k)==op),None)
            if release is not None:
                a=att['new_admission']
                control=op in {tuple(w['op']) for w in a['candidates'] if w['won']}
                if control:
                    old=next((t for k,_,t in take['released'] if tuple(k)==tuple(c['old_winner'])),None)
                    return dict(scoped_decision=True,local_improved=release<c['release'],
                                 local_delta=c['release']-release,target_old=c['release'],target_new=release,
                                 source='stage_B_reused_C2',delta_M=att['outcome'][0]-p.point[0],
                                 delta_S=att['outcome'][1]-p.point[1],delta_block=att['outcome'][2]-p.point[2],
                                 earliest_physical=att['diff']['first_physical'],changed_ops=att['diff']['changed_ops'],
                                 changed_buffers=att['diff']['changed_buffers'],incumbent_release_new=old,
                                 trigger_changed=False,competition_persists=a['contested'],
                                 winners=[w['op'] for w in a['candidates'] if w['won']],
                                 child_takeup=take,history_incomplete=True)
    return None


def validate(c,p,r,child):
    b=c['buffer']
    diff=physical_diff(parent_semantic(p,r),child)
    out=dict(source='new_replay',delta_M=child['point'][0]-p.point[0],
             delta_S=child['point'][1]-p.point[1],delta_block=child['point'][2]-p.point[2],
             changed_ops=diff['changed_ops'],changed_buffers=diff['changed_buffers'],
             earliest_physical=diff['first_physical'],first_dispatch=diff['first_dispatch'],
             first_physical_details=diff['first_details'],target_before=None,target_after=None)
    child_gaps={}
    for b0,log in child['buffers'].items():
        start=p.window[b0][0]
        end=max((t for t,_,action,_ in log if action=='take'),default=start)
        child_gaps[b0]=area(portions(log,start,end),p.low[b0],start,end)
    assert sum(child_gaps.values())==child['point'][1]
    out['shortage_delta_by_buffer']={b0:val-p.production_stats['per_buffer_shortage_area'][b0]
                                    for b0,val in child_gaps.items() if val!=p.production_stats['per_buffer_shortage_area'][b0]}
    if c['family']=='C1':
        op=tuple(c['target_op'])
        planned=tuple(c['path']['op'])
        release=child['rows'][op][3]
        old=p.rows[op]
        new=child['rows'][op]
        take=child['took'].get(planned)
        old_take=p.takes.get(planned)
        control=bool(take and old_take and take['time']<old_take['time'])
        t=child['triggers'].get(op)
        out.update(target_before=old,target_after=new,target_old=old[3],target_new=release,
                   local_delta=old[3]-release,local_improved=release<old[3],scoped_decision=control,
                   linked=control and t==planned,trigger_changed=t!=p.unblock[op],
                   old_trigger=p.unblock[op],new_trigger=t,child_takeup=take,
                   child_target_blocked=bool(new[3]>new[2]))
    elif c['family']=='C2':
        op=tuple(c['target_op'])
        original=tuple(c['old_winner'])
        trigger=tuple(c['trigger'])
        adm=child['admissions'].get((b,trigger))
        chosen=[w['op'] for w in adm['candidates'] if w['won']] if adm else []
        local=p.rows[op][3]-child['rows'][op][3]
        out.update(target_before=p.rows[op],target_after=child['rows'][op],local_delta=local,
                   local_improved=local>0,scoped_decision=op in chosen,
                   linked=(op in chosen and child['triggers'].get(op)==trigger),
                   child_takeup=child['took'].get(trigger),new_admission=adm,winners=chosen,
                   incumbent_release_delta=child['rows'][original][3]-p.rows[original][3],
                   competition_persists=adm['contested'] if adm else False,
                   trigger_changed=child['triggers'].get(op)!=trigger)
    else:
        start,end=c['episode']
        local=area(portions(child['buffers'][b],start,end),p.low[b],start,end)
        expected=c['episode_area']-local
        op=tuple(c['event_op'])
        field=3 if c['family']=='C3_supply' else 1
        actual_before=p.rows[op][field]
        actual_after=child['rows'][op][field]
        control=(actual_after<actual_before if field==3 else actual_after>actual_before)
        paired=None
        if field==1:
            replace=tuple(c['path']['links']['replacement'])
            candidate_take=child['took'].get(replace)
            if candidate_take:
                paired=dict(op=replace,time=candidate_take['time'],buffer=candidate_take['buffer'],
                            same_buffer_same_time=candidate_take['buffer']==b and candidate_take['time']==actual_before)
        out.update(target_before=p.rows[op],target_after=child['rows'][op],target_old=actual_before,
                   target_new=actual_after,fixed_parent_episode_area_before=c['episode_area'],
                   fixed_parent_episode_area_after=local,local_delta=expected,local_improved=expected>0,
                   scoped_decision=control,replacement_take=paired,
                   parent_buffer_global=p.production_stats['per_buffer_shortage_area'][b],
                   child_buffer_global=child_gaps[b],
                   analytical_local=c['lens']['episode_area_reduction'],
                   frozen_event_only_feasible=c['lens']['event_only_feasible'])
    return out


def work(task):
    pid,all_candidates=task
    r=read(B/'records'/f'{pid}_P1.json.gz')
    p=Parent(r)
    attempts=defaultdict(list)
    for att in r['attempts']:
        if 'edit' in att:
            attempts[tuple(att['edit'])].append(att)
    exploratory=stage_b_evidence(p,r,all_candidates)
    final=[]
    replay_by_edit={}
    catalog=[]
    selection=choose(all_candidates)
    for c in selection:
        edit=tuple(c['alternative'])
        record=reuse(c,p,attempts[edit])
        if record is None:
            if edit not in replay_by_edit:
                order,ms=resolve(p.order,p.ms,edit)
                child=actual(p.f,'P1',order,ms)
                replay_by_edit[edit]=child
                catalog.append(dict(edit=edit,point=child['point'],rows=[[k,*v] for k,v in child['rows'].items()],
                                    buffers=child['buffers'],admissions=list(child['admissions'].values()),
                                    takes=list(child['took'].values()),triggers=[[k,v] for k,v in child['triggers'].items()]))
            record=validate(c,p,r,replay_by_edit[edit])
        final.append(dict(**p.metadata(),family=c['family'],candidate=c['id'],edit=edit,
                          target=c['target'],method=c['decision_to_change'],
                          stage_B_same_encoding=bool(attempts[edit]),**record))
    directory=HERE/'validation_records'
    with gzip.open(directory/f'{pid}.json.gz','wt',encoding='utf8') as f:
        json.dump(dict(parent=pid,selected=[x['id'] for x in selection],new_decode_count=len(replay_by_edit),
                       outcomes=final,replays=catalog,exploratory=exploratory),f,ensure_ascii=False,separators=(',',':'))
    print(pid,len(selection),len(replay_by_edit),len(exploratory),flush=True)
    return (final,exploratory,len(replay_by_edit))


def metrics(rows):
    return dict(n=len(rows),parents=len({r['parent'] for r in rows}),
                selected_release_or_take_or_fifo=sum(r['scoped_decision'] for r in rows),
                local_improved=sum(r['local_improved'] for r in rows),
                both_decision_and_local=sum(r['local_improved'] and r['scoped_decision'] for r in rows),
                global_M_better=sum(r['delta_M']<0 for r in rows),
                global_S_better=sum(r['delta_S']<0 for r in rows),
                global_M_worse=sum(r['delta_M']>0 for r in rows),
                global_S_worse=sum(r['delta_S']>0 for r in rows),
                both_global_better=sum(r['delta_M']<0 and r['delta_S']<0 for r in rows),
                local_better_global_S_worse=sum(r['local_improved'] and r['delta_S']>0 for r in rows),
                local_better_global_M_worse=sum(r['local_improved'] and r['delta_M']>0 for r in rows),
                sources=dict(Counter(r['source'] for r in rows)))


def main():
    manifest=read(HERE/'frozen_manifest.json')
    assert filehash(HERE/'decision_candidates.json')==manifest['candidate_sha256']
    assert filehash(HERE/'protocol.md')==manifest['protocol_sha256']
    before=read(HERE/'protection.json')
    assert all(before[k]==v for k,v in protected().items())
    candidates=read(HERE/'decision_candidates.json')
    grouped=defaultdict(list)
    for c in candidates:
        grouped[c['parent']].append(c)
    (HERE/'validation_records').mkdir(exist_ok=True)
    all_rows,exploratory,decodes=[],[],0
    with ProcessPoolExecutor(4) as pool:
        for f,b,n in pool.map(work,sorted(grouped.items())):
            all_rows.extend(f)
            exploratory.extend(b)
            decodes+=n
    csv_out('mechanism_validation.csv',all_rows+exploratory)
    results=read(HERE/'structure_summary.json')
    results['mechanism']={k:metrics([r for r in all_rows if r['family']==k]) for k in FAMILIES}
    results['mechanism_by_parent']={p:{k:metrics([r for r in all_rows if r['family']==k and r['parent']==p])
                                        for k in FAMILIES} for p in sorted(grouped)}
    results['mechanism_by_instance']={i:{k:metrics([r for r in all_rows if r['family']==k and r['instance']==i])
                                        for k in FAMILIES} for i in sorted({x['instance'] for x in all_rows})}
    identity=[x for x in exploratory if x['identity_only']]
    results['stage_B_exploratory']=dict(rows=len(exploratory),identity_only=len(identity),
                                       strict_in_identity=sum(x['strict_parent_release'] for x in identity),
                                       overlap=sum(bool(x['frozen_families']) for x in exploratory))
    results['new_child_decodes']=decodes
    results['selected_C_associations']=len(all_rows)
    results['frozen_candidates']=len(candidates)
    dump('structure_summary.json',results)
    examples=[]
    for fam in FAMILIES:
        rows=[r for r in all_rows if r['family']==fam]
        for flag,choose_one in [('scoped_and_local',lambda r:r['local_improved'] and r['scoped_decision']),
                                ('changed_decision_without_local',lambda r:r['scoped_decision'] and not r['local_improved']),
                                ('local_improved_global_worse',lambda r:r['local_improved'] and r['delta_S' if fam.startswith('C3') else 'delta_M']>0),
                                ('no_desired_change',lambda r:not r['scoped_decision'] and not r['local_improved'])]:
            found=next((x for x in rows if choose_one(x)),None)
            if found:
                examples.append(dict(case=flag,**found))
    for flag,strict in [('identity_only_with_strict_release',True),('identity_only_other',False)]:
        found=next((x for x in identity if x['strict_parent_release']==strict),None)
        if found:
            examples.append(dict(case=flag,**found))
    dump('counterexamples.json',examples)
    assert all(before[k]==v for k,v in protected().items())
    print('rows',len(all_rows),'historical',len(exploratory),'new unique decodes',decodes)
    print(results['mechanism'])


if __name__=='__main__':
    main()
