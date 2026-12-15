"""Export paired-parent control counts and traceable representative cases."""
from collections import Counter,defaultdict
import csv
import gzip
import json
from statistics import mean,median
from stage_b import HERE,TYPES,save
from observe import protected


def subset(records,kind):
    return [(r,a) for r in records for a in r['attempts'] if a['plan']['kind']==kind]


def stats(rows):
    performed=[(r,a) for r,a in rows if a['status']!='UNTESTED']
    success=[(r,a) for r,a in performed if a['status'] in ('S1','S2')]
    by_parent=defaultdict(Counter)
    for r,a in performed:
        by_parent[r['id']][a['status']]+=1
    per_parent={k:mean(x[k]/sum(x.values()) for x in by_parent.values()) for k in ('S1','S2','S3','S4')} if by_parent else {}
    def event(r,a):
        return r['id'],tuple(a['plan']['trigger'])
    plan_dirs=defaultdict(set)
    for r,a in performed:
        if a['edit'][0]=='OS':
            plan_dirs[r['id'],a['plan_id']].update(a['directions'])
    return dict(target_events=len({event(r,a) for r,a in rows}),
                events_with_named_path=len({event(r,a) for r,a in rows if a['plan']['method']!='none'}),
                events_with_legal_edits=len({event(r,a) for r,a in performed}),
                target_parents=len({r['id'] for r,a in rows}),
                parents_with_decodes=len(by_parent),
                status=dict(Counter(a['status'] for r,a in rows)),
                untested=dict(Counter(a['reason'] for r,a in rows if a['status']=='UNTESTED')),
                os_plans_with_only_one_direction=sum(len(x)==1 for x in plan_dirs.values()),
                evaluated_associations=len(performed),
                distinct_parent_edits=len({(r['id'],tuple(a['edit'])) for r,a in performed}),
                coherent_success=len(success), parents_with_success=len({r['id'] for r,a in success}),
                triggered_parent_equal_rates=per_parent,
                same_schedule=sum(a['diff']['same_schedule'] for r,a in performed),
                changed_schedule_no_hit=sum(not a['diff']['same_schedule'] and not a['hit'] for r,a in performed),
                same_state_no_hit=sum(a['same_state'] and not a['hit'] for r,a in performed),
                earlier_change=sum(a['diff']['first_physical'] is not None and
                                   a['diff']['first_physical']<a['plan']['time'] for r,a in performed),
                competition_disappears=sum(a['original_competition_disappears'] for r,a in performed),
                order_only=sum(a['diff']['order_only'] for r,a in performed),
                unreachable_fixed_fifo=sum(r['policy']=='P1' and a['same_wait_state'] is True and not a['hit']
                                           for r,a in performed),
                success_contest_persists=sum(not a['original_competition_disappears'] for r,a in success),
                success_same_candidates=sum(a['same_candidates'] for r,a in success),
                success_same_wait_state=sum(a.get('same_wait_state') is True for r,a in success),
                success_edit_type=dict(Counter(a['edit'][0] for r,a in success)),
                success_loci_mean=(1 if success else None),
                success_os_span_median=(median(a['span'] for r,a in success if a['edit'][0]=='OS')
                                        if any(a['edit'][0]=='OS' for r,a in success) else None),
                success_scope={k:mean(a['diff'][k] for r,a in success)
                               for k in ('changed_ops','changed_machines','changed_buffers','changed_unblocks')} if success else {},
                success_methods=dict(Counter(a['plan']['method'] for r,a in success)),
                attempts_methods=dict(Counter(a['plan']['method'] for r,a in performed)))


def analysis(records):
    cover={}
    for policy in ('P1','P2'):
        selected=[r for r in records if r['policy']==policy]
        counts=sorted({k for r in selected for k in r['coverage']})
        cover[policy]={k:dict(parents=sum(bool(r['coverage'].get(k)) for r in selected),
                              instances=len({r['instance'] for r in selected if r['coverage'].get(k)}),
                              events=sum(r['coverage'].get(k,0) for r in selected)) for k in counts}
        if selected:
            relevant=[d for r in selected for d in r['event_trace']['roles'] if d['buffer'] is not None]
            for key in ('same_machine','same_buffer_other_machine','other'):
                if 'D1_'+key in cover[policy]:
                    cover[policy]['D1_'+key]['losing_candidates']=sum(len(d['alternatives'][key]) for d in relevant)
            if 'D3' in cover[policy]:
                cover[policy]['D3']['waiting_candidates']=sum(len(a['candidates']) for r in selected
                    for a in r['event_trace']['admissions'] if a['contested'] and a['trigger'] is not None)
    return dict(parent_runs=len(records),unique_children=sum(r['unique_children'] for r in records),
                coverage=cover,experiments={k:stats(subset(records,k)) for k in TYPES})


def compact(r,a):
    plan=a['plan']
    parent=r['event_trace']
    trigger=plan['trigger']
    dispatch=next(d for d in parent['roles'] if d['chosen']==trigger)
    return dict(parent_id=r['id'],policy=r['policy'],parent_outcome=r['point'],
                intervention=a,original_dispatch=dispatch,
                original_take=next(x for x in parent['took'] if x['op']==trigger))


def witnesses(main,mechanism):
    ordered=[]
    for records,kind,status,check in [
        (main,'B1','S1',lambda a:True),
        (main,'B2','S1',lambda a:True),
        (main,'B3A','S2',lambda a:True),
        (main,'B3B','S4',lambda a:a['same_dispatch_state']),
        (main,'B4_P1','S4',lambda a:a['same_state'] and a['diff']['same_schedule']),
        (main,'B4_P1','S3',lambda a:True),
        (main,'B4_P2','S1',lambda a:True),
        (main,'B4_P2','S4',lambda a:a['diff']['first_physical'] is not None and a['diff']['first_physical']<a['plan']['time']),
        (main,'B4_P2','S4',lambda a:a['same_state'] and a['new_admission'] is not None),
        (mechanism,'B4_P1','S4',lambda a:a['same_state']),
        (mechanism,'B4_P2','S1',lambda a:True)]:
        choices=[(r,a) for r,a in subset(records,kind) if a['status']==status and check(a)]
        if choices:
            r,a=min(choices,key=lambda t:(t[1]['diff']['changed_ops'],t[0]['id'],t[1]['plan_id']))
            ordered.append(compact(r,a))
    return ordered


def csv_rows(records):
    for r in records:
        for a in r['attempts']:
            p=a['plan']
            value=dict(id=r['id'],policy=r['policy'],instance=r['instance'],cohort=r['cohort'],
                       region=r['region'],plan_id=a['plan_id'],experiment=p['kind'],method=p['method'],
                       status=a['status'],reason=a.get('reason'),time=p['time'],buffer=p['buffer'],
                       trigger=p['trigger'],alt=p['alternative'],front_control=p.get('os_pair',p.get('ms_op')),
                       target_take=p.get('expected_take'),parent_point=r['point'])
            if a['status']!='UNTESTED':
                value.update(edit=a['edit'],accepted_directions=a['directions'],span=a['span'],
                             child_point=a['outcome'],hit=a['hit'],same_state=a['same_state'],
                             same_candidates=a['same_candidates'],same_fifo_state=a['same_wait_state'],
                             competition_disappears=a['original_competition_disappears'],
                             unreachable_fixed_fifo=r['policy']=='P1' and a['same_wait_state'] is True and not a['hit'],
                             comparable_take=a['prefix_comparable'],earliest_aligned=a['earliest_aligned'],
                             same_schedule=a['diff']['same_schedule'],micro_only=a['diff']['order_only'],
                             first_physical=a['diff']['first_physical'],first_dispatch=a['diff']['first_dispatch'],
                             changed_ops=a['diff']['changed_ops'],changed_machines=a['diff']['changed_machines'],
                             changed_buffers=a['diff']['changed_buffers'],
                             changed_unblocks=a['diff']['changed_unblocks'],
                             actual_take=a['new_take']['op'] if a['new_take'] else None,
                             actual_release=[x['op'] for x in a['new_admission']['candidates'] if x['won']]
                                            if a['new_admission'] else None)
            yield {k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list,tuple)) else v for k,v in value.items()}


def main():
    files=sorted((HERE/'records').glob('*.json.gz'))
    records=[]
    stat=json.loads((HERE/'protection.json').read_text())
    assert all(stat[k]==v for k,v in protected().items())
    for f in files:
        with gzip.open(f,'rt',encoding='utf8') as handle:
            records.append(json.load(handle))
    assert len(records)==42
    main=[r for r in records if r['cohort']=='main']
    micro=[r for r in records if r['cohort']=='mechanism']
    assert len(main)==36 and len(micro)==6
    summary=analysis(main)
    for policy,topic in (('P1','B1'),('P1','B2'),('P1','D3'),('P2','D3')):
        support=summary['coverage'][policy][topic]
        assert support['parents']>=6 and support['instances']>=3
    by_instance={i:analysis([r for r in main if r['instance']==i]) for i in sorted({r['instance'] for r in main})}
    by_parent={i:analysis([r for r in main if r['id']==i]) for i in sorted({r['id'] for r in main})}
    by_region={key:analysis([r for r in main if r['region']==key]) for key in ('M','S','trade')}
    for r,a in subset(records,'B4_P1'):
        if a['status']!='UNTESTED':
            assert not(a['same_wait_state'] and a['hit'])
    save(HERE/'controllability_summary.json',dict(main=summary,mechanism=analysis(micro),
                instances=by_instance,parents=by_parent,regions=by_region,
                extra_needed=False))
    index= []
    for r,file in zip(records,files):
        index.append(dict(id=r['id'],cohort=r['cohort'],policy=r['policy'],instance=r['instance'],
                          region=r['region'],point=r['point'],coverage=r['coverage'],
                          file=str(file.relative_to(HERE)),
                          payload=['fixture','event_trace','attempts','catalog']))
    save(HERE/'decision_trace.json',dict(format='per-parent compressed trace index',parents=index))
    save(HERE/'counterexamples.json',witnesses(main,micro))
    rows=list(csv_rows(records))
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with (HERE/'interventions.csv').open('w',encoding='utf8',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    assert all(stat[k]==v for k,v in protected().items())
    print('rows',len(rows),'unique child decodes',sum(r['unique_children'] for r in records))
    print('P1/P2 parent coverage',summary['coverage'])


if __name__=='__main__':
    main()
