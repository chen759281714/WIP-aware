"""Summarize coverage and distinguish replayed interventions from actual mechanisms."""
from collections import Counter,defaultdict
from statistics import median

from structure import HERE,B,read,dump,filehash,protected


def aggregate(rows):
    out={'parents':len(rows)}
    keys=[k for k,x in rows[0].items() if isinstance(x,(int,float))]
    for k in keys:
        out[k]=sum(x[k] for x in rows)
        out[k+'_coverage']=sum(bool(x[k]) for x in rows)
    for k in ('strict_classes','candidate_counts'):
        c=Counter()
        for row in rows:
            c.update(row[k])
        out[k]=dict(c)
    return out


def main():
    p=read(HERE/'protection.json')
    assert all(p[k]==v for k,v in protected().items())
    summary=read(HERE/'structure_summary.json')
    manifest=read(HERE/'frozen_manifest.json')
    assert filehash(HERE/'decision_candidates.json')==manifest['candidate_sha256']
    assert filehash(HERE/'protocol.md')==manifest['protocol_sha256']
    candidates=read(HERE/'decision_candidates.json')
    records=[read(f) for f in sorted((HERE/'validation_records').glob('*.json.gz'))]
    assert len(records)==18
    result=[r for p in records for r in p['outcomes']]
    raw_by_id={r['candidate']:r for r in result}
    assert len(raw_by_id)==161
    original_by_id={r['id']:r for r in candidates}
    for item in result:
        c=original_by_id[item['candidate']]
        assert c['parent']==item['parent'] and c['alternative']==item['edit']

    modes=defaultdict(Counter)
    for x in candidates:
        if 'lens' in x:
            y=modes[x['family']]
            y['positive_theoretical_reduction']+=x['lens']['episode_area_reduction']>0
            y['valid_single_event_frozen']+=x['lens']['event_only_feasible']
            y.update(x['lens']['violations'])
    capped=defaultdict(Counter)
    for v in result:
        e=capped[v['family']]
        e['local_improved_with_linked_planned_event']+=bool(v.get('linked') and v['local_improved'])
        e['planned_event_linked']+=bool(v.get('linked'))
        e['early_target_without_preserved_blocking']+=bool(v['local_improved'] and v.get('target_after')
                    and v.get('family') in ('C1','C2') and v['target_after'][2]==v['target_after'][3])
        e['new_trigger_differs']+=bool(v.get('trigger_changed'))
        e['local_improved_and_same_incumbent_delayed']+=bool(v['local_improved'] and v.get('incumbent_release_delta',0)>0)
        e['same_buffer_replacement_at_same_time']+=bool(v.get('replacement_take') and v['replacement_take']['same_buffer_same_time'])
    cap=read(HERE/'capacity_opportunities.json')
    intervals=[x['first_gap'] for vals in cap.values() for x in vals if x['strict']]
    all_type=Counter(x['category'] for vals in cap.values() for x in vals)
    summary['main_structure']=aggregate(summary['parents'])
    summary['structure_by_instance']={i:aggregate([p for p in summary['parents'] if p['instance']==i])
                                            for i in sorted({p['instance'] for p in summary['parents']})}
    summary['structure_by_region']={i:aggregate([p for p in summary['parents'] if p['region']==i]) for i in ('M','S','trade')}
    summary['blocking_diagnostics']=dict(all_types=dict(all_type),strict_first_gap_median=median(intervals),
        strict_first_gap_range=[min(intervals),max(intervals)])
    summary['frozen_lens_checks']={k:dict(v) for k,v in modes.items()}
    summary['additional_mechanism_checks']={k:dict(v) for k,v in capped.items()}

    controls=Counter()
    for row in records:
        r=read(B/'records'/f'{row["parent"]}_P1.json.gz')
        referenced=defaultdict(set)
        for x in candidates:
            if x['parent']==row['parent'] and x['family']=='C2':
                referenced[tuple(x['alternative'])].add((tuple(x['trigger']),tuple(x['target_op'])))
        for x in r['attempts']:
            if x['status']=='UNTESTED' or x['plan']['kind']!='B3A':
                continue
            trigger=x['plan']['trigger']
            who=x['plan']['alternative']
            if (tuple(trigger),tuple(who)) in referenced[tuple(x['edit'])]:
                controls[x['status']]+=1
    summary['stage_B_exploratory']['exact_C2_trigger_waiter_edit_overlap']=dict(controls)
    dump('structure_summary.json',summary)
    assert all(p[k]==v for k,v in protected().items())
    print('Verified candidate seal, fixed inputs, output identities and additional structure summaries.')
    print({k:summary[k] for k in ('frozen_lens_checks','additional_mechanism_checks','stage_B_exploratory','blocking_diagnostics')})


if __name__=='__main__':
    main()
