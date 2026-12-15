"""Derive Stage-C targets using only Stage-B frozen P1 parent traces."""
from argparse import ArgumentParser
from bisect import bisect_left, bisect_right
from collections import Counter,defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
from statistics import mean
import subprocess
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
B=HERE.parent/'wip_decision_controllability_stage_b'
sys.path[:0]=[str(B),str(ROOT)]
from stage_b import moves
from observe import protected as stage_b_protected
from src.algorithms.wip_graph_dual_population import Individual,WIPGraphDualPopulation
from src.solution.encoder import Encoder
from src.solution.decoder import StageBufferWIPScheduler


def read(path):
    if path.suffix=='.gz':
        with gzip.open(path,'rt',encoding='utf8') as f:
            return json.load(f)
    return json.loads(path.read_text())


def dump(name,data):
    (HERE/name).write_text(json.dumps(data,ensure_ascii=False,separators=(',',':'))+'\n',encoding='utf8')


def csv_out(name,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with (HERE/name).open('w',encoding='utf8',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=fields)
        writer.writeheader()
        writer.writerows({k:json.dumps(v,ensure_ascii=False,separators=(',',':')) if isinstance(v,(dict,list,tuple)) else v
                          for k,v in r.items()} for r in rows)


def filehash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def protected():
    p=stage_b_protected()
    for f in sorted(B.rglob('*')):
        if f.is_file() and '__pycache__' not in f.parts:
            p['sha256'][str(f.relative_to(ROOT))]=filehash(f)
    return p


def frozen_files():
    return sorted(B.glob('records/WIPHFSP_*_P1.json.gz'))


def key(e):
    return e['job'],e['op_idx']


def area(segments,level,lo,hi):
    return sum(max(0,min(hi,b)-max(lo,a))*max(0,level-w) for a,b,w in segments)


def portions(log, start, end):
    by_time={e[0]:e[1] for e in log}
    times=sorted(set(by_time)|{start,end})
    current=0
    results=[]
    for a,b in zip(times,times[1:]):
        current=by_time.get(a,current)
        left,right=max(a,start),min(b,end)
        if left<right:
            results.append((left,right,current))
    return results


class Parent:
    def __init__(self,record):
        self.id=record['id']
        self.instance=record['instance']
        self.region=record['region']
        f,t=record['fixture'],record['event_trace']
        self.order=list(map(tuple,f['OS']))
        self.ms={(j,i):m for j,i,m in f['MS']}
        self.f=f
        self.point=record['point']
        self.ops=f['operations']
        self.cfg=f['buffers']
        self.rows={tuple(k):[m,s,c,r] for k,m,s,c,r in t['rows']}
        self.roles={tuple(r['chosen']):r for r in t['roles']}
        self.takes={tuple(r['op']):r for r in t['took']}
        self.admissions={(r['buffer'],tuple(r['trigger']) if r['trigger'] else None):r for r in t['admissions']}
        self.unblock={tuple(k):tuple(u) for k,u in t['triggers']}
        self.events={r['event_id']:r for r in t['events']}
        self.eid={(key(r),r['kind']):i for i,r in self.events.items()}
        self.logs=t['buffer_events']
        self.inventory={}
        self.buf_ids={}
        self.devices=defaultdict(list)
        self.previous={}
        self.following={}
        self.gaps={}
        self.window={}
        self.low={}
        for op,row in self.rows.items():
            self.devices[row[0]].append(op)
        for seq in self.devices.values():
            for u,v in zip(seq,seq[1:]):
                self.previous[v]=u
                self.following[u]=v
        analyzer=StageBufferWIPScheduler(self.ops,self.cfg)
        schedule=[dict(job=j,op=i,machine=m,start=s,end=c,release=r,buffer_in=self.ops[j][i]['buffer_in'],
                       buffer_out=self.ops[j][i]['buffer_out']) for (j,i),(m,s,c,r) in self.rows.items()]
        traces={b:[(x['time'],x['level_after'],x['action'],x['job']) for x in log] for b,log in self.logs.items()}
        self.production_stats=analyzer.analyze(schedule,traces,self.point[0])['shortage']
        assert self.production_stats['total_shortage_area']==self.point[1]
        for b,log in self.logs.items():
            occupants=set(self.cfg[b].get('init_content') or [])
            self.buf_ids[b]=[e['event_id'] for e in log]
            states=[]
            for e in log:
                if e['action']=='put':
                    assert e['job'] not in occupants
                    occupants.add(e['job'])
                elif e['action']=='take':
                    occupants.remove(e['job'])
                assert len(occupants)==e['level_after']<=self.cfg[b]['capacity']
                states.append(frozenset(occupants))
            self.inventory[b]=states
            info=self.production_stats
            w=(info['per_buffer_active_start'][b],info['per_buffer_active_end'][b])
            self.window[b]=w
            self.low[b]=info['per_buffer_low_wip'][b]
            assert self.low[b]==(self.cfg[b]['capacity']+2)//3
            expected=min(sum(min(o['machines'].values()) for o in seq[:i+1])
                         for seq in self.ops.values() for i,op in enumerate(seq) if op['buffer_out']==b)
            assert w==(expected,max((e['time'] for e in log if e['action']=='take'),default=expected))
            self.gaps[b]=portions(traces[b],*w)

        incoming,outgoing=defaultdict(list),defaultdict(list)
        self.in_edge=defaultdict(list)
        for e in t['edges']:
            u,v=e['src_event_id'],e['dst_event_id']
            assert u<v
            p=0
            if e['kind']=='processing':
                j,i=key(self.events[u]); p=self.ops[j][i]['machines'][self.ms[j,i]]
            incoming[v].append((u,p))
            outgoing[u].append((v,p))
            self.in_edge[v].append(e)
        self.fixed={}
        for i in sorted(self.events):
            self.fixed[i]=max((self.fixed[u]+p for u,p in incoming[i]),default=0)
            assert self.fixed[i]==self.events[i]['time']
        tail={}
        for i in reversed(sorted(self.events)):
            tail[i]=max((tail[v]+p for v,p in outgoing[i]),default=0)
        self.slack={i:self.point[0]-self.fixed[i]-tail[i] for i in self.events}
        assert min(self.slack.values())==0
        roots=[i for i,v in self.events.items() if v['kind']=='release' and v['time']==self.point[0]]
        self.critical=set(roots)
        for v in roots:
            for u,p in incoming[v]:
                if u not in self.critical and self.fixed[u]+p==self.fixed[v]:
                    roots.append(u)
                    self.critical.add(u)
        assert self.critical=={i for i,x in self.slack.items() if x==0}

        self.helper=WIPGraphDualPopulation(self.ops,self.cfg,N=1,N_A=2,FE_max=2,variant='HLNS_FULL',seed=0)
        self.ind=Individual(self.order,self.ms)
        self.ranks={k:i for i,k in enumerate(self.order)}
        self.enc=Encoder(self.ops)
        self.op_edits={}

    def metadata(self):
        return dict(parent=self.id,instance=self.instance,region=self.region)

    def info(self,op):
        if op is None:
            return None
        m,s,c,r=self.rows[op]
        follow=self.following.get(op)
        nxt=(op[0],op[1]+1)
        if nxt not in self.rows:
            nxt=None
        release=self.eid[op,'release']
        return dict(op=op,machine=m,start=s,complete=c,release=r,blocking=r-c,
                    event_ids={x:self.eid[op,x] for x in ('start','complete','release')},
                    start_dependencies=self.in_edge[self.eid[op,'start']],
                    release_dependencies=self.in_edge[release],
                    release_slack=self.slack[release],strict=release in self.critical,
                    machine_successor=follow,machine_gap=self.rows[follow][1]-r if follow else None,
                    material_successor=nxt,material_gap=self.rows[nxt][1]-r if nxt else None,
                    successor_processing=self.rows[follow][2]-self.rows[follow][1] if follow else None,
                    trigger=self.unblock.get(op))

    def os_moves(self,u,v):
        m,_=moves({'method':'observed','os_pair':(u,v)},self.helper,self.ind,self.ranks,self.enc)
        return [x[0] for x in m]

    def earlier_os(self,v):
        u=self.previous.get(v)
        if u and list(v) in [k for k,*_ in self.roles[u]['eligible']]:
            return [(x,self.rows[u][1],u) for x in self.os_moves(u,v)]
        return []

    def machine_choices(self,op):
        m,s,c,_=self.rows[op]
        return [(k,p-(c-s)) for k,p in self.ops[op[0]][op[1]]['machines'].items() if k!=m]

    def occupancy(self,mid,marker):
        seq=self.devices[mid]
        ns=[self.eid[op,'start'] for op in seq]
        pos=bisect_left(ns,marker)-1
        if pos>=0 and self.eid[seq[pos],'release']>=marker:
            return seq[pos]
        return None

    def residents(self,b,marker):
        k=bisect_left(self.buf_ids[b],marker)-1
        return sorted(self.inventory[b][k]) if k>=0 else []

    def take_event(self,e):
        return tuple(key(self.events[e['cause_event_id']]))

    def faster_paths(self,op,when):
        choices=[dict(edit=('MS',*op,m),op=op,method='faster_processing',delta=-d,
                      reference_time=when+d,links=dict(original_machine=self.ms[op],processing_delta=d),
                      control='MS_processing')
                 for m,d in self.machine_choices(op) if d<0]
        choices.extend(dict(edit=edit,op=op,method='earlier_ready_machine_dispatch',delta=self.rows[op][1]-t,
                            reference_time=when-(self.rows[op][1]-t),links=dict(replaced_predecessor=u,earlier_dispatch=t),
                            control='OS_machine_competition')
                       for edit,t,u in self.earlier_os(op) if t<self.rows[op][1])
        return choices


def candidate(p,family,target,hyp,path,reason,where,conditions,cost,basis,**extra):
    return dict(**p.metadata(),family=family,target=target,objective='Shortage' if family.startswith('C3') else 'Makespan',
                phenomenon=hyp,limiting_relation=reason,decision_to_change=path['method'],
                original_decision=where,alternative=path['edit'],control=path['control'],
                path=path,necessary_conditions=conditions,risks=cost,structure=basis,evidence='条件性推断',
                **extra)


def blocking(p,add):
    all_rows=[]
    cap_rows=[]
    for op,row in p.rows.items():
        if row[3]<=row[2]:
            continue
        inf=p.info(op)
        b=p.ops[op[0]][op[1]]['buffer_out']
        actual=p.unblock[op]
        complete,release=p.eid[op,'complete'],p.eid[op,'release']
        lo,hi=bisect_right(p.buf_ids[b],complete),bisect_left(p.buf_ids[b],release)
        opportunities=[]
        for e in p.logs[b][lo:hi]:
            if e['action']!='take':
                continue
            take=p.take_event(e)
            adm=p.admissions[b,take]
            waiting=sorted(adm['candidates'],key=lambda a:(a['completed'],a['op']))
            served=[w['op'] for w in waiting if w['won']]
            assert list(op) in [w['op'] for w in waiting]
            won=list(op) in served
            opportunities.append(dict(event=e['event_id'],time=e['time'],trigger=take,spaces=adm['free'],
                                      waiting=waiting,eligible=True,served=served,won=won,
                                      reason='admitted' if won else 'earlier_FIFO_or_identity_tie'))
        assert opportunities and opportunities[-1]['trigger']==actual and opportunities[-1]['won']
        missed=sum(not s['won'] for s in opportunities)
        first_gap=opportunities[0]['time']-row[2]
        category='A_no_earlier_opportunity' if missed==0 else 'B_FIFO_initial_immediate' if first_gap==0 else 'C_wait_then_FIFO_loss'
        role=p.roles[actual]
        alt_take=[a for a in role['eligible'][1:] if a[2]==b]
        examined=[]
        where=[]
        eligible_map=[]
        if inf['strict']:
            markers=[(complete,row[2])]+[(x['event'],x['time']) for x in opportunities if not x['won']]
            for eid,t in markers:
                residents=[]
                for job in p.residents(b,eid):
                    take=(job,actual[1])
                    m,s,c,r=p.rows[take]
                    # An already-started operation at the same timestamp has no alternative take here.
                    if p.eid[take,'start']<eid:
                        continue
                    busy=p.occupancy(m,eid)
                    idle=[m2 for m2,_ in p.machine_choices(take) if p.occupancy(m2,eid) is None]
                    residents.append(dict(op=take,inventory_ready=True,chosen_machine=m,assigned_busy=busy,
                                          occupant_release=p.rows[busy][3] if busy else None,
                                          occupant_status=('processing' if p.eid[busy,'complete']>=eid else 'blocked_after_completion') if busy else 'idle',
                                          actual_take=s,alternative_idle_machines=idle,
                                          occupant_processing_options=p.machine_choices(busy) if busy else [],
                                          occupant_ready_competitors=p.roles[busy]['alternatives'] if busy else {}))
                    if t<row[3] and t<s and busy:
                        for m2 in idle:
                            path=dict(edit=('MS',*take,m2),op=take,method='reassign_resident_to_idle_machine',
                                      control='MS_buffer_resident',links=dict(marker=eid,time=t,occupied_by=busy))
                            eligible_map.append(path)
                examined.append(dict(marker=eid,time=t,residents=residents))
            for edit,t,u in p.earlier_os(actual):
                if t<row[3]:
                    eligible_map.append(dict(edit=edit,op=actual,method='advance_actual_take_via_ready_machine_competition',
                                             control='OS_machine_competition',links=dict(replaced_predecessor=u,time=t)))
            for path in eligible_map:
                add(candidate(p,'C1',op,'strict blocked release',path,'no capacity or prior FIFO allocation',
                              dict(trigger=actual,release=row[3],category=category),
                              'preserve job identity, actual early take, capacity and P1 waiting order',
                              'alternative machine load, prior occupation and other release links may change',
                              'buffer_capacity_cross_stage',buffer=b,target_op=op,release=row[3],sort_time=row[3]))
        all_rows.append(dict(**p.metadata(),**inf,buffer=b,category=category,first_gap=first_gap,missed=missed,
                             trigger_alternative_same_buffer=len(alt_take),resident_snapshot_count=len(examined),
                             with_mapping=bool(eligible_map)))
        cap_rows.append(dict(op=op,buffer=b,category=category,strict=inf['strict'],complete=row[2],release=row[3],
                             first_gap=first_gap,opportunities=opportunities,actual_trigger=actual,
                             trigger_dispatch=role['start_id'],same_buffer_ready_alternatives=alt_take,
                             examined_before_opportunity=examined))
    return all_rows,cap_rows


def fifo(p,add):
    results=[]
    for (b,trigger),adm in p.admissions.items():
        if not adm['contested']:
            continue
        for w in (x for x in adm['candidates'] if x['won']):
            wi=tuple(w['op'])
            ref=p.info(wi)
            for z in (x for x in adm['candidates'] if not x['won']):
                op=tuple(z['op'])
                info=p.info(op)
                desired=info['strict'] and ref['release_slack']>0
                prior=p.faster_paths(op,info['complete'])
                alternate=p.machine_choices(wi)
                # Under a fixed start-time illustration, charge the proposed slower processing
                # against margin before proposing it. The graph cannot bound the actual child.
                moves=[v for v in prior if (v['reference_time'],op)<(w['completed'],wi)]
                slower=[dict(edit=('MS',*wi,m),op=wi,method='delay_FIFO_incumbent_conditionally',
                             control='MS_processing',links=dict(processing_delta=d,incumbent_parent_slack=ref['release_slack']),
                             reference_time=ref['complete']+d)
                        for m,d in alternate if 0<d<=ref['release_slack'] and (z['completed'],op)<(w['completed']+d,wi)]
                fmt=lambda x:dict(x,alternate_machines=p.machine_choices(tuple(x['op'])),
                                  missed_before_trigger=sum(
                                      (other['trigger']!=trigger and p.eid[tuple(other['trigger']),'start']<p.eid[trigger,'start'])
                                      for (bb,tt),other in p.admissions.items() if bb==b and other['trigger'] and
                                      any(tuple(c['op'])==tuple(x['op']) and not c['won'] for c in other['candidates'])))
                results.append(dict(**p.metadata(),buffer=b,trigger=trigger,time=adm['time'],spaces=adm['free'],
                                    waiter_count=len(adm['candidates']),fifo_tie=ref['complete']==info['complete'],
                                    winner=fmt(ref),loser=fmt(info),desired_asymmetry=desired,
                                    loser_resource_options=len(prior),mapped=desired and bool(moves+slower)))
                if not desired:
                    continue
                for path in moves+slower:
                    add(candidate(p,'C2',(trigger,op),'strict waiter vs incumbent with parent slack',path,
                                  'FIFO rank and capacity at fixed trigger',dict(winner=ref,waiter=info),
                                  'same trigger interpretable; actual wait order must change; FIFO identity tie',
                                  'must inspect cost to old winner and both downstream chains',
                                  'fifo_cross_stage',buffer=b,target_op=op,old_winner=wi,trigger=trigger,
                                  release=info['release'],sort_time=adm['time']))
    return results


def local_move(p,b,e,new_time,a,z):
    """Frozen event-only move, preserving other micro-events in their original order."""
    t=e['time']
    direction=(1 if e['action']=='put' else -1)*(1 if new_time<t else -1)
    lo,hi=sorted((t,new_time))
    window=p.window[b]
    level=p.low[b]
    delta=0
    local=0
    for x,y,w in p.gaps[b]:
        change=max(0,level-w)-max(0,level-w-direction)
        delta+=max(0,min(y,hi)-max(x,lo))*change
        local+=max(0,min(y,hi,z)-max(x,lo,a))*change
    events=[(r['time'],r['event_id'],r) for r in p.logs[b] if r['event_id']!=e['event_id']]
    events.append((new_time,float('inf'),e))
    occupants=set(p.cfg[b].get('init_content') or ())
    violations=set()
    for at,_,ev in sorted(events):
        if ev['action']=='take':
            if ev['job'] not in occupants:
                violations.add('take_before_own_put')
            else:
                occupants.remove(ev['job'])
        elif ev['action']=='put':
            if len(occupants)>=p.cfg[b]['capacity']:
                violations.add('buffer_capacity_prefix')
            if ev['job'] in occupants:
                violations.add('duplicate_job')
            occupants.add(ev['job'])
    op=key(p.events[e['cause_event_id']])
    row=p.rows[op]
    if e['action']=='put' and new_time<row[2]:
        violations.add('before_frozen_upstream_completion')
    if e['action']=='take' and new_time!=row[1]:
        violations.add('take_not_at_frozen_dispatch')
    if e['action']=='put' and new_time>row[3] and p.following.get(op) and new_time>p.rows[p.following[op]][1]:
        violations.add('machine_overlap_if_release_delayed')
    return dict(original=t,assumed=new_time,fixed_window=window,buffer_area_reduction=delta,
                episode_area_reduction=local,inventory_step=direction,
                event_only_feasible=not violations,violations=sorted(violations),
                convention='new time after pre-existing micro-events at same time')


def shortage(p,add):
    rows=[]
    dependencies=[]
    zero_dips=[]
    for b,segments in p.gaps.items():
        low=p.low[b]
        start,end=p.window[b]
        log=p.logs[b]
        put=[e for e in log if e['action']=='put']
        by_time=defaultdict(list)
        for e in log:
            by_time[e['time']].append(e)
        for t,evs in by_time.items():
            if start<=t<end and evs[-1]['level_after']>=low and any(e['level_after']<low for e in evs):
                for e in evs:
                    if e['action']=='take' and e['level_before']>=low>e['level_after']:
                        zero_dips.append(dict(buffer=b,time=t,event=e['event_id'],level=e['level_after']))
        episodes=[]
        for a,z,w in segments:
            if w>=low:
                continue
            if episodes and episodes[-1][-1][1]==a:
                episodes[-1].append((a,z,w))
            else:
                episodes.append([(a,z,w)])
        b_area=0
        for index,slices in enumerate(episodes):
            a,z=slices[0][0],slices[-1][1]
            tag=f'{b}:{index}'
            values=[e for e in log if a<=e['time']<=z and e['action']!='init']
            start_take=[e for e in values if e['time']==a and e['action']=='take' and e['level_before']>=low>e['level_after']]
            restoring=[e for e in values if e['time']==z and e['action']=='put' and e['level_before']<low<=e['level_after']]
            deepen=[e for e in values if a<=e['time']<z and e['action']=='take' and
                    max(0,low-e['level_after'])>max(0,low-e['level_before'])]
            area_here=sum((y-x)*(low-w) for x,y,w in slices)
            b_area+=area_here
            supply=[]
            # All active suppliers whose put is inside or could overlap this episode;
            # include the earliest outside put by another operation as a boundary witness.
            considered=[e for e in put if a<=e['time']<=z or
                        (e['time']>z and p.info(key(p.events[e['cause_event_id']]))['start']<=z)]
            first_out=next((e for e in put if e['time']>z),None)
            if first_out and first_out not in considered:
                considered.append(first_out)
            demands=[]
            for e in considered:
                op=key(p.events[e['cause_event_id']])
                inf=p.info(op)
                opts=p.faster_paths(op,e['time'])
                retained=[]
                for option in opts:
                    assumed=max(0,option['reference_time'])
                    if assumed>=e['time']:
                        continue
                    impact=local_move(p,b,e,assumed,a,z)
                    # A mapped move must land within a deficient portion to be
                    # relevant to this target under the frozen-event lens.
                    if impact['episode_area_reduction']<=0:
                        continue
                    retained.append(dict(option,impact=impact))
                    structure='shortage_gap_supply'
                    add(candidate(p,'C3_supply',tag,'positive duration shortage episode',option,
                                  'actual replenishment and preceding machine availability',
                                  dict(operation=op,put=e['time'],event=e['event_id']),
                                  'earlier physical put must fit capacity, exact job route and machine release; overtaking is conditional',
                                  'changing the source also changes actual ready times, later takes, other buffers and Makespan',
                                  structure,buffer=b,episode=[a,z],event_op=op,event_time=e['time'],
                                  episode_area=area_here,sort_time=a,lens=impact))
                supply.append(dict(event=e['event_id'],operation=inf,actual_put=e['time'],
                                   next_source_wait=(e['time']-max(a,inf['start'])),
                                   potential_paths=len(opts),positive_mapped_paths=retained,
                                   role='within_or_closes' if e['time']<=z else 'alternate_later_supplier'))
            for e in deepen:
                op=key(p.events[e['cause_event_id']])
                d=p.roles[op]
                choices=[]
                for contender,m,bin_id,_,_,_ in d['eligible'][1:]:
                    if m!=d['machine']:
                        continue
                    v=tuple(contender)
                    alternate_pt=p.rows[v][2]-p.rows[v][1]
                    earliest=t0=e['time']+alternate_pt
                    impact=local_move(p,b,e,earliest,a,z)
                    if impact['episode_area_reduction']<=0:
                        continue
                    for edit in p.os_moves(op,v):
                        path=dict(edit=edit,op=op,method='delay_target_take_via_ready_competitor',
                                  control='OS_machine_competition',
                                  links=dict(replacement=v,replacement_buffer=bin_id,
                                             same_buffer_immediate_debit=bin_id==b,
                                             processing_bound=t0))
                        choices.append(dict(path,impact=impact))
                        add(candidate(p,'C3_demand',tag,'shortage-forming/deepening take',path,
                                      'take equals non-delay dispatch; another ready job may occupy same machine',
                                      dict(take=op,time=e['time'],event=e['event_id']),
                                      'most dispatch states cannot independently delay a take; same-buffer replacement also consumes stock; preserve feasibility',
                                      'may change releases, other buffers, consumption and Makespan',
                                      'shortage_gap_demand',buffer=b,episode=[a,z],event_op=op,
                                      event_time=e['time'],sort_time=a,episode_area=area_here,lens=impact))
                demands.append(dict(take=e,operation=p.info(op),eligible=d['eligible'],choices=choices))
            rows.append(dict(**p.metadata(),episode=tag,buffer=b,active_start=start,active_end=end,
                             start=a,end=z,length=z-a,max_depth=max(low-w for _,_,w in slices),
                             area=area_here,threshold=low,segments=[(x,y,low-w) for x,y,w in slices],
                             start_boundary=a==start,end_boundary=z==end,
                             start_take=[e['event_id'] for e in start_take],deepening_take=[e['event_id'] for e in deepen],
                             replenishment_put=[e['event_id'] for e in values if e['action']=='put' and e['level_after']>e['level_before']],
                             terminating_put=[e['event_id'] for e in restoring],
                             supply_mapping=any(s['positive_mapped_paths'] for s in supply),
                             demand_mapping=any(s['choices'] for s in demands)))
            dependencies.append(dict(episode=tag,buffer=b,segments=slices,time_window=[start,end],threshold=low,
                                     forming_take=start_take,deepening_take=deepen,restoring_put=restoring,
                                     atomic_events=values,supply=supply,demand=demands,
                                     inter_put_intervals=list(zip(sorted({a,z}|{e["time"] for e in values if e["action"]=="put"}),
                                                                 sorted({a,z}|{e["time"] for e in values if e["action"]=="put"})[1:]))))
        assert b_area==p.production_stats['per_buffer_shortage_area'][b],(p.id,b,b_area)
    assert sum(x['area'] for x in rows)==p.point[1]
    return rows,dependencies,zero_dips


def freeze():
    before=protected()
    candidates=[]
    assert len(frozen_files())==18
    blocks,fifos,episodes=[],[],[]
    capital,deps={},{}
    scores=[]
    for file in frozen_files():
        r=read(file)
        assert r['policy']=='P1' and r['cohort']=='main'
        p=Parent(r)
        local=[]
        def add(c):
            local.append(c)
        bb,cap=blocking(p,add)
        ff=fifo(p,add)
        ss,dd,zero=shortage(p,add)
        blocks.extend(bb)
        fifos.extend(ff)
        episodes.extend(ss)
        capital[p.id]=cap
        deps[p.id]=dict(intervals=dd,instantaneous_below_threshold=zero)
        candidates.extend(local)
        disagreements={(x['buffer'],x['time'],tuple(x['trigger'])) for x in ff if x['desired_asymmetry']}
        eligible_fifo={tuple(x['trigger']) for x in ff if x['mapped']}
        strict=[x for x in bb if x['strict']]
        scores.append(dict(**p.metadata(),events=len(p.events),makespan=p.point[0],shortage=p.point[1],
                           blocked=len(bb),strict_blocked=len(strict),
                           strict_classes=dict(Counter(x['category'] for x in strict)),
                           strict_resident_alternatives=sum(any(zz['alternative_idle_machines']
                                for st in x['examined_before_opportunity'] for zz in st['residents']) for x in cap if x['strict']),
                           strict_trigger_swap=sum(bool(x['trigger_alternative_same_buffer']) for x in strict),
                           strict_mapped=sum(x['with_mapping'] for x in strict),
                           competitions=len({(x['buffer'],x['time'],tuple(x['trigger'])) for x in ff}),
                           fifo_pairs=len(ff),fifo_asymmetric_events=len(disagreements),
                           fifo_asymmetric_pairs=sum(x['desired_asymmetry'] for x in ff),
                           fifo_mapped_events=len(eligible_fifo),
                           shortage_episodes=len(ss),shortage_area=sum(x['area'] for x in ss),
                           shortage_begins_window=sum(x['start_boundary'] for x in ss),
                           shortage_opening_cross_take=sum(bool(x['start_take']) for x in ss),
                           shortage_stops_window=sum(x['end_boundary'] for x in ss),
                           shortage_ends_put=sum(bool(x['terminating_put']) for x in ss),
                           shortage_supply_mapped=sum(x['supply_mapping'] for x in ss),
                           shortage_demand_mapped=sum(x['demand_mapping'] for x in ss),
                           instant_zero= len(zero),candidate_counts=dict(Counter(x['family'] for x in local))))
        print(p.id,len(p.events),len(strict),len(disagreements),len(ss),len(local),flush=True)
    for idx,c in enumerate(candidates,1):
        c['id']=f'C{idx:06}'
    dump('decision_candidates.json',candidates)
    csv_out('critical_blocking.csv',blocks)
    csv_out('fifo_competition_analysis.csv',fifos)
    csv_out('shortage_intervals.csv',episodes)
    dump('capacity_opportunities.json',capital)
    dump('shortage_dependencies.json',deps)
    by_family=defaultdict(set)
    for a in candidates:
        by_family[a['family']].add((a['parent'],tuple(a['alternative'])))
    overlaps={f'{a}_{b}':len(by_family[a]&by_family[b]) for a in sorted(by_family)
                    for b in sorted(by_family) if a<b}
    stats=dict(parents=scores,overlap_unique_parent_edits=overlaps,
               unique_edits_by_family={k:len(v) for k,v in sorted(by_family.items())},
               ordinary_machine_os_unique=len({(a['parent'],tuple(a['alternative'])) for a in candidates
                                               if a['control']=='OS_machine_competition'}),
               formula='reduction = old positive deficit - new positive deficit, integrated over frozen window')
    dump('structure_summary.json',stats)
    dump('frozen_manifest.json',dict(candidate_sha256=filehash(HERE/'decision_candidates.json'),
         protocol_sha256=filehash(HERE/'protocol.md'),
         sources={file.name:filehash(file) for file in frozen_files()}))
    assert protected()==before
    dump('protection.json',dict(unchanged=True,branch=subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip(),
         commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),**before))


if __name__=='__main__':
    freeze()
