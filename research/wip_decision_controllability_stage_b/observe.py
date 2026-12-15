"""Capture pre-dispatch state while using the unchanged Stage-A policies."""
from collections import defaultdict
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
A=HERE.parent/'buffer_arbitration_stage_a'
sys.path[:0]=[str(A),str(ROOT)]
from policy_decoder import PolicyScheduler
from run import validated, protection as stage_a_protection


def protected():
    p=stage_a_protection()
    for f in sorted(A.iterdir()):
        if f.is_file():
            p['sha256'][str(f.relative_to(ROOT))]=hashlib.sha256(f.read_bytes()).hexdigest()
    return p


class Observer(PolicyScheduler):
    def __init__(self,f,policy,all_states,wanted):
        super().__init__(f['operations'],f['buffers'],policy,audit='summary')
        self.all_states=all_states
        self.wanted=wanted
        self.dispatch={}
        self.sequence=[]
        self.latest={}

    def _select_startable(self, **kw):
        choice=super()._select_startable(**kw)
        if choice is None:
            return choice
        u=choice[:2]
        t=kw['t']
        selection=kw['selection_data']
        self.sequence.append((t,*u,choice[2]))
        if self.all_states or (t in self.wanted[0] or u in self.wanted[1]):
            eligible=[]
            for j,step in kw['job_next'].items():
                if kw['job_done'][j] or step>=len(selection[j]):
                    continue
                op,m,b=selection[j][step]
                available=kw['blocked'][m] is None and kw['machine_free_at'][m]<=t
                item=b is None or j in self.buffers[b].content
                if available and item:
                    eligible.append((op,m,b,kw['priority_rank'][op],available,item))
            eligible.sort(key=lambda x:x[3])
            assert eligible[0][0]==u
            busy=[]
            blocked=[]
            for m,at in kw['machine_free_at'].items():
                blk=kw['blocked'][m]
                if blk:
                    blocked.append((m,blk.job,blk.op_idx,blk.buffer_out,at))
                elif at>t:
                    busy.append((m,self.latest[m],at))
            state=dict(next=list(kw['job_next'].items()),done=[j for j,b in kw['job_done'].items() if b],
                       busy=busy,blocked=blocked,
                       inventory={b:sorted(buf.content) for b,buf in self.buffers.items()})
            b=self.operations[u[0]][u[1]]['buffer_in']
            self.dispatch[u]=dict(time=t,micro=len(self.sequence)-1,chosen=u,machine=choice[2],buffer=b,
                                  state=state,eligible=eligible,physical_key=digest(state))
        self.latest[choice[2]]=u
        return choice


def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def actual(f,policy,order,ms,all_states=False,wanted=((),())):
    dec=Observer(f,policy,all_states,wanted)
    m,s,tr,p=dec.decode(order,ms,return_provenance=True)
    stats=dec.analyze(s,tr,m)
    validated(dict(f,OS=order,MS=[(*k,v) for k,v in ms.items()]),(m,s,tr,p,stats))
    assert len(dec.sequence)==len(s)
    assert all((r['start'],r['job'],r['op'],r['machine'])==a for r,a in zip(s,dec.sequence))
    rows={(r['job'],r['op']):(r['machine'],r['start'],r['end'],r['release']) for r in s}
    took={}
    takes=defaultdict(list)
    for b,log in p.buffer_events.items():
        for e in log:
            if e.action=='take':
                cause=p.events[e.cause_event_id]
                key=(cause.job,cause.op_idx)
                took[key]=dict(time=e.time,buffer=b,op=key,id=e.event_id,dispatch_id=cause.event_id,
                               wip=[e.level_before,e.level_after],index=len(takes[b]))
                takes[b].append(key)
    admissions={(x['buffer'],x['trigger']):x for x in dec.admissions}
    assert len(admissions)==len(dec.admissions)
    for key,rec in took.items():
        adm=admissions.get((rec['buffer'],key))
        rec['released']=[(z['op'],z['machine'],rows[z['op']][3]) for z in adm['candidates'] if z['won']] if adm else []
        rec['wip_after_admission']=rec['wip'][1]+len(rec['released'])
    triggers={(p.events[e.dst_event_id].job,p.events[e.dst_event_id].op_idx):
              (p.events[e.src_event_id].job,p.events[e.src_event_id].op_idx)
              for e in p.active_dependencies if e.kind=='unblocking'}
    result=dict(rows=rows,buffers=tr,roles=dec.dispatch,sequence=dec.sequence,
                admissions=admissions,took=took,takes=dict(takes),triggers=triggers,
                point=[m,stats['shortage']['total_shortage_area'],stats['blocking']['total_blocking_time']])
    if all_states:
        result.update(events=[asdict(v) for v in p.events.values()],edges=[asdict(e) for e in p.active_dependencies],
                      buffer_events={b:[asdict(e) for e in rows] for b,rows in p.buffer_events.items()})
        for key,d in result['roles'].items():
            d['start_id']=p.op_events[key]['start']
            rel=took.get(key)
            if rel is not None:
                d['take']=rel
            ready=d['eligible']
            d['alternatives']={group:[q[0] for q in ready[1:] if
                                     ('same_machine' if q[1]==d['machine'] else
                                      'same_buffer_other_machine' if q[2] is not None and q[2]==d['buffer']
                                      else 'other')==group] for group in ('same_machine','same_buffer_other_machine','other')}
    return result


def physical_diff(parent,child):
    changed=[(k,r,child['rows'][k]) for k,r in parent['rows'].items() if r!=child['rows'][k]]
    candidates=[]
    for k,old,new in changed:
        if old[0]!=new[0]:
            candidates.append((min(old[1],new[1]),'start_machine',k,old,new))
        for pos,field in ((1,'start'),(2,'complete'),(3,'release')):
            if old[pos]!=new[pos]:
                candidates.append((min(old[pos],new[pos]),field,k,old,new))
    trace_changed=[]
    for buffer,events in parent['buffers'].items():
        other=child['buffers'][buffer]
        if events!=other:
            trace_changed.append(buffer)
            for a,b in zip(events,other):
                if a!=b:
                    candidates.append((min(a[0],b[0]),'inventory',buffer,a,b))
                    break
    first=min(x[0] for x in candidates) if candidates else None
    first_rows=[x for x in candidates if x[0]==first]
    micro=next(((a,b) for a,b in zip(parent['sequence'],child['sequence']) if a!=b),None)
    return dict(first_physical=first,first_details=first_rows,first_dispatch=micro,
                changed_ops=len(changed),changed_machines=len({r[0] for _,p,c in changed for r in (p,c)}),
                changed_buffers=len(trace_changed),changed_unblocks=sum(
                    parent['triggers'].get(k)!=child['triggers'].get(k)
                    for k in set(parent['triggers'])|set(child['triggers'])),
                same_schedule=not changed and not trace_changed and parent['triggers']==child['triggers'],
                order_only=not changed and not trace_changed and parent['triggers']==child['triggers'] and bool(micro))
