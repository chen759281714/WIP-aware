from metrics import *
from evaluate import actual_row
def series(log,kind):return [(e['time'],e['job']) for e in log if e['action']==kind]
def change(x,y,lo=0,hi=float('inf')):
    a,b=[[t for t,j in seq] for seq in (x,y)]
    assert len(a)==len(b)
    return [t for t in sorted({lo,*a,*b}) if lo<=t<=hi and bisect_right(b,t)>bisect_right(a,t)]
def queue(rows,ids,adms,logs,u,b):
    _,s,c,r=rows[u];i=ids[u];q=[]
    for w in adms:
        if w['buffer']!=b or not any(tuple(k['op'])==u for k in w['candidates']):continue
        take=next(e for e in logs if e['action']=='take' and e['cause_event_id']==w['trigger_event_id'])
        assert i['complete']<take['event_id']<i['release']
        order=sorted(w['candidates'],key=lambda z:(z['completed'],z['op']))
        assert all(k['won']==(j<w['free']) for j,k in enumerate(order))
        q.append(dict(time=w['time'],id=take['event_id'],trigger=w['trigger'],waiting=[z['op'] for z in order],served=[z['op'] for z in order if z['won']]))
    if r>c:assert q and q[-1]['time']==r and list(u) in q[-1]['served']
    put=next(e for e in logs if e['job']==u[0] and e['action']=='put')
    assert put['time']==r
    return q
def diagnose():
    sup=[];cap=[];examples={}
    cache={(r['parent'],r['code']):r for r in map(json.loads,(S/'cache.jsonl').read_text().splitlines())}
    sc=read(S/'local_supply_estimates.json')
    for pid,d in load('candidate_sets.json').items():
        replays={tuple(x['edit']):x for x in read(C/'validation_records'/(pid+'.json.gz'))['replays']}
        p=parent(pid);ids={op:{w:p.eid[op,w] for w in ('start','complete','release')} for op in p.rows}
        for r in map(json.loads,(H/(pid+'.jsonl')).read_text().splitlines()):
            if not(r['cap'] or r['sup']):continue
            k=r['code'];m=r['gain_M'];s=r['gain_S']
            base=dict(parent=pid,code=k,edit=r['edit'],M=m,S=s,dom=min(m,s)>=0 and max(m,s)>0)
            if r['trace']:
                tr=read(H/'traces'/(k+'.gz'));rows={tuple(u):z for u,*z in tr['rows']}
            for n in r['cap']:
                done=set();ids2={tuple(u):v for u,v in tr['ids']}
                for u,a,v,(b,marker,t,machine,busy) in d['pools'][n][k]:
                    u=tuple(u);v=tuple(v)
                    if (u,v) in done:continue
                    done.add((u,v))
                    old=p.logs[b];new=tr['logs'][b]
                    q=queue(p.rows,ids,p.admissions.values(),old,u,b)
                    z=queue(rows,ids2,tr['fifo'],new,u,b)
                    x,y=[series(log,'take') for log in (old,new)]
                    c,h=p.rows[u][2:];cc,hh=rows[u][2:]
                    early=change(x,y);late=change(y,x);win=change(x,y,c,h)
                    first=next((j for j in range(len(x)) if x[j]!=y[j]),None)
                    swap=first!=None and x[first][0]==y[first][0]
                    release=h-hh;take=p.rows[v][1]-rows[v][1]
                    served=[e for e in z if e['time'] in early and e['time']<h]
                    idle=None
                    if n.endswith('2'):
                        start=rows[v][1]
                        idle=not any(p.rows[o][1]<=start<p.rows[o][3] for o in p.devices[rows[v][0]])
                    row=dict(**base,group=n,u=u,v=v,buffer=b,marker=marker,time=t,old_machine=machine,new_machine=rows[v][0],idle_at_new_start=idle,
                        original=[c,h,p.rows[v][1]],child=[cc,hh,rows[v][1]],advance=take,release=release,block=h-c-hh+cc,complete=c-cc,
                        early=early,late=late,window=win,before=[j for j in early if j<c],child_window=change(x,y,cc,hh),
                        delayed_jobs=sum(dict((job,t) for t,job in y)[job]>t for t,job in x),
                        fifo_parent=q,fifo_child=z,old_trigger=q[-1]['trigger'],new_trigger=z[-1]['trigger'] if z else None,
                        earlier_admission=served,prior_served=any(list(u) not in e['served'] for e in served),
                        comparable=bool(z and c==cc and z[0]['waiting']==q[0]['waiting']),
                        A=take>0 and not early and not late,B=bool(take>0 and swap and any(j>y[first][0] for j in win)),
                        C=bool(win and release<=0 and any(list(u) not in e['served'] for e in served)),
                        D=bool(c==cc and release>0 and z and hh in win),E=release>0 and m<=0,F=not win and release<=0 and m>0)
                    cap.append(row)
                    for key in 'ABCDEF':
                        if row[key]:examples.setdefault(n+key,row)
                    if row['D'] and m>0:examples.setdefault(n+'success',row)
            if r['sup']:
                ref=sc[pid][k];b=ref['buffer'];n='L3' if r['edit'][0]=='OS' else 'L4'
                if r['trace'] or tuple(r['edit']) in replays:
                    if not r['trace']:tr=replays[tuple(r['edit'])]
                    info=actual_row(p,ref,tr)
                    x=series(p.logs[b],'put');y=[(t,j) for t,w,kind,j in tr['buffers'][b] if kind=='put']
                    early=bool(change(x,y));swap=any(t==tt and j!=jj for (t,j),(tt,jj) in zip(x,y))
                else:
                    info=cache[pid,k];early=False if info['unchanged_supply'] else None;swap=True if info['unchanged_supply'] and info['actual_advance']>0 else None
                gain=info['actual_advance']
                row=dict(**base,group=n,op=ref['target'],buffer=b,advance=gain,old=ref['old'],child=info['actual_scr'],early=early,substitute=swap,
                    exact_substitution=gain>0 and info['unchanged_supply'],gap=info['target_gains'],gap_any=max(info['target_gains'].values())>0,
                    fixed=info['fixed_buffer_gain'],actual=info['buffer_gain'],old_end=info['parent_end'],new_end=info['child_end'],
                    score=ref['S2'] if n=='L4' else None,positive=n=='L4' and ref['reliable'] and ref['S2']>0,
                    S4=any(w[0]=='S4' for w in r['selected']),random=any(w[0]==n for w in r['selected']))
                sup.append(row)
                if row['exact_substitution']:examples.setdefault(n+'swap',row)
                if gain>0 and row['gap_any']:examples.setdefault(n+('success' if s>0 else 'failure'),row)
    tab('capacity_mechanism_validation.csv',cap);tab('supply_mechanism_validation.csv',sup);out('counterexamples.json',examples)
    stats={}
    for n in ['G1','L1','G2','L2']:
        z=[r for r in cap if r['group']==n]
        stats[n]=dict(total=len(z),codes=len({r['code'] for r in z}),**{j:sum(bool(r[j]) for r in z) for j in list('ABCDEF')+['early','late','window','earlier_admission','prior_served','idle_at_new_start','delayed_jobs','comparable']},
        **{j:sum(r[j]>0 for r in z) for j in ['advance','release','block','M','S']},unchanged_C=sum(r['complete']==0 for r in z),RM=sum(r['release']>0 and r['M']>0 for r in z),DM=sum(r['D'] and r['M']>0 for r in z))
    for n in ['L3','L4','S4','positive','backup']:
        z=[r for r in sup if (r['group']==n and r['random']) or (r['S4'] and (n=='S4' or n==('positive' if r['positive'] else 'backup')))]
        stats[n]=dict(total=len(z),**{j:sum(bool(r[j]) for r in z) for j in ['early','exact_substitution','substitute','gap_any','dom','positive']},**{j:sum(r[j]>0 for r in z) for j in ['advance','fixed','actual','S']},Mworse=sum(r['M']<0 for r in z),known=sum(r['early']!=None for r in z),gapS=sum(r['gap_any'] and r['S']>0 for r in z),localS=sum(r['actual']>0 and r['S']>0 for r in z),gain=avg(r['S'] for r in z))
    out('physical.json',stats)
    for n,z in stats.items(): print(n,z)
if __name__=='__main__':diagnose()
