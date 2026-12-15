"""Explicit cases using the same finite-capacity event model as the benchmark."""


def staged(values, assignments, prefixes, capacities):
    stages = len(assignments)
    pool = [set(step.values()) for step in assignments]
    jobs = {}
    for job, durations in values.items():
        jobs[job] = [dict(machines={m:p for m in sorted(pool[i])},
                          buffer_in=f'Q{i-1}' if i else None,
                          buffer_out=f'Q{i}' if i+1<stages else None)
                     for i,p in enumerate(durations)]
    ms = {(job,i):step[job] for i,step in enumerate(assignments) for job in values}
    os = [(job,i) for i,prefix in enumerate(prefixes) for job in prefix]
    return dict(operations=jobs,buffers={f'Q{i}':dict(capacity=c) for i,c in enumerate(capacities)},
                OS=os,MS=[(*key,m) for key,m in sorted(ms.items())])


def cases():
    durations = dict(A=(1,10),B=(2,1),H=(3,1),G=(3,1),C=(5,1),D=(4,1),E=(6,1))
    up = dict(A='U01',B='U02',C='U03',D='U04',E='U05',H='U07',G='U08')
    down = dict.fromkeys(durations,'V0')
    yield 'different_arrivals',staged(durations,[up,down],['EDCABHG','BEDCHGA'],[3])
    tied = dict(durations,C=(4,1),D=(4,1),E=(4,1))
    yield 'fifo_tie',staged(tied,[dict(up,D='U00'),down],['EDCABHG','BEDCHGA'],[3])
    unblocked = dict(durations,A=(1,9),E=(1,9))
    routes = dict.fromkeys(unblocked,'V0')
    routes.update(E='V1',H='V1',C='V1',G='V1')
    yield 'same_tick',staged(unblocked,[up,routes],['DCAEBHG','BCHDGAE'],[3])
    values = dict.fromkeys('ABCDEFGH',(1,1,20))
    mapping = [dict.fromkeys(values,'U'),{j:'M0' if k%2==0 else 'M1' for k,j in enumerate(values)},
               dict.fromkeys(values,'V')]
    yield 'independent_buffers',staged(values,mapping,['ABCDEFGH']*3,[1,1])
    one = {k:v for k,v in durations.items() if k not in 'DE'}
    yield 'single_waiter',staged(one,[{j:up[j] for j in one},{j:down[j] for j in one}],['CABHG','BCHGA'],[3])
