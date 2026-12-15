"""Research-only ordering adapter for the unchanged formal release body."""
from time import perf_counter

from src.solution.decoder import StageBufferWIPScheduler

POLICIES = ('P0','P1','P2')


class BlockedScan:
    """Present a local order, but apply releases to the real blocked mapping."""

    def __init__(self, blocked, free_times, scheduler):
        self.blocked = blocked
        self.free_times = free_times
        self.scheduler = scheduler
        self.groups = {}
        self.waiting = {}
        self.original = []
        self.arbitration_seconds = 0.0
        self.seconds = 0.0

    def items(self):
        owner = self.scheduler
        start = perf_counter() if owner.audit else None
        items = []
        for machine, operation in self.blocked.items():
            if operation is None:
                continue
            buffer = operation.buffer_out
            if owner.audit == 'full':
                self.waiting.setdefault(buffer, []).append((operation.job, operation.op_idx))
            if buffer not in self.groups:
                physical = owner.buffers[buffer]
                self.groups[buffer] = [physical.capacity-len(physical.content), []]
            free, eligible = self.groups[buffer]
            if free:
                eligible.append(len(items))
                items.append((machine,operation))
        if owner.audit:
            self.original = items[:]
        for free, slots in self.groups.values():
            if len(slots) <= free or free <= 0 or owner.policy == 'P0':
                continue
            arbitration_start = perf_counter() if owner.audit else None
            candidates = [items[i] for i in slots]
            if owner.policy == 'P1':
                def priority(pair):
                    machine, op = pair
                    return self.free_times[machine], op.job, op.op_idx
            else:
                def priority(pair):
                    _, op = pair
                    return owner.os_rank[op.job, op.op_idx]
            # The remaining blocked items cannot be released in this sweep.
            winners = [min(candidates,key=priority)] if free==1 else sorted(candidates,key=priority)[:free]
            selected = {m for m,_ in winners}
            order = winners + [pair for pair in candidates if pair[0] not in selected]
            for i, pair in zip(slots,order):
                items[i] = pair
            if owner.audit:
                self.arbitration_seconds += perf_counter() - arbitration_start
        if owner.audit:
            self.seconds = perf_counter()-start
        return items

    def __setitem__(self, key, value):
        self.blocked[key] = value


class PolicyScheduler(StageBufferWIPScheduler):
    def __init__(self, operations, buffers, policy, audit=None):
        super().__init__(operations,buffers)
        if policy not in POLICIES:
            raise ValueError(policy)
        self.policy = policy
        self.audit = audit
        self.admissions = []
        self.simultaneous_waiting = []
        self.scan_seconds = 0.0
        self.arbitration_seconds = 0.0
        self.scans = 0

    def _validate_os(self, os_seq):
        rank = super()._validate_os(os_seq)
        self.os_rank = rank
        return rank

    def _release_blocked_if_possible(self, t, blocked, machine_free_at, schedule,
                                     buffer_trace, schedule_index=None, provenance=None,
                                     trigger_start_event_id=None, trigger_buffer_id=None):
        release = super()._release_blocked_if_possible
        if self.policy=='P0' and not self.audit:
            return release(t,blocked,machine_free_at,schedule,buffer_trace,schedule_index,
                           provenance,trigger_start_event_id,trigger_buffer_id)

        view = BlockedScan(blocked,machine_free_at,self)
        release(t,view,machine_free_at,schedule,buffer_trace,schedule_index,provenance,
                trigger_start_event_id,trigger_buffer_id)
        if not self.audit:
            return
        self.scan_seconds += view.seconds
        self.arbitration_seconds += view.arbitration_seconds
        self.scans += 1
        trigger = provenance.events.get(trigger_start_event_id) if provenance else None
        if view.waiting and len(view.waiting)>1:
            self.simultaneous_waiting.append(dict(time=t,buffers=view.waiting))
        for buffer,(free, indices) in view.groups.items():
            if not indices:
                continue
            candidates = []
            for i in indices:
                machine,member = view.original[i]
                complete = provenance.events[member.complete_event_id]
                won = blocked[machine] is None
                assert won or machine_free_at[machine]==complete.time
                candidates.append(dict(op=(member.job,member.op_idx),machine=machine,
                                       completed=complete.time,
                                       os_rank=self.os_rank[member.job,member.op_idx],won=won))
            assert sum(x['won'] for x in candidates)==min(free,len(indices))
            self.admissions.append(dict(time=t,buffer=buffer,free=free,
                                        trigger=(trigger.job,trigger.op_idx) if trigger and buffer==trigger_buffer_id else None,
                                        trigger_event_id=trigger_start_event_id if buffer==trigger_buffer_id else None,
                                        candidates=candidates,contested=len(indices)>free))
