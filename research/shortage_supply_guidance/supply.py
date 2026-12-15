"""Parent-only supply estimates and deterministic checks. No child decoder."""
from bisect import bisect_right
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter as now
import csv
import hashlib
import json
import sys

HERE = Path(__file__).resolve().parent
B = HERE.parent / "wip_decision_controllability_stage_b"
C = HERE.parent / "wip_decision_structure_stage_c"
D = HERE.parent / "event_graph_audit_stage_d"
sys.path.insert(0, str(C))
from structure import Parent, read, area, portions
from stage_b import resolve
from policy_decoder import PolicyScheduler

BUDGETS = (1, 3, 5, 10)
SEEDS = list(range(26121401, 26121407))


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def digest(value):
    return hashlib.sha256(compact(value).encode()).hexdigest()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(name, obj):
    (HERE / name).write_text(compact(obj) + "\n")


def table(name, rows, fields=()):
    names = list(dict.fromkeys(list(fields) + [k for row in rows for k in row]))
    with (HERE / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=names)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: compact(v) if isinstance(v, (dict, list, tuple)) else v for k, v in row.items()})


def parent(pid):
    return Parent(read(B / "records" / (pid + "_P1.json.gz")))


def encode(p, edit):
    order, ms = resolve(p.order, p.ms, edit)
    p.enc.validate_os(order)
    if edit[0] == "MS":
        _, j, i, machine = edit
        assert machine in p.ops[j][i]["machines"] and machine != p.ms[j, i]
    return digest([order, [ms[k] for k in p.enc.ms_index_order]])


def intervals(changes):
    events = Counter()
    for old, new in changes:
        events[old] -= 1
        events[new] += 1
    times = sorted(t for t in events if events[t])
    result, delta = [], 0
    for a, b in zip(times, times[1:]):
        delta += events[a]
        if delta:
            result.append((a, b, delta))
    return result


def phi(segments, threshold, shifts, window=None):
    gain = 0
    for a, b, delta in shifts:
        if window:
            a, b = max(a, window[0]), min(b, window[1])
        if b <= a:
            continue
        start = max(0, bisect_right(segments, (a, float("inf"))) - 1)
        for i in range(start, len(segments)):
            x, y, w = segments[i]
            if x >= b:
                break
            overlap = max(0, min(y, b) - max(x, a))
            gain += overlap * (max(0, threshold-w) - max(0, threshold-w-delta))
    return gain


def rotate(segment, dispatch):
    result = []
    end = dispatch
    for op, ready, duration, delay in [segment[-1]] + segment[:-1]:
        s = max(ready, end)
        end = s + duration + delay
        result.append((op, s, s + duration, end))
    return result


def earliest(slots, ready, duration, delay, old_release):
    for lo, hi in slots:
        start = max(lo, ready)
        release = start + duration + delay
        if release >= old_release:
            break
        if hi is None or release <= hi:
            return start, start + duration, release, (lo, hi)
    return None


def check_inventory(log, edits, capacity, initial):
    # Edited keys are (action, job). Preserve existing micro-order for untouched events.
    if not edits:
        return []
    issues = set()
    events = []
    by_time = defaultdict(list)
    for event in log:
        action, job, t = event["action"], event["job"], event["time"]
        if action == "init":
            continue
        new = edits.get((action, job), t)
        moved = new != t
        position = (-1 if action == "put" else float("inf")) if moved else event["event_id"]
        by_time[new].append((action, job, moved))
        events.append((new, position, action, job))
    stock = set(initial or ())
    for t, position, action, job in sorted(events):
        group = by_time[t]
        if len(group) > 1 and any(x[2] for x in group) and len({x[0] for x in group}) > 1:
            if position == min(e[1] for e in events if e[0] == t):
                if len(stock) + sum(x[0] == "put" for x in group) > capacity or any(
                        x[0] == "take" and x[1] not in stock for x in group):
                    issues.add("same_tick_order")
        if action == "take":
            if job not in stock:
                issues.add("take_before_own_put")
            else:
                stock.remove(job)
        else:
            if job in stock:
                issues.add("duplicate_item")
            if len(stock) >= capacity:
                issues.add("capacity")
            stock.add(job)
    return sorted(issues)


def first_choice(order, eligible):
    return next(x for x in order if x in eligible)


def overlap(end, boundary):
    return boundary is not None and end > boundary


class Local:
    def __init__(self, p):
        self.p = p
        self.slots = {}
        self.queues = defaultdict(list)
        for machine in {m for seq in p.ops.values() for spec in seq for m in spec["machines"]}:
            last, free = 0, []
            for op in p.devices[machine]:
                _, s, c, r = p.rows[op]
                assert last <= s <= c <= r
                if s > last:
                    free.append((last, s))
                last = r
            free.append((last, None))
            self.slots[machine] = free
        for op in p.unblock:
            self.queues[self.spec(op)["buffer_out"]].append(p.rows[op][2:])
        for b in p.gaps:
            p.gaps[b] = [tuple(x) for x in p.gaps[b]]

    def spec(self, op):
        return self.p.ops[op[0]][op[1]]

    def ready(self, op):
        j, i = op
        return self.p.rows[j, i-1][3] if i else 0

    def proposed(self, row, u, edit, issues):
        p = self.p
        m, s, c, r = p.rows[u]
        if edit[0] == "MS":
            dest = edit[3]
            duration = self.spec(u)["machines"][dest]
            row.update(machine_new=dest, processing_new=duration)
            slot = earliest(self.slots[dest], self.ready(u), duration, r-c, r)
            if slot is None:
                issues.add("no_earlier_slot")
                return []
            row["slot"] = slot[3]
            return [(u, *slot[:3])]
        a = p.previous[u]
        role = p.roles[a]
        order, _ = resolve(p.order, p.ms, edit)
        pool = [tuple(x[0]) for x in role["eligible"]]
        assert u in pool and a == pool[0] and p.ms[a] == m
        winner = first_choice(order, set(pool))
        row.update(original_winner=a, dispatch=role["time"], eligible=pool,
                   dispatch_event=role["start_id"], frozen_winner=winner, machine_new=m, processing_new=c-s)
        if winner != u:
            issues.add("third_party")
            return []
        seq = p.devices[m]
        segment = seq[seq.index(a):seq.index(u)+1]
        rows = []
        for op in segment:
            _, start, end, release = p.rows[op]
            rows.append((op, self.ready(op), end-start, release-end))
        out = rotate(rows, role["time"])
        if out[0][1] != role["time"]:
            issues.add("not_ready")
        following = p.following.get(u)
        if following and overlap(out[-1][3], p.rows[following][1]):
            issues.add("next_overlap")
        if a in p.previous and p.rows[p.previous[a]][3] > out[0][1]:
            issues.add("previous_overlap")
        return out

    def analyze(self, u, edit, times):
        p = self.p
        m, s, c, r = p.rows[u]
        b = self.spec(u)["buffer_out"]
        row = dict(parent=p.id, instance=p.instance, kind=edit[0], edit=edit, target=u, buffer=b,
                   machine=m, processing=c-s, ready=self.ready(u), old=[s,c,r], S2=None, S3=None,
                   advance=None, new=None, single_conflicts=[], shifts=[], operations=[])
        issues = set()
        t0 = now()
        segment = self.proposed(row, u, edit, issues)
        times["projection"] += now() - t0
        if segment:
            t0 = now()
            changes = defaultdict(dict)
            supplies = []
            for op, start, end, release in segment:
                spec = self.spec(op)
                old = p.rows[op][1:]
                row["operations"].append(dict(op=op, old=old, new=[start,end,release],
                                              ready=self.ready(op), output=spec["buffer_out"]))
                if start < self.ready(op):
                    issues.add("not_ready")
                if old[0] != start and spec["buffer_in"]:
                    changes[spec["buffer_in"]]["take",op[0]] = start
                if old[2] != release and spec["buffer_out"]:
                    changes[spec["buffer_out"]]["put",op[0]] = release
                    if op in p.unblock:
                        issues.add("fifo_release")
                if spec["buffer_out"] == b:
                    supplies.append((old[2], release))
            row["new"] = segment[0][1:]
            row["advance"] = r - row["new"][2]
            for buf, edits in changes.items():
                prefix = "output_" if buf == b else "input_"
                cfg = p.cfg[buf]
                errors = check_inventory(p.logs[buf], edits, cfg["capacity"], cfg.get("init_content"))
                issues.update(prefix + x for x in errors)
                for event in p.logs[buf]:
                    k = event["action"], event["job"]
                    if k in edits:
                        lo, hi = sorted((event["time"], edits[k]))
                        if any(lo <= y and hi >= x for x,y in self.queues[buf]):
                            issues.add(prefix + "fifo_overlap")
            times["constraints"] += now()-t0
            t0 = now()
            target_change = intervals([(r, row["new"][2])])
            row["S2"] = phi(p.gaps[b], p.low[b], target_change)
            if edit[0] == "OS":
                row["single_conflicts"] = check_inventory(p.logs[b], {("put",u[0]):row["new"][2]},
                                                            p.cfg[b]["capacity"], p.cfg[b].get("init_content"))
            times["single"] += now()-t0
            t0 = now()
            row["shifts"] = intervals(supplies)
            row["S3"] = phi(p.gaps[b], p.low[b], row["shifts"])
            if edit[0] == "MS":
                assert row["S2"] == row["S3"]
            times["net"] += now()-t0
        row.update(reliable=not issues, reasons=sorted(issues))
        return row


def tests():
    records = []
    for durations, expected in [([20,20],0), ([30,10],20), ([10,30],-20), ([8,12,20,5],25)]:
        seq = [(i,0,p,0) for i,p in enumerate(durations)]
        original = [sum(durations[:i+1]) for i in range(len(seq))]
        new = {i:r for i,s,c,r in rotate(seq,0)}
        shifts = intervals([(r,new[i]) for i,r in enumerate(original)])
        segments = [(a,b,i) for i,(a,b) in enumerate(zip([0]+original,original))]
        net = phi(segments, 5, shifts)
        single = phi(segments, 5, intervals([(original[-1],new[len(seq)-1])]))
        assert net == expected and single == sum(durations[:-1]), (net,expected)
        records.append(dict(durations=durations, shifts=shifts, S2=single, S3=net))
    changes = intervals([(6,2),(12,19)])
    levels = [(0,6,0),(6,9,1),(9,12,0),(12,19,1)]
    assert phi(levels,1,changes,(0,6)) == 4 and phi(levels,1,changes) == -3
    records.append(dict(target=4, later=-7, net=-3))
    assert earliest([(40,None)],0,5,0,30) is None
    assert earliest([(0,25)],0,20,3,30) == (0,20,23,(0,25))
    records.extend([dict(shorter_busy=True),dict(longer_earlier=True)])
    log = [dict(action=a, job=j, time=t, event_id=i) for i,(a,j,t) in enumerate(
        [("put","A",1),("take","A",5),("put","B",8),("take","B",9)])]
    conflicts = [check_inventory(log,{("put","B"):t},1,[]) for t in (3,10,5)]
    assert "capacity" in conflicts[0] and "take_before_own_put" in conflicts[1]
    assert "same_tick_order" in conflicts[2]
    assert overlap(13,12) and not overlap(12,12)
    assert first_choice(["C","B","A"], {"A","B","C"})=="C"
    records.append(dict(conflicts=conflicts, next_overlap=True, third_party="C"))
    save("mechanism_tests.json", dict(passed=True, cases=records))


if __name__ == "__main__":
    tests()
