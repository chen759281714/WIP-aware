"""Independent event accounting on a fixed schedule."""
from collections import Counter, defaultdict

DENOMINATORS = (4, 3, 2)
STATE_NAMES = ("processing", "blocking", "supply", "ready_idle", "no_demand", "unknown")


def thresholds(capacity):
    return tuple(max(1, (capacity + divisor - 1) // divisor) for divisor in DENOMINATORS)


def event_area(operations, buffers, trace, makespan):
    """Return all threshold scores on the same event sequence."""
    earliest = defaultdict(list)
    for job_ops in operations.values():
        prefix = 0
        for op in job_ops:
            prefix += min(map(int, op["machines"].values()))
            if op.get("buffer_out") is not None:
                earliest[op["buffer_out"]].append(prefix)

    result = {}
    for buffer_id, definition in buffers.items():
        levels = thresholds(definition["capacity"])
        assert int(definition.get("low_wip", levels[1])) == levels[1]
        events = sorted(trace[buffer_id], key=lambda event: event[0])
        first = 0 if definition.get("init_content") else min(earliest[buffer_id])
        takes = [t for t, _, action, _ in events if action == "take"]
        puts = [t for t, _, action, _ in events if action == "put"]
        end = min(makespan, max(takes, default=first))
        changes = {0: len(set(definition.get("init_content") or []))}
        changes.update((t, level) for t, level, _, _ in events)
        occupancy = sorted(changes.items())
        areas = [0, 0, 0]
        for (left, level), (right, _) in zip(occupancy, occupancy[1:] + [(makespan, 0)]):
            duration = max(0, min(right, end) - max(left, first))
            for index, low in enumerate(levels):
                areas[index] += max(0, low - level) * duration
        result[buffer_id] = dict(capacity=definition["capacity"], thresholds=levels,
                                 area=areas, start=first, end=end, puts=puts, takes=takes)
    return result


def machine_states(operations, buffers, schedule, trace, makespan):
    """Sweep half-open intervals. Ready work on another assignment marks ambiguity."""
    records = {(r["job"], r["op"]): r for r in schedule}
    machines = sorted({m for ops in operations.values() for op in ops for m in op["machines"]})
    arrivals = defaultdict(list)
    for bid, events in trace.items():
        for job in set(buffers[bid].get("init_content") or []):
            arrivals[bid, job].append(0)
        for time, _, action, job in events:
            if action == "put":
                arrivals[bid, job].append(time)

    changes = {m: defaultdict(Counter) for m in machines}

    def interval(machine, kind, start, end):
        if start < end:
            changes[machine][start][kind] += 1
            changes[machine][end][kind] -= 1

    for (job, index), record in records.items():
        op = operations[job][index]
        machine, start = record["machine"], record["start"]
        predecessor = records[job, index - 1]["release"] if index else 0
        bid = op.get("buffer_in")
        ready = predecessor
        if bid is not None:
            candidates = [t for t in arrivals[bid, job] if predecessor <= t <= start]
            ready = max(candidates, default=None)
        if ready is None or ready > start:
            interval(machine, "unresolved", 0, start)
        else:
            interval(machine, "waiting_upstream", 0, ready)
            interval(machine, "ready", ready, start)
            for alternative in op["machines"]:
                if alternative != machine:
                    interval(alternative, "other_assignment", ready, start)
        interval(machine, "processing", start, record["end"])
        interval(machine, "blocking", record["end"], record["release"])

    totals = Counter(dict.fromkeys(STATE_NAMES, 0))
    traces = {}
    episodes = 0
    supply_after_first = 0
    first_start = {m: makespan for m in machines}
    for r in schedule:
        first_start[r["machine"]] = min(first_start[r["machine"]], r["start"])
    for machine, events in changes.items():
        points = sorted({0, makespan, *events})
        active = Counter()
        segments = []
        for left, right in zip(points, points[1:]):
            active.update(events[left])
            assert all(value >= 0 for value in active.values())
            assert active["processing"] + active["blocking"] <= 1
            if active["processing"]:
                state = "processing"
            elif active["blocking"]:
                state = "blocking"
            elif active["ready"]:
                state = "ready_idle"
            elif active["unresolved"] or (active["waiting_upstream"] and active["other_assignment"]):
                state = "unknown"
            elif active["waiting_upstream"]:
                state = "supply"
            else:
                state = "no_demand"
            totals[state] += right - left
            if state == "supply":
                supply_after_first += max(0, right - max(left, first_start[machine]))
            if segments and segments[-1][2] == state:
                segments[-1] = (segments[-1][0], right, state)
            else:
                segments.append((left, right, state))
                episodes += int(state == "supply")
        traces[machine] = segments

    window = len(machines) * makespan
    assert sum(totals.values()) == window
    return dict(totals, supply_events=episodes, supply_after_first=supply_after_first,
                utilization=totals["processing"] / window if window else 0), traces
