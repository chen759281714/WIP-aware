"""Build an ordered state projection and audit the frozen weighted event graph."""
from collections import Counter, defaultdict
from dataclasses import dataclass

START, COMPLETE, RELEASE = "start", "complete", "release"


def operation(event):
    return event["job"], event["op_idx"]


def index_events(nodes):
    result = defaultdict(dict)
    for node in sorted(nodes.values(), key=lambda n: n["event_id"]):
        result[operation(node)][node["kind"]] = node["event_id"]
    assert all(set(ids) == {START, COMPLETE, RELEASE} for ids in result.values())
    return dict(result)


@dataclass
class Projection:
    roles: dict
    logs: dict
    admissions: dict
    triggers: dict


def project(fixture, nodes):
    """Infer observed state from node attributes, without loading any state trace."""
    ops, cfg = fixture["operations"], fixture["buffers"]
    rank = {tuple(op): i for i, op in enumerate(fixture["OS"])}
    machines = {(job, i): m for job, i, m in fixture["MS"]}
    event_ids = index_events(nodes)
    roles = {}
    stock = {b: set(spec.get("init_content") or ()) for b, spec in cfg.items()}
    busy, completed = {}, set()
    next_step = dict.fromkeys(ops, 0)
    admissions, triggers = {}, {}
    current_take = None
    logs = defaultdict(list)

    def buffer_event(index, t, b, action, job, before, cause):
        assert index not in nodes
        logs[b].append(dict(event_id=index, time=t, buffer_id=b, action=action, job=job,
                            level_before=before, level_after=len(stock[b]), cause_event_id=cause))

    for index, (b, content) in enumerate(stock.items(), 1):
        buffer_event(index, 0, b, "init", None, len(content), None)

    for index, event in sorted(nodes.items()):
        job, i = op = operation(event)
        kind, t, m = event["kind"], event["time"], event["machine"]
        spec = ops[job][i]
        assert machines[op] == m
        if kind == START:
            current_take = None
            feasible = []
            for j, step in next_step.items():
                if step == len(ops[j]):
                    continue
                candidate = j, step
                machine = machines[candidate]
                b = ops[j][step].get("buffer_in")
                if machine not in busy and (b is None or j in stock[b]):
                    feasible.append([list(candidate), machine, b, rank[candidate], True, True])
            feasible.sort(key=lambda x: x[3])
            assert feasible[0][0] == list(op)
            b = spec.get("buffer_in")
            roles[op] = dict(time=t, chosen=list(op), start_id=index, machine=m, buffer=b,
                             eligible=feasible, inventory={k: sorted(v) for k, v in stock.items()},
                             occupied=set(busy.values()))
            next_step[job] += 1
            assert m not in busy
            busy[m] = op
            if b is None:
                continue
            before = len(stock[b])
            stock[b].remove(job)
            buffer_event(index + 1, t, b, "take", job, before, index)
            current_take = b, op
            free = cfg[b]["capacity"] - len(stock[b])
            waiting = [dict(op=list(u), machine=mid, completed=nodes[event_ids[u][COMPLETE]]["time"],
                            os_rank=rank[u], won=False)
                       for mid, u in sorted(busy.items()) if u in completed
                       and ops[u[0]][u[1]].get("buffer_out") == b]
            if waiting:
                admissions[current_take] = dict(time=t, buffer=b, free=free, trigger=list(op),
                                                trigger_event_id=index, candidates=waiting,
                                                contested=len(waiting) > free)
        elif kind == COMPLETE:
            current_take = None
            assert busy[m] == op
            completed.add(op)
        else:
            b = spec.get("buffer_out")
            assert busy.pop(m) == op and op in completed
            completed.remove(op)
            if b is None:
                continue
            if current_take and current_take[0] == b:
                adm = admissions[current_take]
                entry = next(x for x in adm["candidates"] if x["op"] == list(op))
                entry["won"] = True
                triggers[op] = current_take[1]
            before = len(stock[b])
            assert job not in stock[b] and before < cfg[b]["capacity"]
            stock[b].add(job)
            buffer_event(index + 1, t, b, "put", job, before, index)

    for adm in admissions.values():
        by_fifo = sorted(adm["candidates"], key=lambda x: (x["completed"], x["op"]))
        assert {tuple(x["op"]) for x in by_fifo[:adm["free"]]} == {
            tuple(x["op"]) for x in by_fifo if x["won"]}
    assert not busy and not completed
    return Projection(roles, dict(logs), admissions, triggers)


def edge_key(edge):
    return edge["src_event_id"], edge["dst_event_id"], edge["kind"]


def audit_graph(nodes, raw_edges, fixture):
    ids = index_events(nodes)
    weighted = {}
    added = Counter()
    raw_machine = set()
    times = {i: e["time"] for i, e in nodes.items()}
    added_examples = {}
    for edge in raw_edges:
        u, v, kind = edge_key(edge)
        op = operation(nodes[u])
        w = fixture["operations"][op[0]][op[1]]["machines"][nodes[u]["machine"]] if kind == "processing" else 0
        assert u < v and times[v] >= times[u] + w
        assert (u, v, kind) not in weighted
        weighted[u, v, kind] = w
        if kind == "machine":
            raw_machine.add((operation(nodes[u]), operation(nodes[v])))

    full = dict(weighted)

    def supply_edge(u, v, kind):
        assert u < v and times[u] <= times[v]
        if (u, v, kind) not in full:
            assert times[u] < times[v], (u, v, kind)
            full[u, v, kind] = 0
            added[kind] += 1
            added_examples.setdefault(kind, dict(source=nodes[u], destination=nodes[v], gap=times[v]-times[u]))

    last_release, item_release = {}, {}
    for i, event in sorted(nodes.items()):
        op = operation(event)
        machine = event["machine"]
        spec = fixture["operations"][op[0]][op[1]]
        if event["kind"] == RELEASE:
            last_release[machine] = i
            b = spec.get("buffer_out")
            if b is not None:
                item_release[b, op[0]] = i
        elif event["kind"] == START:
            if machine in last_release:
                supply_edge(last_release[machine], i, "machine")
            b = spec.get("buffer_in")
            put = item_release.pop((b, op[0]), None)
            if put is not None:
                supply_edge(put, i, "wip")

    makespan = max(times.values())
    roots = {i for i, e in nodes.items() if e["kind"] == RELEASE and e["time"] == makespan}

    def analyze(edges):
        incoming, outgoing = defaultdict(list), defaultdict(list)
        for (u, v, k), w in edges.items():
            incoming[v].append((u, k, w))
            outgoing[u].append((v, w))

        def backtrace(tight_only):
            reached = set(roots)
            pending = sorted(roots)
            found = set()
            for v in pending:
                for u, k, w in incoming[v]:
                    if tight_only and times[u] + w != times[v]:
                        continue
                    found.add((u, v, k))
                    if u not in reached:
                        reached.add(u)
                        pending.append(u)
            return reached, found

        longest, tail = {}, {}
        for v in sorted(nodes):
            longest[v] = max((longest[u]+w for u, _, w in incoming[v]), default=0)
        for u in sorted(nodes, reverse=True):
            tail[u] = max((tail[v]+w for v, w in outgoing[u]), default=0)
        assert longest == times
        g0n, g0e = backtrace(False)
        g1n, g1e = backtrace(True)
        slack = {u: makespan-longest[u]-tail[u] for u in nodes}
        assert all(x >= 0 for x in slack.values())
        assert g1n == {u for u, s in slack.items() if s == 0}
        return g0n, g0e, g1n, g1e, slack

    g0n, g0e, g1n, g1e, slack = analyze(weighted)
    more_g0n, more_g0e, more_g1n, more_g1e, more_slack = analyze(full)
    assert g1n == more_g1n and g1e == more_g1e
    assert all(more_slack[i] <= slack[i] for i in nodes)
    tight = {e for e, w in weighted.items() if times[e[0]] + w == times[e[1]]}
    untargeted_tight = min(tight-g1e, default=None)
    summary = dict(nodes=len(nodes), roots=sorted(roots), base_edges=dict(Counter(e[2] for e in weighted)),
                   tight_edges=dict(Counter(e[2] for e in tight)), G0_nodes=len(g0n),
                   G0_edges=len(g0e), G1_nodes=len(g1n), G1_edges=len(g1e),
                   tight_outside_G1=len(tight-g1e), extra_nontight_edges=dict(added),
                   expanded_G0_nodes=len(more_g0n), expanded_G0_edges=len(more_g0e),
                   positive_slack_decreased=sum(more_slack[i] < slack[i] for i in nodes),
                   new_G1_nodes=0, new_G1_edges=0, nonmonotone_edges=0,
                   earliest_time_mismatches=0)
    witnesses = {"non_tight_relations": added_examples, "tight_outside_G1": None}
    if untargeted_tight:
        u, v, kind = untargeted_tight
        witnesses["tight_outside_G1"] = dict(kind=kind, source=nodes[u], destination=nodes[v])
    return summary, ids, g0n, g1n, slack, raw_machine, witnesses
