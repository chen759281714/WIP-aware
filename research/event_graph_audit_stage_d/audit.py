"""Reproduce candidate coverage from frozen P1 parents without decoding any schedule."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys

from views import audit_graph, edge_key, index_events, operation, project

HERE = Path(__file__).resolve().parent
B = HERE.parent / "wip_decision_controllability_stage_b"
C = HERE.parent / "wip_decision_structure_stage_c"
A = HERE.parent / "buffer_arbitration_stage_a"
sys.path.insert(0, str(C))
from structure import Parent, blocking, portions, read, shortage
from stage_b import moves, resolve
from src.algorithms.wip_graph_dual_population import Individual, WIPGraphDualPopulation
from src.solution.decoder import StageBufferWIPScheduler
from src.solution.encoder import Encoder

DIRECTIONS = {"advance_loser": "1", "delay_winner": "2"}
LABELS = ("I-1", "I-2", "II-1", "II-2", "III-1", "III-2", "IV-1", "IV-2")
VIEWS = ("V0", "V1", "V2")


def as_id(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(name, obj, *, pretty=True):
    path = HERE / name
    with path.open("w", encoding="utf8") as handle:
        if name == "candidate_reference.json":
            handle.write('{"parents":[\n')
            for i, parent in enumerate(obj["parents"]):
                if i:
                    handle.write(",\n")
                handle.write(as_id(parent))
            handle.write("\n]}\n")
        else:
            json.dump(obj, handle, ensure_ascii=False, indent=2 if pretty else None)
            handle.write("\n")


class StateView(Parent):
    """Adapter for Stage C rules. No weighted graph computation takes place here."""

    def __init__(self, record, nodes, roles, logs, admissions, triggers, critical):
        self.id, self.instance, self.region = (record[k] for k in ("id", "instance", "region"))
        f = record["fixture"]
        self.order = list(map(tuple, f["OS"]))
        self.ms = {(j, i): m for j, i, m in f["MS"]}
        self.ops, self.cfg = f["operations"], f["buffers"]
        self.events, self.eid = nodes, {}
        self.rows, self.devices = {}, defaultdict(list)
        self.previous, self.following = {}, {}
        self.roles, self.logs, self.admissions, self.unblock = roles, logs, admissions, triggers
        self.critical = critical
        for op, ids in index_events(nodes).items():
            for kind, e in ids.items():
                self.eid[op, kind] = e
            machine = nodes[ids["start"]]["machine"]
            self.rows[op] = [machine, *(nodes[ids[k]]["time"] for k in ("start", "complete", "release"))]
            self.devices[machine].append(op)
        for seq in self.devices.values():
            self.previous.update({v: u for u, v in zip(seq, seq[1:])})
            self.following.update({u: v for u, v in zip(seq, seq[1:])})
        self.inventory, self.buf_ids = {}, {}
        self.takes = {}
        self.window, self.low, self.gaps = {}, {}, {}
        schedule = [dict(job=j, op=i, machine=m, start=s, end=c, release=r,
                         buffer_in=self.ops[j][i]["buffer_in"], buffer_out=self.ops[j][i]["buffer_out"])
                    for (j, i), (m, s, c, r) in self.rows.items()]
        traces = {b: [(e["time"], e["level_after"], e["action"], e["job"]) for e in log]
                  for b, log in logs.items()}
        makespan = max(row[3] for row in self.rows.values())
        self.production_stats = StageBufferWIPScheduler(self.ops, self.cfg).analyze(schedule, traces, makespan)["shortage"]
        s = self.production_stats
        self.point = [makespan, s["total_shortage_area"]]
        for b, log in logs.items():
            occupants = set(self.cfg[b].get("init_content") or [])
            states = []
            for e in log:
                if e["action"] == "put":
                    assert e["job"] not in occupants
                    occupants.add(e["job"])
                elif e["action"] == "take":
                    occupants.remove(e["job"])
                    self.takes[self.take_event(e)] = e
                assert len(occupants) == e["level_after"] <= self.cfg[b]["capacity"]
                states.append(frozenset(occupants))
            self.inventory[b] = states
            self.buf_ids[b] = [e["event_id"] for e in log]
            self.window[b] = s["per_buffer_active_start"][b], s["per_buffer_active_end"][b]
            self.low[b] = s["per_buffer_low_wip"][b]
            self.gaps[b] = portions(traces[b], *self.window[b])
        self.helper = WIPGraphDualPopulation(self.ops, self.cfg, variant="HLNS_FULL", N=1, N_A=2, FE_max=2, seed=0)
        self.ind = Individual(self.order, self.ms)
        self.ranks = {op: i for i, op in enumerate(self.order)}
        self.enc = Encoder(self.ops)
        self.edits = {}
        assert self.helper.n_evaluations == 0

    def info(self, op):
        m, s, c, r = self.rows[op]
        ids = {kind: self.eid[op, kind] for kind in ("start", "complete", "release")}
        return dict(op=op, machine=m, start=s, complete=c, release=r, event_ids=ids,
                    strict=self.critical is None or ids["release"] in self.critical)

    def os_directions(self, u, v):
        if (u, v) not in self.edits:
            self.edits[u, v], _ = moves({"method": "observed", "os_pair": (u, v)}, self.helper,
                                         self.ind, self.ranks, self.enc)
        return self.edits[u, v]

    def os_moves(self, u, v):
        return [edit for edit, _, _ in self.os_directions(u, v)]


def observed_state(trace, nodes):
    roles = {tuple(row["chosen"]): row for row in trace["roles"]}
    admissions = {(row["buffer"], tuple(row["trigger"])): row for row in trace["admissions"]}
    # Infer realized capacity trigger without using the unblocking arc or the archived arc-derived triggers.
    by_id = {e["event_id"]: e for e in trace["events"]}
    triggers = {tuple(c["op"]): trigger for (_, trigger), row in admissions.items()
                for c in row["candidates"] if c["won"]}
    assert by_id == nodes
    assert triggers == {tuple(a): tuple(b) for a, b in trace["triggers"]}
    return roles, trace["buffer_events"], admissions, triggers


def verify_projection(projection, observed, trace):
    roles, logs, admissions, triggers = observed
    assert projection.logs == logs
    assert projection.triggers == triggers
    assert projection.admissions == admissions
    assert projection.roles.keys() == roles.keys()
    for op, derived in projection.roles.items():
        archived = roles[op]
        for field in ("eligible", "machine", "buffer", "start_id", "time"):
            assert derived[field] == archived[field], (op, field)
        state = archived["state"]
        assert derived["inventory"] == state["inventory"]
        assert derived["occupied"] == {tuple(row[1]) for row in state["busy"]} | {
            (row[1], row[2]) for row in state["blocked"]}
        assert derived["alternatives"] == archived["alternatives"]
    return dict(dispatches=len(roles), buffer_events=sum(map(len, logs.values())),
                fifo_opportunities_with_waiters=len(admissions), dependencies=len(trace["edges"]))


def classify(role):
    groups = {"same_machine": [], "same_buffer_other_machine": [], "other": []}
    for op, machine, buffer, *_ in role["eligible"][1:]:
        dest = "same_machine" if machine == role["machine"] else (
            "same_buffer_other_machine" if buffer is not None and buffer == role["buffer"] else "other")
        groups[dest].append(op)
    return groups


def source_relation(view, c):
    path = c["path"]
    raw = path.get("links", {})
    u, v = None, tuple(path["op"])
    if "replaced_predecessor" in raw:
        u = tuple(raw["replaced_predecessor"])
    return u, v


def stage_c_identity(c):
    return as_id([c["family"], c["target"], c["path"]["op"], c["alternative"],
                  c["path"]["method"], c["path"]["links"]])


def switched_rank(rank, old, new):
    if rank == old:
        return new
    if old < rank <= new:
        return rank - 1
    if new <= rank < old:
        return rank + 1
    return rank


def operation_candidates(view):
    phenomena, options, codes = {}, {}, {}
    c_by_family = defaultdict(list)

    def phenomenon(kind, target, witness):
        k = kind, as_id(target)
        phenomena[k] = witness

    def candidate(label, target, selected, alternative, edit, meta):
        k = label, as_id(target), as_id(selected), as_id(alternative), edit
        options.setdefault(k, []).append(meta)
        if edit not in codes:
            os_seq, ms = resolve(view.order, view.ms, edit)
            view.enc.validate_os(os_seq)
            assert all(m in view.ops[j][i]["machines"] for (j, i), m in ms.items())
            codes[edit] = hashlib.sha256(as_id([os_seq, [ms[op] for op in view.enc.ms_index_order]]).encode()).hexdigest()
        return k

    for u, role in view.roles.items():
        for group, kind in (("same_machine", "I"), ("same_buffer_other_machine", "II")):
            for item in role["alternatives"][group]:
                v = tuple(item)
                phenomenon(kind, (u, v), dict(event=role["start_id"], time=role["time"],
                        winner=u, alternative=v, machine=role["machine"],
                        alternate_machine=view.ms[v], buffer=role["buffer"], input_buffers=[role["buffer"],
                        view.ops[v[0]][v[1]]["buffer_in"]], eligible_count=len(role["eligible"])))
                for edit, directions, span in view.os_directions(u, v):
                    old, new = edit[1:]
                    rank_v = switched_rank(view.ranks[v], old, new)
                    top = all(rank_v <= switched_rank(x[3], old, new) for x in role["eligible"])
                    for direction in directions:
                        candidate(f"{kind}-{DIRECTIONS[direction]}", (u, v), u, v, edit,
                                  dict(decision_event=role["start_id"], direction=direction, span=span,
                                       designated_wins_frozen_pool=top))

    def add(row):
        if row["family"] in ("C1", "C3_supply"):
            c_by_family[row["family"]].append(row)

    blocks, capacity = blocking(view, add)
    gaps, links, _ = shortage(view, add)
    for b, detail in zip(blocks, capacity):
        if b["strict"]:
            phenomenon("III", b["op"], dict(event=b["event_ids"]["release"], buffer=b["buffer"],
                       trigger=detail["actual_trigger"], category=b["category"],
                       complete=b["complete"], release=b["release"], opportunities=detail["opportunities"]))
    for g, detail in zip(gaps, links):
        phenomenon("IV", g["episode"], dict(buffer=g["buffer"], episode=[g["start"], g["end"]],
                   area=g["area"], threshold=g["threshold"],
                   suppliers=[dict(op=s["operation"]["op"], event=s["event"], role=s["role"])
                              for s in detail["supply"]]))
    for family, kind in (("C1", "III"), ("C3_supply", "IV")):
        for row in c_by_family[family]:
            edit, path = tuple(row["alternative"]), row["path"]
            u, v = source_relation(view, row)
            candidate(f"{kind}-{'1' if edit[0] == 'OS' else '2'}", row["target"], u, v, edit,
                      dict(method=path["method"], links=path["links"], mapped_op=v,
                           buffer=row["buffer"], original=row["original_decision"],
                           release=view.eid[v, "release"], decision_event=view.eid[u or v, "start"],
                           frozen_area=row.get("lens", {}).get("episode_area_reduction")))
    assert len(codes) == len(set(codes.values()))
    return phenomena, options, codes, c_by_family, blocks, capacity, gaps


def count_recovery(ref, actual, selector):
    a, b = {k for k in ref if selector(k)}, {k for k in actual if selector(k)}
    return dict(reference=len(a), recovered=len(a & b), missing=len(a-b), extra=len(b-a))


def add_totals(total, key, counts):
    total[key].update(counts)


def main():
    manifest = read(C / "frozen_manifest.json")
    assert sha(C / "decision_candidates.json") == manifest["candidate_sha256"]
    assert sha(C / "protocol.md") == manifest["protocol_sha256"]
    historical = defaultdict(lambda: defaultdict(list))
    rank_c = {}
    for row in read(C / "decision_candidates.json"):
        rank_c[row["id"]] = row
        if row["family"] in ("C1", "C3_supply"):
            historical[row["parent"]][row["family"]].append(row)
    stage_a = {r["fixture"]["id"]: r for r in read(A / "benchmark_raw.json.gz")}
    index_b = read(B / "decision_trace.json")
    records = sorted((B / "records").glob("WIPHFSP_*_P1.json.gz"))
    assert len(records) == len(stage_a) == 18
    stage2a = read(HERE.parent / "mgs_neighborhood_stage2a" / "parents.json")
    stage2_lookup = {f'{case["instance"]}_{region}': (case, case["draws"][i])
                     for case in stage2a for region, i in case["selected"].items()}
    assert len(stage2_lookup) == 18
    stage_c_blocks = list(csv.DictReader((C / "critical_blocking.csv").open()))
    stage_c_gaps = list(csv.DictReader((C / "shortage_intervals.csv").open()))
    snapshots_c = read(C / "capacity_opportunities.json")
    shortage_c = read(C / "shortage_dependencies.json")
    detail_index, gsummary, totals, graph_total = [], [], defaultdict(Counter), Counter()
    data_reference, witnesses = [], {}
    evidence = defaultdict(list)
    coverage_records = []
    false_cases, target_map = Counter(), Counter()
    recovery_path = HERE / "candidate_recovery.csv"
    with recovery_path.open("w", newline="", encoding="utf8") as out:
        writer = csv.writer(out)
        writer.writerow(["parent", "level", "kind", "target", "selected", "alternative", "edit", "encoding_sha256",
                         "V0", "V1", "V2", "reference", "reason", "evidence"])
        for path in records:
            record = read(path)
            pid, trace, fixture = record["id"], record["event_trace"], record["fixture"]
            assert record["policy"] == "P1" and record["cohort"] == "main"
            assert sha(path) == manifest["sources"][path.name]
            for name in ("OS", "MS", "buffers", "operations"):
                assert fixture[name] == stage_a[pid]["fixture"][name]
            case, draw = stage2_lookup[pid]
            inst = HERE.parents[1] / "data/final_benchmark/instances" / f'{case["instance"]}.json'
            assert sha(inst) == case["input_sha256"]
            assert draw["os"] == fixture["OS"]
            mapped = Encoder(fixture["operations"]).build_ms_map(draw["ms"])
            assert mapped == {(j, i): m for j, i, m in fixture["MS"]}
            a1 = stage_a[pid]["results"]["P1"]
            assert record["point"] == [a1["makespan"], a1["shortage"], a1["total_block"]]
            assert {e["event_id"]: e for e in a1["events"]} == {e["event_id"]: e for e in trace["events"]}
            assert {edge_key(e) for e in a1["edges"]} == {edge_key(e) for e in trace["edges"]}
            nodes = {e["event_id"]: e for e in trace["events"]}
            stats, ids, g0, g1, slack, direct_pairs, graph_witness = audit_graph(nodes, trace["edges"], fixture)
            gsummary.append(dict(parent=pid, **stats))
            for key_g, value in stats.items():
                if isinstance(value, int):
                    graph_total[key_g] += value
            graph_total["parents_with_tied_terminal"] += len(stats["roots"]) > 1
            for name, value in graph_witness.items():
                if value and name not in witnesses:
                    witnesses[name] = dict(parent=pid, **value)

            # Construct V0 before passing any B state to its adapter.
            derived = project(fixture, nodes)
            for d in derived.roles.values():
                d["alternatives"] = classify(d)
            p0 = StateView(record, nodes, derived.roles, derived.logs, derived.admissions, derived.triggers, g1)
            observed = observed_state(trace, nodes)
            detail_index.append(dict(parent=pid, source=path.name, sha256=sha(path),
                                     **verify_projection(derived, observed, trace)))
            p1 = StateView(record, nodes, *observed, g1)
            p2 = StateView(record, nodes, *observed, None)
            assert p0.point == p1.point == p2.point == record["point"][:2]
            all_results = [operation_candidates(p) for p in (p0, p1, p2)]
            refp, refc, refed, candidates_c, blocks, capacity, gaps = all_results[1]
            assert all_results[0][:3] == all_results[1][:3], pid
            for family, reference in historical[pid].items():
                assert Counter(map(stage_c_identity, candidates_c[family])) == Counter(map(stage_c_identity, reference))
            old_blocks = [x for x in stage_c_blocks if x["parent"] == pid]
            assert {(tuple(json.loads(x["op"])), int(x["release_slack"]), x["category"]) for x in old_blocks} == {
                (x["op"], slack[x["event_ids"]["release"]], x["category"]) for x in blocks}
            assert as_id(capacity) == as_id(snapshots_c[pid])
            assert len(gaps) == len(shortage_c[pid]["intervals"])
            assert {(x["episode"], int(x["area"])) for x in stage_c_gaps if x["parent"] == pid} == {
                (x["episode"], x["area"]) for x in gaps}

            psets, csets = [r[0] for r in all_results], [r[1] for r in all_results]
            for i, label in enumerate(VIEWS):
                for kind in ("I", "II", "III", "IV"):
                    stats_p = count_recovery(refp, psets[i], lambda k: k[0] == kind)
                    add_totals(totals, f"{label}/{kind}/phenomenon", stats_p)
                    coverage_records.append(dict(parent=pid, view=label, label=kind, level="phenomenon", **stats_p))
                for op_label in LABELS:
                    stats_c = count_recovery(refc, csets[i], lambda k: k[0] == op_label)
                    add_totals(totals, f"{label}/{op_label}/candidate", stats_c)
                    coverage_records.append(dict(parent=pid, view=label, label=op_label, level="candidate", **stats_c))
                add_totals(totals, f"{label}/encoding_unique", count_recovery(refed, all_results[i][2], lambda _: True))

            for k in sorted(set().union(*psets)):
                family, target = k
                witness = next(s[k] for s in psets if k in s)
                reason = "" if k in refp else "positive_block_outside_stage_c_strict_filter"
                writer.writerow([pid, "phenomenon", family, target, "", "", "", "",
                                 *(int(k in s) for s in psets), int(k in refp), reason, as_id(witness)])
            combined_edits = {e: digest for run in all_results for e, digest in run[2].items()}
            for k in sorted(set().union(*csets)):
                label, target, selected, alternative, edit = k
                witness = next(s[k] for s in csets if k in s)
                reason = "" if k in refc else "positive_block_outside_stage_c_strict_filter"
                writer.writerow([pid, "candidate", label, target, selected, alternative, as_id(edit),
                                 combined_edits[edit], *(int(k in s) for s in csets), int(k in refc), reason, as_id(witness)])

            per_edit = defaultdict(set)
            per_edit_sources = defaultdict(list)
            for (label, target, u, v, edit), occurrences in refc.items():
                per_edit[edit].add(label.split("-")[0])
                per_edit_sources[edit].append((label, target, u, v))
                event = occurrences[0]["decision_event"]
                target_map[label, "all"] += 1
                target_map[label, "decision_start_in_G0"] += event in g0
                target_map[label, "decision_start_in_G1"] += event in g1
                if label.startswith(("I-", "II-")):
                    target_map[label, "frozen_pool_third_party_precedes"] += not occurrences[0]["designated_wins_frozen_pool"]
                if label.startswith("IV"):
                    target_map[label, "supplier_release_in_G1"] += occurrences[0]["release"] in g1
            for edit, groups in per_edit.items():
                if len(groups) > 1:
                    target_map["encoding", "cross_phenomenon"] += 1
                    if not evidence["overlap"]:
                        evidence["overlap"].append(dict(parent=pid, edit=edit, groups=sorted(groups),
                                                       sources=per_edit_sources[edit]))
            for u, v in sorted(direct_pairs, key=lambda pair: p1.eid[pair[0], "start"]):
                eligible = v in {tuple(x[0]) for x in p1.roles[u]["eligible"]}
                edits = p1.os_directions(u, v)
                false_cases["tight_machine_pairs"] += 1
                false_cases["tight_machine_pairs_not_ready"] += not eligible
                false_cases["tight_machine_pairs_not_ready_with_legal_edit"] += not eligible and bool(edits)
                false_cases["invalid_as_same_dispatch_op_associations"] += sum(len(d) for _, d, _ in edits) if not eligible else 0
                if not eligible and edits and "adjacent_not_ready" not in witnesses:
                    witnesses["adjacent_not_ready"] = dict(parent=pid, winner=u, alternative=v,
                        machine=p1.ms[u], release=p1.rows[u][3], earlier_dispatch=p1.rows[u][1],
                        later_dispatch=p1.rows[v][1], winner_start=p1.eid[u, "start"],
                        joint_set=p1.roles[u]["eligible"], edits=edits)
            i_pairs = [json.loads(k[1]) for k in refp if k[0] == "I"]
            false_cases["true_same_machine_pairs_without_direct_arc"] += sum(
                tuple(map(tuple, pair)) not in direct_pairs for pair in i_pairs)
            false_cases["true_same_machine_pairs_same_input_buffer"] += sum(
                p1.roles[tuple(u)]["buffer"] is not None
                and p1.roles[tuple(u)]["buffer"] == p1.ops[v[0]][v[1]]["buffer_in"] for u, v in i_pairs)
            false_cases["legal_same_machine_associations_missing_from_machine_edge_heuristic"] += sum(
                (tuple(json.loads(k[2])), tuple(json.loads(k[3]))) not in direct_pairs for k in refc if k[0].startswith("I-"))
            for detail in capacity:
                if detail["strict"] and len(detail["opportunities"]) > 1 and "multiple_capacity_opportunities" not in witnesses:
                    witnesses["multiple_capacity_opportunities"] = dict(parent=pid, **detail)
            if "true_same_machine" not in witnesses and i_pairs:
                u, v = map(tuple, i_pairs[0])
                witnesses["true_same_machine"] = dict(parent=pid, **refp["I", as_id((u, v))],
                                                    edits=p1.os_directions(u, v))

            data_reference.append(dict(parent=pid, instance=record["instance"], region=record["region"],
                                       source=path.name, OS=fixture["OS"], MS=fixture["MS"],
                                       phenomena=[(k[0], json.loads(k[1]), w) for k, w in refp.items()],
                                       associations=[(k[0], *map(json.loads, k[1:4]), k[4], w) for k, w in refc.items()],
                                       encodings=[(e, digest) for e, digest in refed.items()]))
    attach_witnesses(witnesses, evidence, rank_c)
    write_json("candidate_reference.json", dict(parents=data_reference))
    write_json("counterexamples.json", witnesses)
    write_json("representation_summary.json", dict(parents=detail_index, graph_totals=graph_total,
        graph=gsummary, coverage=dict(totals), by_parent=coverage_records, direct_edge_baseline=false_cases,
        anchor_overlap={f"{k}/{v}": value for (k, v), value in sorted(target_map.items())},
        inputs=dict(B_index_format=index_b["format"], B_indexed_parents=len(index_b["parents"]),
                    C_candidate_sha256=manifest["candidate_sha256"], frozen_stage2a_parent_count=len(stage2_lookup)),
        new_parent_decodes=0, new_child_decodes=0))
    print(json.dumps(dict(graph=graph_total, coverage=totals, direct=false_cases), ensure_ascii=False))


def attach_witnesses(witnesses, evidence, rank_c):
    bpath = B / "records" / "WIPHFSP_S8_P4_B3_S_P1.json.gz"
    historical = read(bpath)
    same_tick = None
    for path in sorted((B / "records").glob("WIPHFSP_*_P1.json.gz")):
        rec = read(path)
        roles = {tuple(r["chosen"]): r for r in rec["event_trace"]["roles"]}
        for attempt in rec["attempts"]:
            p = attempt["plan"]
            if p["kind"] != "B1" or attempt["status"] != "S1" or not attempt["diff"]["order_only"]:
                continue
            u, v = map(tuple, p["os_pair"])
            if roles[u]["machine"] == roles[v]["machine"]:
                continue
            same_tick = dict(parent=rec["id"], plan=attempt, role=roles[u])
            break
        if same_tick:
            break
    if same_tick is None:
        for path in sorted((B / "records").glob("WIPHFSP_*_P1.json.gz")):
            rec = read(path)
            roles = {tuple(r["chosen"]): r for r in rec["event_trace"]["roles"]}
            for attempt in rec["attempts"]:
                p = attempt["plan"]
                if p["kind"] != "B1" or attempt["status"] != "S1" or attempt["diff"]["changed_ops"] != 0:
                    continue
                u, v = map(tuple, p["os_pair"])
                if roles[u]["machine"] != roles[v]["machine"]:
                    same_tick = dict(parent=rec["id"], plan=attempt, role=roles[u])
                    break
            if same_tick:
                break
    assert same_tick is not None
    witnesses["cross_machine_order_only"] = same_tick
    lab = read(A / "cases.json")["same_tick"]["results"]
    witnesses["same_tick_capacity_cascade"] = {policy: dict(
        buffer_at_10=[e for e in r["state_events"]["Q0"] if e["time"] == 10],
        dispatch_at_10=[e for e in r["events"] if e["kind"] == "start" and e["time"] == 10],
        admissions_at_10=[e for e in r["admissions"] if e["time"] == 10])
        for policy, r in lab.items()}
    verified = {r["candidate"]: r for r in csv.DictReader((C / "mechanism_validation.csv").open())}
    for name, number in (("MS_earlier_capacity", "C000001"), ("earlier_shortage_supply", "C000072")):
        witness = rank_c[number]
        path = C / "validation_records" / f'{witness["parent"]}.json.gz'
        raw = read(path)
        related = [x for x in raw["outcomes"] if x["candidate"] == number]
        assert len(related) == 1
        witnesses[name] = dict(frozen_candidate=witness, verified_csv=verified[number], raw_evidence=related[0])
    witnesses["shared_edit"] = evidence["overlap"][0]
    witnesses["same_tick_fifo_manipulation_context"] = dict(parent=historical["id"], source=bpath.name,
        attempts=[x for x in historical["attempts"] if x["plan_id"] in (18, 19) and x["status"] == "S2"])


if __name__ == "__main__":
    main()
