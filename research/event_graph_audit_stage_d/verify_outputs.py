"""Cross-check delivered artifacts, including the archived Stage 2 evidence."""
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path

from views import audit_graph

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
A = RESEARCH / "mgs_neighborhood_stage2a"
B = RESEARCH / "mgs_neighborhood_stage2b_os"
C = RESEARCH / "mgs_neighborhood_stage2c"


def read(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf8") as handle:
        return json.load(handle)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tied_ends():
    fixture = {"operations": {j: [{"machines": {j: 4}, "buffer_in": None, "buffer_out": None}]
                              for j in ("A", "B")}}
    nodes = {}
    raw_edges = []
    for i, j in enumerate(("A", "B"), 1):
        s, c, r = i, i + 2, i + 4
        for index, kind, t in ((s, "start", 0), (c, "complete", 4), (r, "release", 4)):
            nodes[index] = dict(event_id=index, time=t, kind=kind, job=j, op_idx=0, machine=j)
        for u, v, k in ((s, c, "processing"), (c, r, "completion_release")):
            raw_edges.append(dict(src_event_id=u, dst_event_id=v, kind=k))
    result, _, _, critical, _, _, _ = audit_graph(nodes, raw_edges, fixture)
    assert result["roots"] == [5, 6] and critical == set(nodes)
    return dict(result, description="Synthetic graph arithmetic only, with no decoder invocation")


def verify_artifacts():
    s = read(HERE / "representation_summary.json")
    file_b = RESEARCH / "wip_decision_controllability_stage_b" / "decision_trace.json"
    by_id = {x["id"]: x for x in read(file_b)["parents"] if x["policy"] == "P1" and x["cohort"] == "main"}
    assert len(by_id) == len(s["parents"]) == 18
    ref = {p["parent"]: p for p in read(HERE / "candidate_reference.json")["parents"]}
    expected = {}
    for parent, row in ref.items():
        expected[parent] = dict(phenomenon=len(row["phenomena"]), candidate=len(row["associations"]),
                                encoding=len(row["encodings"]))
        assert len({digest for _, digest in row["encodings"]}) == expected[parent]["encoding"], parent
    counts = defaultdict(Counter)
    coverage = defaultdict(Counter)
    distinct = defaultdict(set)
    seen = set()
    with (HERE / "candidate_recovery.csv").open(encoding="utf8", newline="") as f:
        for row in csv.DictReader(f):
            pid, level = row["parent"], row["level"]
            key = (pid, level, row["kind"], row["target"], row["selected"], row["alternative"], row["edit"])
            assert key not in seen
            seen.add(key)
            reference = bool(int(row["reference"]))
            if reference:
                counts[pid][level] += 1
                if level == "candidate":
                    distinct[pid].add(row["encoding_sha256"])
            for view in ("V0", "V1", "V2"):
                found = bool(int(row[view]))
                counter = coverage[f'{view}/{row["kind"]}/{level}']
                counter.update(dict(reference=int(reference), recovered=int(found and reference),
                                    missing=int(reference and not found), extra=int(found and not reference)))
    for p, expected_counts in expected.items():
        assert {**counts[p], "encoding": len(distinct[p])} == expected_counts
    for k, values in coverage.items():
        assert values == s["coverage"][k]
    assert sum(x["nodes"] for x in s["graph"]) == 25920
    stage_c_dir = RESEARCH / "wip_decision_structure_stage_c"
    stage_c_gaps = read(stage_c_dir / "shortage_dependencies.json")
    for parent, r in ref.items():
        reproduced = {tag: details for kind, tag, details in r["phenomena"] if kind == "IV"}
        original = {x["episode"]: x for x in stage_c_gaps[parent]["intervals"]}
        assert reproduced.keys() == original.keys()
        for tag, details in reproduced.items():
            x = original[tag]
            assert details["suppliers"] == [
                dict(op=y["operation"]["op"], event=y["event"], role=y["role"]) for y in x["supply"]]
            assert details["episode"] == [x["segments"][0][0], x["segments"][-1][1]]
            assert details["threshold"] == x["threshold"]

    audit_b = {r["id"]: r for r in read(B / "candidate_audit.json")}
    stage_c_frozen = {r["id"]: r for r in read(C / "main_parents.json.gz")}
    prior_paths = {}
    for item in s["parents"]:
        pid = item["parent"]
        actual_b = file_b.parent / by_id[pid]["file"]
        assert sha(actual_b) == item["sha256"] and read(actual_b)["id"] == pid
        short = pid.removeprefix("WIPHFSP_")
        a_path, c_path = A / "results" / f"{short}.json.gz", C / "outcomes" / f"{short}.json.gz"
        a, c = read(a_path), read(c_path)
        b, c_parent = audit_b[short], stage_c_frozen[short]
        assert c["id"] == b["id"] == c_parent["id"] == short
        assert a["parent"] == b["parent"] == c_parent["parent"]
        assert a["instance"].removeprefix("WIPHFSP_") == b["instance"] == c_parent["instance"]
        prior_paths[pid] = {"2A": dict(file=str(a_path.relative_to(RESEARCH)), outcomes=len(a["candidates"])),
                            "2B": dict(file=str((B / "candidate_audit.json").relative_to(RESEARCH)), rows=len(b["candidates"])),
                            "2C": dict(file=str(c_path.relative_to(RESEARCH)), rows=len(c["rows"]))}
    witnesses = read(HERE / "counterexamples.json")
    assert len(witnesses) >= 10
    audit_index = dict(delivery_rows=len(seen), candidate_counts_by_parent=expected,
                       cross_checked_stage_2_archives=prior_paths, tied_terminal_check=tied_ends())
    (HERE / "verification.json").write_text(json.dumps(audit_index, indent=2, ensure_ascii=False) + "\n")
    print(f"Verified {len(seen)} table records, 18 frozen Stage 2 and P1 identities, 2 synthetic terminal ties.")


if __name__ == "__main__":
    verify_artifacts()
