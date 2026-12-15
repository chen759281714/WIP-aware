"""Freeze the independent physical sample before inspecting schedule results."""
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
from random import Random

from experiments.validate_shortage_objective import stable_seed
from research.shortage_paper_evidence.freeze import ROOT, CANDIDATES, FORMAL, dump, read, sha

HERE = Path(__file__).resolve().parent
SEED = 20261130
MANIFEST = HERE / "sample_manifest.json"
BASELINE = HERE / "results/protected_before.json"


def inventory():
    files = {}
    for base, dirs, names in os.walk(ROOT):
        dirs[:] = sorted(d for d in dirs if d != ".git" and Path(base, d) != HERE)
        for name in sorted(names):
            path = Path(base, name)
            if path.is_file():
                files[str(path.relative_to(ROOT))] = sha(path)
    return files


def physical(data):
    signature = {
        "operations": data["operations"],
        "buffers": {bid: dict(capacity=b["capacity"], initial=sorted(set(b.get("init_content") or [])))
                    for bid, b in data["buffers"].items()},
    }
    return hashlib.sha256(json.dumps(signature, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def main():
    if MANIFEST.exists() or BASELINE.exists():
        raise FileExistsError("Experiment already frozen")
    dump(BASELINE, inventory())
    previous = HERE.parent / "shortage_paper_evidence/sample_manifest.json"
    assert sha(previous) == previous.with_suffix(".sha256").read_text().strip()
    old_paths = [ROOT / r["path"] for r in read(previous)["samples"] if r["group"] == "unselected"]
    formal_mapping = read(FORMAL / "manifests/source_mapping.json")
    official = sorted((FORMAL / "instances").glob("*.json"))
    assert len(old_paths) == 192 and len(official) == len(formal_mapping) == 96
    assert {p.name for p in official} == {r["formal_filename"] for r in formal_mapping}
    exclusion = {}
    for label, paths in (("formal", official), ("previous_unselected", old_paths)):
        by_hash = defaultdict(list)
        for path in paths:
            by_hash[physical(read(path))].append(str(path.relative_to(ROOT)))
        exclusion[label] = dict(by_hash)

    generated_manifest = CANDIDATES / "manifests/generation_manifest.json"
    generated = read(generated_manifest)
    assert len(generated) == 9600 and len({r["candidate_id"] for r in generated}) == 9600
    paths = sorted((CANDIDATES / "candidates").glob("*/*.json"))
    assert len(paths) == 9600
    assert {p.stem for p in paths} == {r["candidate_id"] for r in generated}
    cells = defaultdict(list)
    all_rows, seen = [], {}
    for row in sorted(generated, key=lambda r:(r["cell_id"],r["candidate_id"])):
        cell, cid = row["cell_id"], row["candidate_id"]
        path = CANDIDATES / "candidates" / cell / (cid + ".json")
        instance = read(path)
        meta = instance["meta"]["benchmark"]
        assert (meta["candidate_id"],meta["cell_id"]) == (cid,cell)
        fingerprint = physical(instance)
        tags = [label for label, ids in exclusion.items() if fingerprint in ids]
        if fingerprint in seen:
            tags.append("duplicate_physical")
        record = dict(cell=cell,candidate=cid,path=str(path.relative_to(ROOT)),file_sha256=sha(path),
                      physical_sha256=fingerprint,excluded=tags,duplicate_of=seen.get(fingerprint))
        seen.setdefault(fingerprint,cid)
        all_rows.append(record)
        if not tags:
            cells[cell].append(record)
    assert len(cells) == 96 and set(Counter(r["cell"] for r in all_rows).values()) == {100}
    chosen = []
    for cell, rows in sorted(cells.items()):
        seed = stable_seed(SEED,cell,"threshold_independent_instances")
        chosen.extend(dict(**r, draw_seed=seed) for r in Random(seed).sample(rows,2))
    assert len({r["physical_sha256"] for r in chosen}) == len(chosen) == 192
    source_paths = {r["candidate"]:r for r in all_rows}
    for mapping in formal_mapping:
        assert physical(read(FORMAL/"instances"/mapping["formal_filename"])) == source_paths[
            mapping["source_candidate_id"]]["physical_sha256"]
    dump(HERE/"candidate_pool.json",dict(source_manifest=str(generated_manifest.relative_to(ROOT)),
                                       source_sha256=sha(generated_manifest), exclusions=exclusion,candidates=all_rows))
    dump(MANIFEST,dict(master_seed=SEED,pool_sha256=sha(HERE/"candidate_pool.json"),samples=chosen))
    MANIFEST.with_suffix(".sha256").write_text(sha(MANIFEST)+"\n")
    print("Frozen",len(chosen),"samples;",Counter(t for r in all_rows for t in r["excluded"]),flush=True)


if __name__=="__main__":
    main()
