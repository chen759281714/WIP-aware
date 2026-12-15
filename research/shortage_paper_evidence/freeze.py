"""Freeze historical candidate identities before reading performance records."""
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from random import Random

from experiments.validate_shortage_objective import stable_seed
from research.wip_shortage_design_audit.analyze import inventory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SEED = 20261126
CANDIDATES = ROOT / "data/benchmark_candidates"
FORMAL = ROOT / "data/final_benchmark"


def read(path):
    return json.loads(path.read_text())


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def protected():
    files = inventory()
    for base in (CANDIDATES, ROOT / "research/shortage_validity",
                 ROOT / "research/wip_shortage_design_audit"):
        for path in base.rglob("*"):
            if path.is_file():
                files[str(path.relative_to(ROOT))] = sha(path)
    for path in (ROOT / "data").glob("*.py"):
        files[str(path.relative_to(ROOT))] = sha(path)
    for path in (ROOT / "experiments").glob("*.py"):
        files[str(path.relative_to(ROOT))] = sha(path)
    return files


def main():
    manifest = HERE / "sample_manifest.json"
    if manifest.exists():
        raise FileExistsError("Sample manifest already frozen")
    paths = {p.stem: p for p in CANDIDATES.glob("candidates/*/*.json")}
    generated = read(CANDIDATES / "manifests/generation_manifest.json")
    source = read(FORMAL / "manifests/source_mapping.json")
    assert len(paths) == len(generated) == 9600
    assert set(paths) == {r["candidate_id"] for r in generated}
    cells = defaultdict(list)
    for record in generated:
        cid = record["candidate_id"]
        assert paths[cid].parent.name == record["cell_id"]
        cells[record["cell_id"]].append(cid)
    assert len(cells) == len(source) == 96 and set(map(len, cells.values())) == {100}
    frozen = []
    for mapping in sorted(source, key=lambda r: r["cell_id"]):
        cell = mapping["cell_id"]
        chosen = Random(stable_seed(SEED, cell, "instances")).sample(sorted(cells[cell]), 2)
        source_id = mapping["source_candidate_id"]
        official = FORMAL / "instances" / mapping["formal_filename"]
        assert source_id in cells[cell]
        original = read(paths[source_id])
        converted = read(official)
        assert all(original[field] == converted[field] for field in ("operations", "buffers"))
        for group, cid, path in (("formal", source_id, official),
                                 *(("unselected", cid, paths[cid]) for cid in chosen)):
            frozen.append(dict(cell=cell, group=group, candidate=cid, path=str(path.relative_to(ROOT)),
                               sha256=sha(path), overlaps_formal=cid in chosen and cid == source_id))
    assert Counter(x["group"] for x in frozen) == {"formal": 96, "unselected": 192}
    dump(manifest, dict(seed=SEED, samples=frozen))
    (HERE / "sample_manifest.sha256").write_text(sha(manifest) + "\n")
    dump(HERE / "results/protected_before.json", protected())
    print("Frozen", len(frozen), "samples", sum(r["overlaps_formal"] for r in frozen))
    

if __name__ == "__main__":
    main()
