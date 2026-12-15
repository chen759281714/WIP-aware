"""Compare SHA-256 snapshots of pre-existing workspace files."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def snapshot():
    files = {}
    for base, dirs, names in os.walk(ROOT):
        directory = Path(base)
        dirs[:] = sorted(d for d in dirs if d != ".git" and directory / d != HERE)
        for name in sorted(names):
            path = directory / name
            if path.is_symlink():
                digest = "symlink:" + os.readlink(path)
            elif path.is_file():
                sha = hashlib.sha256()
                with path.open("rb") as handle:
                    for block in iter(lambda: handle.read(1 << 20), b""):
                        sha.update(block)
                digest = sha.hexdigest()
            else:
                continue
            files[str(path.relative_to(ROOT))] = digest
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()
    return {"head": git("rev-parse", "HEAD"), "branch": git("branch", "--show-current"),
            "git_status": git("status", "--short", "--untracked-files=normal"), "files": files}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["before", "after"])
    parser.add_argument("snapshot", type=Path)
    options = parser.parse_args()
    current = snapshot()
    if options.action == "before":
        with options.snapshot.open("x") as out:
            json.dump(current, out, ensure_ascii=False)
        print(len(current["files"]))
        return
    prior = json.loads(options.snapshot.read_text())
    p, c = prior.pop("files"), current.pop("files")
    retired = json.loads((HERE / "retired.json").read_text())
    moves, removed = retired["archived"], retired["removed"]
    permitted = {"experiments/run_formal_comparison.py", "experiments/run_taguchi_tuning.py",
                 "tests/performance_decoder_equivalence.py", "tests/test_formal_comparison.py",
                 "tests/test_formal_external_integration.py", "tests/test_formal_preflight.py"}
    new = {"src/algorithms/wip_dual_population_memetic.py", "tests/test_decoder_provenance.py",
           "tests/test_wip_dual_population_memetic.py"}
    changed = {k for k in p.keys() & c.keys() if p[k] != c[k]}
    report = dict(before=prior, after=current, files_checked=len(p), changed=sorted(changed),
                  expected_new=sorted(new), archived=len(moves), removed=removed,
                  unexpected_changes=sorted(changed ^ permitted),
                  unexpected_delta_missing=sorted((p.keys()-c.keys()) ^ (removed.keys() | moves.keys())),
                  unexpected_delta_added=sorted((c.keys()-p.keys()) ^ (new | set(moves.values()))),
                  moved_content_mismatch=[a for a, b in moves.items() if p[a] != c.get(b)],
                  deletion_mismatch=[k for k in removed if p.get(k) != removed[k]],
                  scope="workspace except .git and research/memetic_v1_validation")
    report["protected"] = {}
    for name in ("experiments/results/formal_comparison/", "experiments/results/taguchi_tuning/",
                 "research/", "data/final_benchmark/instances/", "src/solution/"):
        paths = [k for k in p if k.startswith(name)]
        report["protected"][name] = dict(files=len(paths), identical=sum(p[k]==c.get(k) for k in paths))
    report["passed"] = (prior["head"] == current["head"] and prior["branch"] == current["branch"]
                        and not any(report[k] for k in report if k.startswith("unexpected") or k.endswith("mismatch")))
    (HERE / "protection.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print({k: v for k, v in report.items() if k not in ("before", "after", "removed")})
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
