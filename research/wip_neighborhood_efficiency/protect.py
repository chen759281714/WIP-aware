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
        options.snapshot.write_text(json.dumps(current, ensure_ascii=False))
        print(len(current["files"]))
        return
    prior = json.loads(options.snapshot.read_text())
    p, c = prior.pop("files"), current.pop("files")
    report = {"before": prior, "after": current, "files_checked": len(p),
              "additions_outside_study": sorted(c.keys() - p.keys()),
              "missing": sorted(p.keys() - c.keys()),
              "changed": sorted(k for k in p.keys() & c.keys() if p[k] != c[k]),
              "algorithm_runs": 0, "new_parent_decodes": 0, "new_child_decodes": json.loads((HERE/"summary.json").read_text())["new_decodes"],
              "scope": "workspace regular files and symbolic links, excluding .git and efficiency study outputs",
              "files_sha256_before": p}
    report["passed"] = not any(report[k] for k in ("missing", "changed", "additions_outside_study")) and prior["head"] == current["head"]
    (HERE / "protection.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print({k: report[k] for k in ("files_checked", "passed", "changed", "missing", "additions_outside_study")})
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
