"""Hash every existing project file outside Git metadata and this study."""
import json
import os
from pathlib import Path
from research.shortage_paper_evidence.freeze import ROOT, sha

HERE = Path(__file__).resolve().parent
BEFORE = HERE / "results/protected_before.json"


def inventory():
    result = {}
    for base, directories, files in os.walk(ROOT):
        directories[:] = sorted(d for d in directories if d != ".git" and Path(base, d) != HERE)
        for name in sorted(files):
            path = Path(base, name)
            if path.is_file():
                result[str(path.relative_to(ROOT))] = sha(path)
    return result


def check():
    before = json.loads(BEFORE.read_text())
    after = inventory()
    changed = sorted(k for k in before.keys() | after.keys() if before.get(k) != after.get(k))
    result = dict(files=len(before), changed=changed, baseline_sha256=sha(BEFORE),
                  design_sha256=sha(HERE / "design.md"))
    (HERE / "protection.json").write_text(json.dumps(result, indent=2) + "\n")
    assert not changed, changed
    return result


if __name__ == "__main__":
    with BEFORE.open("x") as stream:
        json.dump(inventory(), stream, indent=2)
