"""Check frozen data, rerun the offline analysis, and compare artifact hashes."""
import os
import subprocess
import sys

from research.shortage_paper_evidence.freeze import dump, sha
from .protect import check, HERE


def main():
    results = HERE / "results"
    filenames = ("decomposition", "summary", "incremental_association",
                 "ranking_reversal", "pareto_changes", "examples")
    paths = [results / (name + ".json") for name in filenames]
    paths.extend(sorted((results / "figures").glob("*.png")))
    expected = {p.name:sha(p) for p in paths}
    prefix = "research.shortage_paper_evidence.component_analysis."
    env = dict(os.environ, PYTHONHASHSEED="0", PYTHONDONTWRITEBYTECODE="1")
    for name in ("analyze","cases"):
        subprocess.run([sys.executable,"-m",prefix+name],env=env,check=True)
    assert expected == {p.name:sha(p) for p in paths}
    check()
    dump(results / "reproducibility.json", expected)
    print(f"{len(paths)} deterministic artifacts and all protected files verified")


if __name__=="__main__":
    main()
