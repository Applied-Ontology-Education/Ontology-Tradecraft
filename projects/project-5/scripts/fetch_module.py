"""Step 0: download the chosen CCO module to src/cco-module.ttl (skipped if already present).

    python scripts/fetch_module.py [--module AgentOntology] [--force]

Modules live at CommonCoreOntology/CommonCoreOntologies (develop, src/cco-modules). Students must
each take a different module; the choice is recorded in src/module.txt.
"""
import argparse
import urllib.request

from common import MODULE, SRC

URL = "https://raw.githubusercontent.com/CommonCoreOntology/CommonCoreOntologies/develop/src/cco-modules/{}.ttl"
DEFAULT = "AgentOntology"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--module", default=None, help="e.g. AgentOntology, InformationEntityOntology")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    chosen = a.module or ((SRC / "module.txt").read_text().strip() if (SRC / "module.txt").exists() else DEFAULT)
    current = (SRC / "module.txt").read_text().strip() if (SRC / "module.txt").exists() else None
    if MODULE.exists() and not a.force and current == chosen:
        print(f"[fetch] {chosen} already in src/cco-module.ttl")
        return
    urllib.request.urlretrieve(URL.format(chosen), MODULE)
    (SRC / "module.txt").write_text(chosen + "\n")
    print(f"[fetch] {chosen} -> src/cco-module.ttl")


if __name__ == "__main__":
    main()
