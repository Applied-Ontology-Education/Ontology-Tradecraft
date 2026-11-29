"""Step 1: src/cco-module.ttl -> data/definitions.csv (IRI, label, definition), one row per defined class."""
import pandas as pd
from rdflib.namespace import SKOS

from common import DATA, MODULE, label, load, named_classes


def main():
    g = load(MODULE)
    rows = []
    for c in sorted(named_classes(g)):
        defs = [d for d in g.objects(c, SKOS.definition) if getattr(d, "language", None) in (None, "en", "en-us", "en-US")]
        if defs:
            rows.append({"IRI": str(c), "label": label(g, c), "definition": str(defs[0]).strip()})
    df = pd.DataFrame(rows, columns=["IRI", "label", "definition"])
    df.to_csv(DATA / "definitions.csv", index=False)
    print(f"[extract] {len(df)} definitions -> data/definitions.csv")


if __name__ == "__main__":
    main()
