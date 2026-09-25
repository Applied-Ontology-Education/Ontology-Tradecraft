"""Step 2: normalise definitions into canonical genus-differentia form with an LLM.

data/definitions.csv -> data/definitions_enriched.csv with extra columns:
canonical_definition ("X is a Y that Zs"), genus (the Y), differentia, llm_mode.
"""
import pandas as pd

from common import DATA, LLM, batched, offline_genus

SYSTEM = (
    "You are an ontologist working with the Common Core Ontologies (CCO), which extend Basic Formal "
    "Ontology (BFO). Rewrite each textual definition into the canonical Aristotelian form "
    "'<Term> is a <Genus> that <differentia>'. Keep the meaning exactly; expand abbreviations; remove "
    "ambiguity; use CCO terminology and capitalise CCO class names as in the input. The genus must be "
    "the immediate parent kind named in the definition, not a distant ancestor."
)
SCHEMA = {
    "type": "object",
    "properties": {"items": {"type": "array", "items": {
        "type": "object",
        "properties": {"iri": {"type": "string"}, "canonical_definition": {"type": "string"},
                       "genus": {"type": "string"}, "differentia": {"type": "string"}},
        "required": ["iri", "canonical_definition", "genus", "differentia"],
        "additionalProperties": False}}},
    "required": ["items"], "additionalProperties": False,
}


def main():
    df = pd.read_csv(DATA / "definitions.csv")
    llm = LLM()
    out = {}
    if llm.mode == "claude":
        for chunk in batched(df.to_dict("records"), 25):
            listing = "\n".join(f"- iri: {r['IRI']}\n  term: {r['label']}\n  definition: {r['definition']}" for r in chunk)
            res = llm.json(SYSTEM, f"Rewrite these {len(chunk)} definitions:\n{listing}", SCHEMA)
            out.update({i["iri"]: i for i in res["items"]})
    else:
        labels = {l.lower(): l for l in df["label"]}
        for r in df.to_dict("records"):
            g = offline_genus(r["definition"], labels)
            body = r["definition"].strip().rstrip(".")
            body = body[0].lower() + body[1:] if body else body
            out[r["IRI"]] = {"canonical_definition": f"{r['label']} is {body}.", "genus": labels.get(g, "") if g else "",
                             "differentia": ""}
    df["canonical_definition"] = df["IRI"].map(lambda i: out.get(i, {}).get("canonical_definition", ""))
    df["genus"] = df["IRI"].map(lambda i: out.get(i, {}).get("genus", ""))
    df["differentia"] = df["IRI"].map(lambda i: out.get(i, {}).get("differentia", ""))
    df["llm_mode"] = llm.mode
    df.to_csv(DATA / "definitions_enriched.csv", index=False)
    print(f"[preprocess] {len(df)} definitions normalised ({llm.mode}) -> data/definitions_enriched.csv")


if __name__ == "__main__":
    main()
