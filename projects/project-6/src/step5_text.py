"""Step 5: for each FIBO People term, shortlist CCO terms three ways (similar
labels, similar definitions, and Claude's suggestions) and note whether Step 4
gave the pair the same fingerprint."""

import csv
import re
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
from pathlib import Path

import anthropic
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from step3_axioms import MODEL, PRICE, REPO, WORKERS, AnswerCache

# --- Block 1: settings -------------------------------------------------------
SRC = Path(__file__).resolve().parent
DATA = SRC / "data"
FIBO_TERMS = DATA / "fibo_people_terms.csv"      # Step 2: iri, kind, label, synonyms, ...
FIBO_DEFS = DATA / "step3_definitions.csv"       # Step 3: the new Aristotelian definitions
CCO_TERMS = DATA / "cco_bfo_terms.csv"           # Step 2: the CCO + BFO side
PRINTS = DATA / "step4_fingerprints.csv"         # Step 4: rule fingerprints
OUT_CSV = DATA / "step5_candidates.csv"
CACHE_FILE = SRC / "cache" / "step5_answers.json"

TOP_LABEL = 3          # keep the 3 CCO terms with the most similar names,
TOP_DEFINITION = 5     # the 5 with the most similar definitions,
TOP_CLAUDE = 5         # and up to 5 that Claude suggests


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


# --- Block 2: label similarity, word by word --------------------------------------
LITTLE_WORDS = {"has", "is", "of", "the", "a", "an", "by", "for", "in", "to", "or", "and"}


def words(text: str) -> list[str]:
    """'Legal Name' -> ['legal', 'name']. Little words like 'has' and 'of' are dropped."""
    return [w for w in re.sub(r"[^a-z0-9]+", " ", text.lower()).split() if w not in LITTLE_WORDS]


def names(row: dict) -> list[list[str]]:
    """A term's label plus its synonyms, each as a list of words."""
    found = [row["label"]] + [s for s in row["synonyms"].split(" | ") if s]
    return [w for w in (words(n) for n in found) if w]


def word_overlap(a: list[str], b: list[str]) -> float:
    """Share of words (on both sides) that have a near-identical partner on the other side.
    'Near-identical' (>= 0.85) lets 'person'/'persons' and 'certificate'/'certificates' match,
    while 'minor' and 'mirror' don't."""
    def matched(xs, ys):
        return sum(1 for x in xs if max(SequenceMatcher(None, x, y).ratio() for y in ys) >= 0.85)
    return (matched(a, b) + matched(b, a)) / (len(a) + len(b))


def label_score(a: list[list[str]], b: list[list[str]]) -> float:
    if not a or not b:
        return 0.0
    return max(word_overlap(x, y) for x in a for y in b)


# --- Block 3: definition similarity (TF-IDF + cosine) -------------------------------
def definition_scores(fibo_defs: list[str], cco_defs: list[str]):
    """Turn every definition into word weights, then score each FIBO/CCO pair.
    Rare, specific words weigh more; common English words are ignored."""
    vectorizer = TfidfVectorizer(stop_words="english")
    vectorizer.fit(fibo_defs + cco_defs)
    return cosine_similarity(vectorizer.transform(fibo_defs), vectorizer.transform(cco_defs))


# --- Block 4: Claude's suggestions --------------------------------------------------
class Suggestions(BaseModel):
    cco_labels: list[str] = Field(description="up to 5 CCO/BFO labels, best first, exactly as written in the list")


TASK = """You help map the FIBO People ontology onto the Common Core Ontologies (CCO),
which include BFO. You will get one FIBO term. From the list of CCO and BFO terms
below, name up to 5 terms OF THE SAME KIND (class, object property or datatype
property) that a careful ontologist should consider as a mapping target:
- a term that means the same thing, or
- a broader term the FIBO term would fall under (prefer the most specific one that fits), or
- a narrower term that falls under the FIBO term.
Put the best candidates first. Judge by meaning, not by spelling: different words
can name the same idea. Copy each label exactly as written in the list. If nothing
in the list is related, return an empty list.

The CCO and BFO terms, one per line: kind | label | parents | definition"""


def build_system_prompt(cco: list[dict]) -> str:
    lines = [f"{c['kind']} | {c['label']} | {c['parents']} | {c['definition']}" for c in cco]
    return TASK + "\n\n" + "\n".join(lines)


def build_user_message(f: dict) -> str:
    return (f"FIBO term ({f['kind']}): {f['label']}\n"
            f"Definition: {f['definition']}\n"
            f"FIBO parents: {f['parents']}\n"
            f"Synonyms: {f['synonyms'] or 'none'}")


def ask_claude(client: anthropic.Anthropic, system: str, user: str) -> dict:
    response = client.beta.messages.parse(
        model=MODEL,
        max_tokens=16000,
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        output_config={"effort": "medium"},               # picking candidates is easier than judging them
        output_format=Suggestions,
        system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
        messages=[{"role": "user", "content": user}],
    )
    if response.stop_reason == "refusal" or response.parsed_output is None:
        raise RuntimeError(f"no usable answer (stop_reason={response.stop_reason})")
    u = response.usage
    usage = {"input": u.input_tokens, "output": u.output_tokens,
             "cache_write": u.cache_creation_input_tokens or 0, "cache_read": u.cache_read_input_tokens or 0}
    return {"answer": response.parsed_output.model_dump(), "usage": usage, "model": response.model}


def claude_suggestions(fibo: list[dict], cco: list[dict]) -> tuple[dict, dict]:
    """FIBO label -> list of suggested CCO labels, plus the token use of new calls."""
    system = build_system_prompt(cco)
    cache = AnswerCache(CACHE_FILE)
    keys = {f["label"]: AnswerCache.key(system, build_user_message(f)) for f in fibo}
    missing = [f for f in fibo if cache.get(keys[f["label"]]) is None]
    if missing:
        load_dotenv(REPO / ".env")
        client = anthropic.Anthropic()

        def work(f):
            cache.put(keys[f["label"]], ask_claude(client, system, build_user_message(f)))
            print(f"  asked Claude: {f['label']}")

        print(f"Asking Claude about {len(missing)} terms ({len(fibo) - len(missing)} already cached)...")
        work(missing[0])                                  # the first call writes the prompt cache ...
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            list(pool.map(work, missing[1:]))              # ... so the rest can read it
    cache.keep_only(list(keys.values()))

    tokens = {}
    for f in missing:
        for k, v in cache.get(keys[f["label"]])["usage"].items():
            tokens[k] = tokens.get(k, 0) + v
    return {label: cache.get(k)["answer"]["cco_labels"][:TOP_CLAUDE] for label, k in keys.items()}, tokens


# --- Block 5: building the shortlist --------------------------------------------------
def main() -> None:
    new_defs = {r["label"]: r["new definition"] for r in read_csv(FIBO_DEFS)}
    fibo = read_csv(FIBO_TERMS)
    for row in fibo:
        row["definition"] = new_defs[row["label"]]        # use the Step 3 rewrite
    cco = read_csv(CCO_TERMS)
    fingerprint = {r["iri"]: r["fingerprint"] for r in read_csv(PRINTS)}
    index = {(c["kind"], c["label"].lower()): j for j, c in enumerate(cco)}   # for Claude's labels

    scores = definition_scores([r["definition"] for r in fibo], [r["definition"] for r in cco])
    suggested, tokens = claude_suggestions(fibo, cco)

    rows, not_found = [], []
    for i, f in enumerate(fibo):
        same_kind = [j for j, c in enumerate(cco) if c["kind"] == f["kind"]]   # class-class, property-property
        lab = {j: label_score(names(f), names(cco[j])) for j in same_kind}
        by_label = [j for j in sorted(same_kind, key=lambda j: -lab[j])[:TOP_LABEL] if lab[j] > 0]
        by_def = [j for j in sorted(same_kind, key=lambda j: -scores[i, j])[:TOP_DEFINITION] if scores[i, j] > 0]
        by_claude = []
        for name in suggested[f["label"]]:
            j = index.get((f["kind"], name.strip().lower()))
            if j is None:
                not_found.append(f"{f['label']} -> {name}")
            else:
                by_claude.append(j)

        for j in dict.fromkeys(by_claude + by_label + by_def):     # merge, keeping order, no repeats
            c = cco[j]
            why = [w for w, picked in (("claude", j in by_claude), ("label", j in by_label),
                                       ("definition", j in by_def)) if picked]
            fp_f, fp_c = fingerprint.get(f["iri"], ""), fingerprint.get(c["iri"], "")
            rows.append({
                "fibo label": f["label"], "kind": f["kind"], "cco label": c["label"],
                "picked by": " + ".join(why),
                "claude rank": by_claude.index(j) + 1 if j in by_claude else "",
                "label score": round(lab[j], 3), "definition score": round(float(scores[i, j]), 3),
                "same fingerprint": ("yes" if fp_f and fp_f == fp_c else "no") if f["kind"] == "class" else "",
                "fibo definition": f["definition"], "cco definition": c["definition"],
                "fibo iri": f["iri"], "cco iri": c["iri"],
            })

    rows.sort(key=lambda r: (r["fibo label"].lower(), r["claude rank"] or 99,
                             -(r["label score"] + r["definition score"])))

    # --- Block 6: writing and a short summary --------------------------------------------
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    def count(word):
        return sum(1 for r in rows if word in r["picked by"])
    only_claude = sum(1 for r in rows if r["picked by"] == "claude")
    cost = sum(tokens.get(t, 0) * PRICE[t] for t in PRICE) / 1_000_000
    print(f"{OUT_CSV.name}: {len(rows)} candidate pairs for {len(fibo)} FIBO terms ({len(rows) / len(fibo):.1f} per term)")
    print(f"  picked by claude: {count('claude')} ({only_claude} found by Claude alone), "
          f"label: {count('label')}, definition: {count('definition')}")
    print(f"  share a Step 4 fingerprint: {sum(1 for r in rows if r['same fingerprint'] == 'yes')}")
    print(f"  Claude labels not found in CCO: {len(not_found)} {not_found[:5]}")
    print(f"  new API tokens {tokens}; estimated cost ${cost:.2f}")


if __name__ == "__main__":
    main()
