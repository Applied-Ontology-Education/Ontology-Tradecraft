"""Shared paths, ontology helpers, and the LLM client used by every Project 5 script.

LLM access
----------
The scripts call Claude through the Anthropic Python SDK (model claude-opus-5-5 at effort high, structured JSON output,
server-side refusal fallbacks). Credentials come from the environment (ANTHROPIC_API_KEY, or an
`ant auth login` profile).

If no credentials are available, the pipeline runs in a clearly labelled OFFLINE mode: deterministic
rules stand in for the LLM (definition parsing, genus-based candidates, a neutral plausibility of 0.5).
Every report records which mode produced it (`llm_mode`), so offline output is never mistaken for LLM
output. Set LLM_MODE=offline to force offline mode, or LLM_MODE=claude to require the API.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

from rdflib import Graph, URIRef
from rdflib.namespace import OWL, RDF, RDFS, SKOS

ROOT = Path(__file__).resolve().parents[1]
SRC, DATA, GEN, REPORTS = ROOT / "src", ROOT / "data", ROOT / "generated", ROOT / "reports"
MODULE = SRC / "cco-module.ttl"
for _d in (DATA, GEN, REPORTS):
    _d.mkdir(exist_ok=True)

MODEL = os.environ.get("P5_MODEL", "claude-opus-5-5")
SEED = 42


def ensure_java_home() -> None:
    """MOWL starts a JVM through JPype, which needs JAVA_HOME. Derive it from `java` on PATH if unset."""
    if os.environ.get("JAVA_HOME"):
        return
    import shutil
    java = shutil.which("java")
    if not java:
        raise SystemExit("MOWL needs Java: install a JDK or set JAVA_HOME")
    os.environ["JAVA_HOME"] = str(Path(java).resolve().parents[1])


# ---------------------------------------------------------------- ontology helpers
def load(path: Path) -> Graph:
    g = Graph()
    g.parse(path)
    return g


def label(g: Graph, iri) -> str:
    for l in g.objects(URIRef(iri), RDFS.label):
        if getattr(l, "language", None) in (None, "en", "en-us", "en-US"):
            return str(l)
    return str(iri).rsplit("/", 1)[-1]


def named_classes(g: Graph) -> set[URIRef]:
    """Declared classes plus every named class used as a superclass (e.g. BFO parents)."""
    out = {c for c in g.subjects(RDF.type, OWL.Class) if isinstance(c, URIRef)}
    out |= {o for o in g.objects(None, RDFS.subClassOf) if isinstance(o, URIRef) and o != OWL.Thing}
    return out


def subclass_pairs(g: Graph) -> set[tuple[URIRef, URIRef]]:
    return {(s, o) for s, o in g.subject_objects(RDFS.subClassOf)
            if isinstance(s, URIRef) and isinstance(o, URIRef) and o != OWL.Thing}


def ancestors(g: Graph, c: URIRef) -> set[URIRef]:
    return {a for a in g.transitive_objects(c, RDFS.subClassOf) if isinstance(a, URIRef)} - {c}


# ---------------------------------------------------------------- LLM access
class LLM:
    """Thin wrapper: JSON-schema-constrained calls to Claude, or offline mode."""

    def __init__(self):
        self.mode = "offline"
        self.client = None
        want = os.environ.get("LLM_MODE", "auto").lower()
        if want == "offline":
            return
        try:
            import anthropic
            if not (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")
                    or os.environ.get("ANTHROPIC_PROFILE") or (Path.home() / ".config" / "anthropic").exists()):
                raise RuntimeError("no Anthropic credentials in the environment")
            self.client = anthropic.Anthropic()
            self.mode = "claude"
        except Exception as e:  # missing SDK or credentials
            if want == "claude":
                raise SystemExit(f"LLM_MODE=claude but the API is unavailable: {e}")
            print(f"[llm] offline mode ({e}); set ANTHROPIC_API_KEY to use Claude")

    def json(self, system: str, user: str, schema: dict, max_tokens: int = 16000) -> dict:
        """One structured-output request. Returns the parsed JSON object."""
        import anthropic
        try:
            resp = self.client.beta.messages.create(
                model=MODEL,
                max_tokens=max_tokens,
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
                system=system,
                messages=[{"role": "user", "content": user}],
                output_config={"effort": "high", "format": {"type": "json_schema", "schema": schema}},
            )
        except anthropic.RateLimitError as e:
            raise SystemExit(f"[llm] rate limited ({e.status_code}); rerun later") from e
        except anthropic.APIStatusError as e:
            raise SystemExit(f"[llm] API error {e.status_code}: {e.message} (request {e.request_id})") from e
        except anthropic.APIConnectionError as e:
            raise SystemExit(f"[llm] network error: {e}") from e
        if resp.stop_reason == "refusal":
            cat = resp.stop_details.category if resp.stop_details else None
            raise SystemExit(f"[llm] request refused (category {cat})")
        if resp.stop_reason == "max_tokens":
            raise SystemExit("[llm] output truncated at max_tokens; reduce the batch size")
        text = next(b.text for b in resp.content if b.type == "text")
        return json.loads(text)


def batched(items: list, n: int):
    for i in range(0, len(items), n):
        yield items[i:i + n]


# ---------------------------------------------------------------- offline definition parsing
# The genus is the noun phrase between the article and the first relative clause, participle or
# preposition: "A Quality inhering in an Eye ..." -> "quality", not "eye".
_GENUS = re.compile(r"^\s*(?:an?|the)\s+(.+?)\s+(?:that|which|who|whose|where|in|of|with|by|for|to|from|at|on|"
                    r"inhering|inheres|designed|used|having|consisting|bearing|realized|participating)\b", re.I)


def offline_genus(definition: str, labels_lower: dict[str, URIRef]) -> str | None:
    """The definition's genus, if it is a known class label ("A Quality that ..." -> "quality")."""
    m = _GENUS.match(definition or "")
    head = (m.group(1) if m else "").strip().lower()
    return head if head in labels_lower else None
