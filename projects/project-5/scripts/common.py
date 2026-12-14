"""Shared helpers for the Project 5 scripts: Anthropic calls (cached, retried) and module loading.

LLM settings come from the environment, never from the repo:
  ANTHROPIC_API_KEY  required for the LLM steps
  ANTHROPIC_MODEL    optional, default below (a small, cheap model is plenty for these tasks)
Every answer is cached in .llm_cache/ (keyed by model, system prompt and prompt), so re-running
run_all.py does not pay for the same calls twice.
"""
import hashlib, json, os, re, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from rdflib import Graph, URIRef
from rdflib.namespace import RDF, RDFS, OWL

ROOT = Path(__file__).resolve().parents[1]
MODULE = ROOT / "src" / "cco-module.ttl"
CACHE_DIR = ROOT / ".llm_cache"
MODEL = os.environ.get("ANTHROPIC_MODEL", "claude-haiku-5-5")
STATS = {"calls": 0, "cache_hits": 0}
_client = None


def _get_client():
    global _client
    if _client is None:
        if not os.environ.get("ANTHROPIC_API_KEY"):
            sys.exit("[llm] ANTHROPIC_API_KEY is not set. Export it in your shell first "
                     "(export ANTHROPIC_API_KEY=...); it is never written to the repo.")
        import anthropic
        _client = anthropic.Anthropic()
    return _client


def _cache_path(system, prompt):
    key = hashlib.sha256(json.dumps([MODEL, system, prompt]).encode()).hexdigest()
    return CACHE_DIR / f"{key}.txt"


def ask(prompt, system="", max_tokens=4096):
    path = _cache_path(system, prompt)
    if path.exists():
        STATS["cache_hits"] += 1
        return path.read_text()
    import anthropic
    client = _get_client()
    kwargs = dict(model=MODEL, max_tokens=max(max_tokens, 8192),  # room for adaptive thinking; billed only for tokens used
                  messages=[{"role": "user", "content": prompt}])  # no temperature: Haiku 5.5 rejects sampling parameters
    if system:
        kwargs["system"] = system
    for attempt in range(6):
        try:
            resp = client.messages.create(**kwargs)
            text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
            STATS["calls"] += 1
            CACHE_DIR.mkdir(exist_ok=True)
            path.write_text(text)
            return text
        except (anthropic.RateLimitError, anthropic.APIConnectionError, anthropic.InternalServerError):
            time.sleep(2 ** attempt)
        except anthropic.AuthenticationError:
            sys.exit("[llm] The API rejected your key (401). Check ANTHROPIC_API_KEY is a real key from "
                     "console.anthropic.com and that the account has credit.")
        except anthropic.APIStatusError as e:
            if e.status_code in (429, 500, 502, 503, 529):
                time.sleep(2 ** attempt)
            else:
                raise
    raise RuntimeError("[llm] gave up after repeated rate-limit or server errors")


def _extract_json(text):
    dec = json.JSONDecoder()
    for m in re.finditer(r"[\[{]", text):
        try:
            return dec.raw_decode(text[m.start():])[0]
        except ValueError:
            continue
    raise ValueError("no JSON found in the model's answer")


def ask_json(prompt, system="", max_tokens=4096):
    try:
        return _extract_json(ask(prompt, system, max_tokens))
    except ValueError:
        _cache_path(system, prompt).unlink(missing_ok=True)  # do not keep an unusable answer
        return _extract_json(ask(prompt + "\n\nReturn ONLY valid JSON, no prose.", system, max_tokens))


def run_batches(fn, batches, workers=4):
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(fn, batches))


def as_list(obj):
    """Models sometimes wrap the array in an object; return the first list found."""
    if isinstance(obj, list):
        return obj
    if isinstance(obj, dict):
        for v in obj.values():
            if isinstance(v, list):
                return v
    return []


def load_module():
    g = Graph(); g.parse(MODULE, format="turtle")
    classes = {s for s in g.subjects(RDF.type, OWL.Class) if isinstance(s, URIRef)}
    label = {}
    for c in classes:
        ls = sorted(str(l).strip() for l in g.objects(c, RDFS.label))
        if ls:
            label[c] = ls[0]
    parents = {}
    for s, o in g.subject_objects(RDFS.subClassOf):
        if isinstance(s, URIRef) and isinstance(o, URIRef) and o != OWL.Thing:
            parents.setdefault(s, set()).add(o)
    return g, classes, label, parents


def ancestors(c, parents):
    seen, stack = set(), [c]
    while stack:
        for q in parents.get(stack.pop(), ()):
            if q not in seen:
                seen.add(q); stack.append(q)
    return seen


def local(iri):
    return str(iri).rsplit("/", 1)[-1].rsplit("#", 1)[-1]
