"""Anthropic helper for the Project 6 scripts (same pattern as Project 5): cached, retried, key from the environment.

  ANTHROPIC_API_KEY  required for the LLM steps (never written to the repo)
  ANTHROPIC_MODEL    optional, default below
Every answer is cached in .llm_cache/ keyed by model, system prompt and prompt, so re-running costs nothing.
"""
import hashlib, json, os, re, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / ".llm_cache"
MODEL = os.environ.get("ANTHROPIC_MODEL", "claude-haiku-5-5")
STATS = {"calls": 0, "cache_hits": 0}
_client = None


def _get_client():
    global _client
    if _client is None:
        if not os.environ.get("ANTHROPIC_API_KEY"):
            sys.exit("[llm] ANTHROPIC_API_KEY is not set. Export it in your shell first; it is never written to the repo.")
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
            sys.exit("[llm] The API rejected your key (401). Check ANTHROPIC_API_KEY and that the account has credit.")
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


def run_parallel(fn, items, workers=4):
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(fn, items))
