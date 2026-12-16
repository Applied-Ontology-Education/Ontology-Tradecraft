import json
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from pyshacl import validate
from rdflib import Graph
from rdflib.plugins.sparql import prepareQuery


# --------------------------------------------------
# PATHS AND CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]
GENERATED_DIR = BASE_DIR / "generated"
REPORTS_DIR = BASE_DIR / "reports"
ENV_FILE = BASE_DIR / ".env"

MAPPING_FILE = GENERATED_DIR / "accepted_mappings.ttl"
SHAPES_FILE = BASE_DIR / "shapes" / "mapping_shapes.ttl"
QUERY_FILE = BASE_DIR / "queries" / "mapping_qc.rq"

OUTPUT_FILE = GENERATED_DIR / "gemini_qc_suggestions.json"
REPORT_FILE = REPORTS_DIR / "gemini_qc_suggestions_review.md"

# My decision on each Gemini suggestion, added to the report.
REVIEW_NOTES = {
    "same_namespace_mapping_check": (
        "Adapted. It compares namespaces, but MFO-EM uses two of them "
        "(obo/MF_ and obo/MFOEM_), so a mapping from an MF_ class to an "
        "MFOEM_ class slipped through even though both are MFO-EM. I changed "
        "it to compare ontologies (CPO vs MFO-EM) instead."
    ),
    "many_to_one_equivalence_check": (
        "Adapted. It only checks one CPO class being equivalent to two MFO-EM "
        "classes. The reverse case, two CPO classes equivalent to one MFO-EM "
        "class, is what broke my entailment tests (Representational Mental "
        "Process and Cognitive Process), so I made it check both directions."
    ),
    "cyclic_subclass_mapping_check": (
        "Adopted as written. It caught a planted A subClassOf B / B subClassOf A "
        "pair and found nothing in the real mappings."
    ),
    "unreified_triple_mapping_check": (
        "Adopted. It caught a planted mapping with no provenance record. I also "
        "added the reverse check, a provenance record with no mapping, which "
        "Gemini didn't suggest."
    ),
}
MODEL = "gemini-3.5-flash-lite"

SHACL_PREFIXES = """@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
@prefix mapping: <urn:ontology-tradecraft:project-6:mapping#> .
"""


# --------------------------------------------------
# GEMINI REQUEST
# --------------------------------------------------

def ask_gemini(mapping_text, shapes_text, query_text):

    prompt = f"""
You are an ontology quality-control engineer.

A pipeline maps classes from the Cognitive Process Ontology (CPO, IRIs
starting http://www.ontologyrepository.com/CommonCoreOntologies/) to the
Mental Functioning / Emotion Ontology (MFO-EM, IRIs starting
http://purl.obolibrary.org/obo/MF_ or http://purl.obolibrary.org/obo/MFOEM_).

Each mapping is an owl:equivalentClass or rdfs:subClassOf axiom between a
CPO class and an MFO-EM class. Each is reified as an owl:Axiom with
owl:annotatedSource, owl:annotatedProperty, owl:annotatedTarget and the
annotations mapping:plausibilityScore, mapping:mappingRationale and
mapping:mappingSource (prefix mapping: <urn:ontology-tradecraft:project-6:mapping#>).

CURRENT MAPPING FILE (Turtle):
{mapping_text}

EXISTING SHACL SHAPES (already enforced):
{shapes_text}

EXISTING SPARQL QC QUERY (already enforced):
{query_text}

Propose NEW constraints that would catch mapping ERRORS the existing
checks do not catch. Focus on the structure of the mapping layer, for
example:
- a class mapped as equivalent to more than one class in the other ontology
- a mapping whose source and target are in the same ontology
- both directions of subClassOf asserted between the same pair
- an asserted mapping axiom with no matching owl:Axiom record, or the reverse
- a subClassOf mapping that is redundant with an equivalence

Do not repeat checks that already exist above.

Rules for the code:
- SPARQL: a single SELECT query that returns one row per problem, with
  the variables ?issue and ?entity. Include every PREFIX it uses.
- SHACL: Turtle for one or more shapes WITHOUT @prefix lines; these
  prefixes are already declared: sh, owl, rdf, rdfs, xsd, mapping.

Return ONLY valid JSON: a list of 3 to 6 objects with these fields:
[
  {{
    "kind": "sparql" or "shacl",
    "name": "short_snake_case_name",
    "purpose": "One sentence: which mapping error this catches.",
    "code": "the full query or shapes"
  }}
]
"""

    for attempt in range(4):
        try:
            response = client.models.generate_content(
                model=MODEL,
                contents=prompt,
                config={"response_mime_type": "application/json"},
            )

            suggestions = json.loads(response.text)

            if not isinstance(suggestions, list) or not suggestions:
                raise ValueError("Expected a non-empty JSON list.")

            for item in suggestions:
                if item.get("kind") not in {"sparql", "shacl"}:
                    raise ValueError(f"Invalid kind: {item.get('kind')!r}")
                for field in ["name", "purpose", "code"]:
                    if not isinstance(item.get(field), str):
                        raise ValueError(f"Missing field: {field}")

            return suggestions

        except Exception as error:
            message = str(error).upper()

            if "429" in message or "RESOURCE_EXHAUSTED" in message:
                if attempt == 3:
                    raise SystemExit(
                        "Gemini quota reached (likely the daily limit). "
                        "Run again later."
                    )
                print("Rate limit reached. Waiting 60 seconds...")
                time.sleep(60)
                continue

            if attempt == 3:
                raise

            wait = 5 * (2 ** attempt)
            print(f"Request failed: {error}. Retrying in {wait} seconds...")
            time.sleep(wait)


# --------------------------------------------------
# AUTOMATIC TESTING OF EACH SUGGESTION
# --------------------------------------------------

def test_sparql(code, data_graph):
    try:
        query = prepareQuery(code)
    except Exception as error:
        return {"parses": False, "error": str(error)[:300]}

    try:
        rows = list(data_graph.query(query))
    except Exception as error:
        return {"parses": True, "runs": False, "error": str(error)[:300]}

    return {
        "parses": True,
        "runs": True,
        "problems_found": len(rows),
        "examples": [
            " | ".join(str(value) for value in row)[:200]
            for row in rows[:3]
        ],
    }


def test_shacl(code, data_graph):
    shapes = Graph()
    try:
        shapes.parse(data=SHACL_PREFIXES + code, format="turtle")
    except Exception as error:
        return {"parses": False, "error": str(error)[:300]}

    try:
        conforms, _, report_text = validate(
            data_graph,
            shacl_graph=shapes,
            inference="none",
            abort_on_first=False,
        )
    except Exception as error:
        return {"parses": True, "runs": False, "error": str(error)[:300]}

    return {
        "parses": True,
        "runs": True,
        "conforms": bool(conforms),
        "report_excerpt": "" if conforms else report_text[:400],
    }


# --------------------------------------------------
# REPORT
# --------------------------------------------------

def write_report(suggestions):
    lines = [
        "# LLM-suggested QC constraints",
        "",
        f"Model: {MODEL}. Each suggestion was tested on "
        "`generated/accepted_mappings.ttl`. Review each one and copy the "
        "useful ones into `shapes/` or `queries/`.",
        "",
    ]

    for number, item in enumerate(suggestions, start=1):
        test = item["test"]

        if not test.get("parses"):
            status = "Does not parse"
        elif not test.get("runs"):
            status = "Parses but fails to run"
        elif item["kind"] == "sparql":
            status = f"Runs: {test['problems_found']} problem(s) found"
        else:
            status = "Runs: " + (
                "mapping file conforms" if test["conforms"]
                else "violations found"
            )

        lines += [
            f"## {number}. {item['name']} ({item['kind'].upper()})",
            "",
            f"**Purpose:** {item['purpose']}",
            "",
            f"**Automatic test:** {status}",
            "",
        ]

        if test.get("error"):
            lines += [f"Error: `{test['error']}`", ""]
        for example in test.get("examples", []):
            lines.append(f"- `{example}`")
        if test.get("examples"):
            lines.append("")
        if test.get("report_excerpt"):
            lines += ["```", test["report_excerpt"], "```", ""]

        language = "sparql" if item["kind"] == "sparql" else "turtle"
        lines += [f"```{language}", item["code"].strip(), "```", ""]
        note = REVIEW_NOTES.get(item["name"], "_not reviewed yet_")
        lines += [f"**Decision:** {note}", ""]

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.write_text("\n".join(lines), encoding="utf-8")


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():
    refresh = "--refresh" in sys.argv[1:]

    data_graph = Graph()
    data_graph.parse(MAPPING_FILE)

    if OUTPUT_FILE.exists() and not refresh:
        print("Reusing saved Gemini suggestions (use --refresh to ask again).")
        suggestions = json.loads(OUTPUT_FILE.read_text(encoding="utf-8"))
    else:
        print("Asking Gemini for QC constraint suggestions...")
        suggestions = ask_gemini(
            MAPPING_FILE.read_text(encoding="utf-8"),
            SHAPES_FILE.read_text(encoding="utf-8"),
            QUERY_FILE.read_text(encoding="utf-8"),
        )

    print(f"Suggestions: {len(suggestions)}\n")

    for item in suggestions:
        if item["kind"] == "sparql":
            item["test"] = test_sparql(item["code"], data_graph)
        else:
            item["test"] = test_shacl(item["code"], data_graph)

        test = item["test"]
        if not test.get("parses"):
            result = "does not parse"
        elif not test.get("runs"):
            result = "fails to run"
        elif item["kind"] == "sparql":
            result = f"{test['problems_found']} problem(s) found"
        else:
            result = "conforms" if test["conforms"] else "violations found"

        print(f"  [{item['kind'].upper()}] {item['name']}: {result}")

    GENERATED_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_FILE.write_text(json.dumps(suggestions, indent=2), encoding="utf-8")
    write_report(suggestions)

    print(f"\nSaved: {OUTPUT_FILE}")
    print(f"Review: {REPORT_FILE}")


# The Gemini client is created only when needed, so the cached path and
# the tests work without an API key.
client = None

if __name__ == "__main__":
    if not OUTPUT_FILE.exists() or "--refresh" in sys.argv[1:]:
        load_dotenv(ENV_FILE)
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "GEMINI_API_KEY was not found. Check the project .env file."
            )
        client = genai.Client(api_key=api_key)
    main()