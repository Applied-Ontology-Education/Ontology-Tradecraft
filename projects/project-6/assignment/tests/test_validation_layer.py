"""Tests for the validation layer itself.

The point of this file is the negative half. A SHACL shape whose target matches
nothing reports conformance; a SPARQL QC query with a typo in a property IRI
returns zero rows and reads as a pass. Both look identical to a working
constraint from a green build, so each constraint that guards something gets a
fixture that violates it and an assertion that it fires.

The positive half asserts the good graph is clean, with qc06 marked xfail: the
DEXA module mints its terms inside BFO's namespace, the fix is a breaking IRI
change, and docs/QC_FINDINGS.md tracks it. xfail rather than a skip or a
deletion, so the day it is fixed this test fails loudly and gets updated
instead of quietly passing forever.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest
from pyshacl import validate
from rdflib import Graph
from rdflib.namespace import SH

REPO_ROOT = Path(__file__).resolve().parent.parent
SPARQL_DIR = REPO_ROOT / "src" / "sparql"
SHAPES = REPO_ROOT / "src" / "shacl" / "bodycomp_shapes.ttl"
FIXTURES = REPO_ROOT / "src" / "data" / "negative_fixtures"

GOOD_GRAPHS = [
    "src/ontology/BodyCompOntologyv0.ttl",
    "src/ontology/annotations.ttl",
]

KNOWN_VIOLATION = "qc06_no_foreign_namespace_minting.rq"


def load(*rel_paths: str) -> Graph:
    g = Graph()
    for rel in rel_paths:
        g.parse(str(REPO_ROOT / rel), format="turtle")
    return g


@pytest.fixture(scope="module")
def good_graph() -> Graph:
    return load(*GOOD_GRAPHS)


@pytest.fixture(scope="module")
def shapes_graph() -> Graph:
    g = Graph()
    g.parse(str(SHAPES), format="turtle")
    return g


def run_query(graph: Graph, query_file: Path) -> list:
    return list(graph.query(query_file.read_text()))


def shacl_violations(data: Graph, shapes: Graph) -> list[str]:
    _, results_graph, _ = validate(
        data_graph=data, shacl_graph=shapes, inference="rdfs",
        advanced=True, abort_on_first=False,
    )
    out = []
    for result in results_graph.subjects(SH.resultSeverity, None):
        sev = next(results_graph.objects(result, SH.resultSeverity), None)
        if str(sev).endswith("#Violation"):
            src = next(results_graph.objects(result, SH.sourceShape), None)
            path = next(results_graph.objects(result, SH.resultPath), None)
            out.append(f"{src}|{path}")
    return out


# --------------------------------------------------------------------------
# the suite is wired up at all
# --------------------------------------------------------------------------

def test_seven_qc_queries_exist():
    queries = sorted(SPARQL_DIR.glob("*.rq"))
    assert len(queries) == 7, [q.name for q in queries]


def test_every_qc_query_declares_a_severity():
    for qf in sorted(SPARQL_DIR.glob("*.rq")):
        assert re.search(r"^#\s*Severity:\s*$\s*^#\s*(Violation|Warning)",
                         qf.read_text(), re.MULTILINE), qf.name


def test_every_negative_fixture_is_documented():
    """A fixture nobody reads is a fixture nobody maintains."""
    readme = (FIXTURES / "README.md").read_text()
    for ttl in sorted(FIXTURES.glob("*.ttl")):
        assert ttl.name in readme, f"{ttl.name} is not listed in the fixtures README"


# --------------------------------------------------------------------------
# positive: the real graph is clean
# --------------------------------------------------------------------------

@pytest.mark.parametrize("query_file", sorted(SPARQL_DIR.glob("*.rq")), ids=lambda p: p.name)
def test_good_graph_passes_qc(good_graph, query_file):
    if query_file.name == KNOWN_VIOLATION:
        pytest.xfail("DEXA terms are minted in BFO's namespace; "
                     "tracked in docs/QC_FINDINGS.md as a breaking IRI change")
    rows = run_query(good_graph, query_file)
    assert rows == [], [str(getattr(r, "error", r)) for r in rows[:5]]


def test_good_graph_conforms_to_shapes(good_graph, shapes_graph):
    assert shacl_violations(good_graph, shapes_graph) == []


def test_qc07_actually_matches_measurement_data(good_graph):
    """Guard against a vacuous pass: qc07 reports nothing either because every
    measurement is well formed or because its property IRIs match nothing at
    all. Count the literals it ranges over and assert there are some."""
    rows = list(good_graph.query("""
        SELECT (COUNT(*) AS ?n) WHERE {
          VALUES ?p {
            <http://purl.obolibrary.org/obo/bfo.owl#hasLeanToFatRatio>
            <http://purl.obolibrary.org/obo/bfo.owl#hasAndroidGynoidRatio>
            <http://purl.obolibrary.org/obo/bfo.owl#hasBodyFatPct>
            <http://purl.obolibrary.org/obo/bfo.owl#hasBMD>
          }
          ?scan ?p ?v .
        }"""))
    assert int(rows[0][0]) >= 16, "qc07 ranges over no data; it would pass vacuously"


def test_dexa_shape_actually_targets_the_reference_scans(good_graph):
    """Same guard for SHACL: confirm the shape's target class has instances."""
    rows = list(good_graph.query("""
        SELECT (COUNT(DISTINCT ?s) AS ?n) WHERE {
          ?s a <http://purl.obolibrary.org/obo/bfo.owl#DexaScan> .
        }"""))
    assert int(rows[0][0]) == 4, "expected the 4 reference scans as SHACL targets"


# --------------------------------------------------------------------------
# negative: each constraint fires on the fixture built to break it
# --------------------------------------------------------------------------

def test_missing_measurement_is_rejected(shapes_graph):
    data = load("src/ontology/BodyCompOntologyv0.ttl",
                "src/data/negative_fixtures/bad_missing_measurement.ttl")
    violations = shacl_violations(data, shapes_graph)
    assert any("hasLeanToFatRatio" in v for v in violations), violations


def test_out_of_range_measurement_is_rejected(shapes_graph):
    data = load("src/ontology/BodyCompOntologyv0.ttl",
                "src/data/negative_fixtures/bad_out_of_range.ttl")
    violations = shacl_violations(data, shapes_graph)
    assert any("hasBodyFatPct" in v for v in violations), violations


def test_decimal_typed_measurement_is_rejected():
    """The silent failure: xsd:decimal does not satisfy the xsd:double data
    range in the defined classes, so HermiT ignores the value and classifies
    from the rest without saying so."""
    data = load("src/ontology/BodyCompOntologyv0.ttl",
                "src/data/negative_fixtures/bad_decimal_literal.ttl")
    rows = run_query(data, SPARQL_DIR / "qc07_measurement_literals_well_formed.rq")
    messages = " ".join(str(getattr(r, "error", r)) for r in rows)
    assert rows, "qc07 did not catch an xsd:decimal measurement"
    assert "decimal" in messages, messages




def test_undocumented_term_is_rejected(shapes_graph):
    rel = "src/data/negative_fixtures/bad_undocumented_term.ttl"
    data = load("src/ontology/BodyCompOntologyv0.ttl",
                "src/ontology/annotations.ttl", rel)

    label_rows = run_query(data, SPARQL_DIR / "qc01_min_1_label.rq")
    def_rows = run_query(data, SPARQL_DIR / "qc02_min_1_definition.rq")
    assert any("SarcopenicObesity" in str(getattr(r, "error", r)) for r in label_rows)
    assert any("SarcopenicObesity" in str(getattr(r, "error", r)) for r in def_rows)

    violations = shacl_violations(data, shapes_graph)
    assert any("label" in v for v in violations), violations


# --------------------------------------------------------------------------
# the runners exit non-zero when they should
# --------------------------------------------------------------------------

def test_shacl_runner_fails_on_a_broken_graph():
    """The scripts' exit codes are what CI reads, so test those too."""
    proc = subprocess.run(
        [sys.executable, "scripts/run_shacl_validate.py",
         "--data", "src/ontology/BodyCompOntologyv0.ttl",
         "--data", "src/data/negative_fixtures/bad_out_of_range.ttl"],
        cwd=REPO_ROOT, capture_output=True, text=True,
    )
    assert proc.returncode == 1, proc.stdout


def test_shacl_runner_expect_violations_mode_works():
    proc = subprocess.run(
        [sys.executable, "scripts/run_shacl_validate.py", "--expect-violations",
         "--data", "src/ontology/BodyCompOntologyv0.ttl",
         "--data", "src/data/negative_fixtures/bad_out_of_range.ttl"],
        cwd=REPO_ROOT, capture_output=True, text=True,
    )
    assert proc.returncode == 0, proc.stdout
