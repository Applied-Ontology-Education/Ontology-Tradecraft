#!/usr/bin/env python3
"""Run HermiT over the ontology and check the entailments this project claims.

Two things only a reasoner can answer:

1. The ontology is logically consistent.
2. The four reference individuals still classify exactly as docs/design.md says
   they do, so a threshold edited in one place cannot silently reclassify
   someone.

Run it with:

    python scripts/check_consistency.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import rdflib
from owlready2 import World, sync_reasoner_hermit
from owlready2.base import OwlReadyInconsistentOntologyError

REPO_ROOT = Path(__file__).resolve().parent.parent

BFO_OWL = REPO_ROOT / "imports" / "bfo.owl"
DEXA_TTL = REPO_ROOT / "src" / "ontology" / "BodyCompOntologyv0.ttl"

BC_NS = "http://purl.obolibrary.org/obo/bfo.owl#"

# From README.md's reference table. These are entailments, not assertions.
EXPECTED = {
    "person_01": ("SkinnyFatExpressedYoungAdultFemale",
                  "HighCardiometabolicRiskYoungAdultFemale", "UnhealthyBoneDensity"),
    "person_02": ("ObeseYoungAdultFemale",
                  "HighCardiometabolicRiskYoungAdultFemale", "HealthyBoneDensity"),
    "person_03": ("ClinicalPolygenicLipodystrophyFemale",
                  "HighCardiometabolicRiskMiddleAgedFemale", "UnhealthyBoneDensity"),
    "person_04": ("SkinnyFatNonExpressedMiddleAgedMale",
                  "ModerateCardiometabolicRiskMiddleAgedMale", "HealthyBoneDensity"),
}


def as_rdfxml(*ttl_paths: Path) -> str:
    """owlready2 has no Turtle parser; merge the sources and convert once."""
    g = rdflib.Graph()
    for p in ttl_paths:
        g.parse(str(p), format="turtle")
    tmp = tempfile.NamedTemporaryFile(suffix=".owl", delete=False, prefix="bodycomp_check_")
    g.serialize(destination=tmp.name, format="xml")
    return tmp.name


def load(*ttl_paths: Path):
    world = World()
    world.get_ontology(f"file://{BFO_OWL}").load()
    onto = world.get_ontology(f"file://{as_rdfxml(*ttl_paths)}").load()
    return world, onto


def inferred_names(individual) -> set[str]:
    return {c.name for c in individual.INDIRECT_is_a if hasattr(c, "name")}


def check_dexa() -> list[str]:
    print("1. DEXA ontology — consistency and reference entailments")
    failures: list[str] = []
    world, _ = load(DEXA_TTL)
    try:
        sync_reasoner_hermit(world, infer_property_values=False, debug=0)
    except OwlReadyInconsistentOntologyError:
        print("   FAIL: ontology is inconsistent")
        return ["DEXA ontology inconsistent"]
    print("   consistent")

    for person_name, expected in EXPECTED.items():
        ind = world[BC_NS + person_name]
        if ind is None:
            failures.append(f"{person_name} not found in ontology")
            print(f"   FAIL {person_name}: individual not found")
            continue
        names = inferred_names(ind)
        missing = [e for e in expected if e not in names]
        if missing:
            failures.append(f"{person_name} missing entailment(s): {missing}")
            print(f"   FAIL {person_name}: expected {missing}, not entailed")
        else:
            print(f"   OK   {person_name}: {expected[0]} / {expected[1]} / {expected[2]}")
    return failures


def main() -> int:
    print()
    failures = check_dexa()
    print()
    if failures:
        print(f"{len(failures)} failure(s):")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("All reasoner checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
