#!/usr/bin/env python3
"""Build src/ontology/annotations.ttl -- labels and definitions for every
locally minted term that lacked them.

WHY A SEPARATE FILE. BodyCompOntologyv0.ttl is loaded verbatim by
backend/app/reasoner.py to serve the live /classify endpoint. Annotations carry
no logical content -- rdfs:label and skos:definition change no entailment -- but
editing a 4,715-line Protege export by hand to add 82 of them is a needless risk
to a working classifier. They go in an additive module instead, which the QC and
SHACL layers load alongside the ontology and the reasoner never sees.

WHY THE IRIs LOOK WRONG. Every term here is addressed at
http://purl.obolibrary.org/obo/bfo.owl#<Name>, inside BFO's own namespace. That
is where the DEXA module actually minted them, which qc06 reports as a
violation. Annotations have to attach to the terms as they exist today, so this
file follows the defect rather than pre-empting the fix. See docs/QC_FINDINGS.md
for the migration.

HOW THE TEXT WAS PRODUCED. The 26 base concepts are authored individually. The
42 age-sex band leaves are composed from their parent concept plus their band,
because they ARE compositional -- SkinnyFatExpressedYoungAdultFemale is exactly
SkinnyFatExpressed restricted to one sex and one age band, and writing 42
bespoke paragraphs would invent distinctions the axioms do not make. Every
definition states the clinical reading, not the threshold arithmetic: the
arithmetic is already in the equivalentClass axiom and would go stale here.
"""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT = REPO_ROOT / "src" / "ontology" / "annotations.ttl"
NS = "http://purl.obolibrary.org/obo/bfo.owl#"

AGE_BANDS = {
    "YoungAdult": ("young adult", "aged 18 to 39"),
    "MiddleAged": ("middle-aged adult", "aged 40 to 59"),
    "OlderAdult": ("older adult", "aged 60 or over"),
}
SEXES = {"Female": "female", "Male": "male"}

# --- authored: the base concepts -------------------------------------------
BASE: dict[str, tuple[str, str]] = {
    # structural
    "Person": ("person",
        "A human being considered as the bearer of body-composition measurements. A BFO object: a material, independent continuant, which is why no classification result may be typed directly onto it without breaking BFO's independent/dependent continuant disjointness."),
    "Female": ("female person",
        "A person whose recorded sex is female. Sex is modelled as a subclass rather than a data property because every threshold in this ontology is sex-stratified, and subclassing lets the defined classes branch on it."),
    "Male": ("male person",
        "A person whose recorded sex is male. Modelled as a subclass for the same reason as female person: the thresholds differ by sex throughout."),
    "DexaScan": ("DEXA scan",
        "An information artifact recording the body-composition measurements produced by one dual-energy X-ray absorptiometry examination of one person: regional and whole-body fat and lean mass, the ratios derived from them, and bone mineral density."),
    "ClassificationResult": ("classification result",
        "The outcome of applying this ontology's defined classes to a person's measurements. Deliberately not placed under a BFO branch: see docs/design.md section 3. A result is conceptually a quality or disposition inhering in the person, but because the defined classes type the person directly, rooting results under BFO's specifically dependent continuant would make every individual unsatisfiable."),
    "Recommendation": ("recommendation",
        "A course of action indicated by a person's classification. Recommendations are asserted alongside a classification for presentation; they are not themselves clinical advice and carry no dosing, timing or intervention detail."),
    # recommendations
    "BuildMuscle": ("build muscle recommendation",
        "A recommendation to increase lean mass, indicated when the lean-to-fat ratio falls below the healthy floor for the person's age and sex."),
    "LoseFat": ("lose fat recommendation",
        "A recommendation to reduce fat mass, indicated when body-fat percentage is elevated for the person's age and sex."),
    "IncreaseBoneDensity": ("increase bone density recommendation",
        "A recommendation to address low bone mineral density, indicated when BMD falls below the healthy threshold."),
    "Sustain": ("sustain recommendation",
        "A recommendation to maintain current body composition, indicated when no phenotype, risk or bone-density finding calls for change."),
    # bone density
    "BoneDensityStatus": ("bone density status",
        "A classification of a person's bone mineral density as healthy or unhealthy, entailed from the BMD value recorded on their scan."),
    "HealthyBoneDensity": ("healthy bone density",
        "A bone density status entailed when bone mineral density is at or above the healthy threshold."),
    "UnhealthyBoneDensity": ("unhealthy bone density",
        "A bone density status entailed when bone mineral density falls below the healthy threshold. Not a diagnosis of osteopenia or osteoporosis, which are defined against a T-score relative to a reference population rather than against a raw BMD value."),
    # phenotype
    "BodyCompositionPhenotype": ("body composition phenotype",
        "A classification of how a person's fat and lean mass are distributed, entailed from the ratios recorded on their DEXA scan rather than from weight or BMI alone."),
    "SkinnyFat": ("skinny fat",
        "The parent of the skinny-fat phenotypes: a body composition in which fat is distributed centrally and lean mass is low relative to fat, in a person whose total weight and BMI may be unremarkable."),
    "SkinnyFatExpressed": ("skinny fat, expressed",
        "A skinny-fat phenotype in which the central fat distribution is accompanied by a lean-to-fat ratio below the healthy floor for the person's age and sex. The metabolically expressed form: the predisposition is being realised."),
    "SkinnyFatNonExpressed": ("skinny fat, non-expressed",
        "A skinny-fat phenotype in which the central fat distribution is present but the lean-to-fat ratio is at or above the healthy floor for the person's age and sex. The predisposition is present without being metabolically realised, which is the conceptual reason phenotype reads as a disposition."),
    "ClinicalPolygenicLipodystrophy": ("clinical polygenic lipodystrophy",
        "A phenotype entailed when both the android-to-gynoid ratio and the trunk-to-leg ratio exceed their cut points: fat is stored centrally and in the trunk in preference to the limbs. Named for the pattern it resembles; the ontology asserts nothing about genotype in entailing it."),
    "Obese": ("obese body composition",
        "A phenotype entailed when elevated body-fat percentage and an unhealthy lean-to-fat ratio occur without the central-dominant android-to-gynoid pattern that distinguishes the skinny-fat and lipodystrophy phenotypes."),
    "Fit": ("fit body composition",
        "A phenotype entailed when the lean-to-fat ratio is at or above the healthy floor and the fat-distribution ratios are within their optimal bands for the person's age and sex."),
    # risk
    "DiseaseRisk": ("cardiometabolic disease risk",
        "A tier of cardiometabolic disease risk entailed from a person's body-composition ratios through a strict priority cascade: lean-to-fat ratio is primary, android-to-gynoid ratio second, body-fat percentage the tiebreaker. Not a probability and not a validated risk score."),
    "HighCardiometabolicRisk": ("high cardiometabolic risk",
        "The risk tier entailed when the lean-to-fat ratio falls below the high-risk cutoff, or when it sits in the moderate band together with an elevated android-to-gynoid ratio."),
    "ModerateCardiometabolicRisk": ("moderate cardiometabolic risk",
        "The risk tier entailed when the lean-to-fat ratio sits in the moderate band, or when it is healthy but the android-to-gynoid ratio is elevated. Defined by positive conditions rather than as 'not high', because under the open-world assumption a reasoner cannot prove a negation."),
    "OptimalCardiometabolicRisk": ("optimal cardiometabolic risk",
        "The risk tier entailed when the lean-to-fat ratio is healthy, the android-to-gynoid ratio is within its optimal band, and body-fat percentage is in its optimal range. All three must hold."),
}

SEX_VARIANT_PARENTS = {"ClinicalPolygenicLipodystrophy"}

# --- authored: properties ---------------------------------------------------
PROPS: dict[str, tuple[str, str]] = {
    "hasAge": ("has age",
        "The person's age in whole years at the time of the scan. Declared functional: without functionality the open-world assumption prevents the reasoner from committing an individual to an age-banded leaf class, since it cannot rule out an unstated second age."),
    "hasBMD": ("has bone mineral density",
        "Bone mineral density in grams per square centimetre, as reported by the scan."),
    "hasBMI": ("has body mass index",
        "Body mass index in kilograms per square metre. Recorded for completeness and deliberately not used by any phenotype definition: the phenotypes exist because BMI misses central fat distribution."),
    "hasBodyFatPct": ("has body fat percentage",
        "Whole-body fat mass as a percentage of total mass. The tiebreaker in the risk cascade, never the primary signal."),
    "hasLeanToFatRatio": ("has lean-to-fat ratio",
        "Lean mass divided by fat mass. The primary signal in both the phenotype definitions and the risk cascade, and the quantity whose healthy floor is stratified by age and sex."),
    "hasAndroidGynoidRatio": ("has android-to-gynoid ratio",
        "Android-region body-fat percentage divided by gynoid-region body-fat percentage: how strongly fat is stored centrally rather than around the hips. Computed from fat percentages, not from fat masses, which halve the scale."),
    "hasTrunkToLegRatio": ("has trunk-to-leg ratio",
        "Trunk fat divided by leg fat. Used together with the android-to-gynoid ratio to separate clinical polygenic lipodystrophy from the skinny-fat phenotypes."),
    "hasTotalFatLbs": ("has total fat mass in pounds",
        "Whole-body fat mass in pounds, as reported by the scan."),
    "hasLeanMassLbs": ("has lean mass in pounds",
        "Whole-body lean soft-tissue mass in pounds, as reported by the scan."),
    "hasBodyCompositionAssessment": ("has body composition assessment",
        "Relates a person to a DEXA scan of that person. The reasoner classifies one scan at a time: because the measurement properties are functional, attaching two scans to one person asserts two values for the same quantity and the ontology becomes inconsistent. Longitudinal comparison belongs outside the reasoner."),
    "hasBodyCompositionPhenotype": ("has body composition phenotype",
        "Relates a person to their entailed body-composition phenotype. Present for querying; the phenotype is reached by the reasoner typing the person, not by asserting this property."),
    "hasDiseaseRisk": ("has cardiometabolic disease risk",
        "Relates a person to their entailed cardiometabolic risk tier."),
    "hasBoneDensityStatus": ("has bone density status",
        "Relates a person to their entailed bone density status."),
    "hasRecommendation": ("has recommendation",
        "Relates a person to a recommendation indicated by their classification."),
}


def split_band(name: str):
    """SkinnyFatExpressedYoungAdultFemale -> (SkinnyFatExpressed, YoungAdult, Female)"""
    for sex in SEXES:
        if not name.endswith(sex):
            continue
        stem = name[: -len(sex)]
        for band in AGE_BANDS:
            if stem.endswith(band):
                return stem[: -len(band)], band, sex
        if stem in SEX_VARIANT_PARENTS:
            return stem, None, sex
    return None, None, None


def escape(s: str) -> str:
    return s.replace("\\", "\\\\").replace('"', '\\"')


def main() -> int:
    import csv
    rows = list(csv.DictReader((REPO_ROOT / "src" / "data" / "unannotated_terms.csv").open()))
    terms = [r["local_name"] for r in rows if r["iri"].startswith(NS)]

    out: list[str] = []
    unresolved: list[str] = []
    composed = 0
    for name in sorted(terms):
        if name in BASE:
            label, definition = BASE[name]
        elif name in PROPS:
            label, definition = PROPS[name]
        else:
            parent, band, sex = split_band(name)
            if parent not in BASE:
                unresolved.append(name)
                continue
            parent_label, parent_def = BASE[parent]
            sex_word = SEXES[sex]
            if band:
                band_label, band_phrase = AGE_BANDS[band]
                label = f"{parent_label} ({sex_word} {band_label})"
                definition = (f"{parent_def} This is the leaf class for a {sex_word} person "
                              f"{band_phrase}, whose thresholds differ from those of other "
                              f"age and sex bands.")
            else:
                label = f"{parent_label} ({sex_word})"
                definition = (f"{parent_def} This is the leaf class for a {sex_word} person, "
                              f"whose trunk-to-leg cut point differs by sex.")
            composed += 1
        out.append(
            f'<{NS}{name}>\n'
            f'    rdfs:label "{escape(label)}"@en ;\n'
            f'    skos:definition "{escape(definition)}"@en .\n'
        )

    if unresolved:
        print("UNRESOLVED (no authored base and not decomposable):")
        for u in unresolved:
            print("   ", u)
        return 1

    header = (
        "# Labels and textual definitions for the locally minted terms of\n"
        "# BodyCompOntologyv0.ttl. Generated by scripts/build_annotations.py --\n"
        "# edit the authored text in that script, not this file.\n"
        "#\n"
        "# Additive and logically inert: rdfs:label and skos:definition change no\n"
        "# entailment, so the live /classify reasoner is unaffected. It never loads\n"
        "# this file; the SPARQL QC and SHACL layers do.\n"
        "#\n"
        "# The IRIs sit in BFO's namespace because that is where the DEXA module\n"
        "# minted its terms (qc06 reports this). Annotations must attach to the\n"
        "# terms as they are; see docs/QC_FINDINGS.md for the migration.\n\n"
        "@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .\n"
        "@prefix skos: <http://www.w3.org/2004/02/skos/core#> .\n"
        "@prefix owl:  <http://www.w3.org/2002/07/owl#> .\n"
        "@prefix rdf:  <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .\n\n"
        "skos:definition rdf:type owl:AnnotationProperty .\n\n"
    )
    OUT.write_text(header + "\n".join(out))
    print(f"{len(out)} term(s) annotated -> {OUT.relative_to(REPO_ROOT)}")
    print(f"  authored base concepts: {len(out) - composed}")
    print(f"  composed band leaves:   {composed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
