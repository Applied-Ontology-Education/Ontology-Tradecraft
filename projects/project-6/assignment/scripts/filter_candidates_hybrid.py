# --- Project 6 step 6  (MOWL cosine + LLM ) 
# For each candidate (CCO Class, FIBO class) :
#   cosine = how close MOWL puts the two classes      (-1 to 1) from step b
#   llm    = how confident the LLM is in its relations (0 to 1) from step 3a
#   hybrid = 0.7 * cosine + 0.3 * llm
#   keep the mapping if the relation is not 'none, no disjointess, makes no cycle and hybrid >= τ  
#
# Input:  data/candidates_llm.csv              (Step 3b: relation, confidence, rationale)
#         data/mowl_scores.csv                 (Step 5: mowl_cos for each pair)
#         reports/mowl_metrics.json            (Step 5 τ)
#         reports/merged_bridge_reasoned.ttl   (labels, class tree, disjointness)
# Output: generated/accepted_mappings.ttl      (the mappings we keep)
#         data/accepted_mappings.csv           (the same mappings, for the mapping records)
#         reports/mowl_metrics.json            (adds a "hybrid" section)
#
# No LLM calls here (the answers were saved in Step 3b) and no hand mappings (answer key).
#
# Reuse: 
#   embedding_example.py            cosine on (child, parent) pairs and save report dictionary as JSON
#   augment_w_definitions.ipynb       read skos:definition for each class
#   preprocess_definitions_llm.py      ask_llm with a JSON schema
#  Project 5 filter_candidates_hybrid.py   same sections, inputs changed to CSV files

# Run from assignment folder: python scripts/filter_candidates_hybrid.py

# 1) Imports
import json
from pathlib import Path
import csv #read and write the Step 3b and Step 5 CSV files
import rdflib
from rdflib import RDF, RDFS, URIRef, OWL
from rdflib.collection import Collection #read the class lists inside owl:Alldisjointclasses
##from rdflib.namespace import SKOS
##from llm_helper import ask_llm, MODEL 

# 2) Paths and settings
BASE = Path(__file__).resolve().parent.parent      # the assignment folder
CANDIDATES = BASE / "data" / "candidates_llm.csv"
ACCEPTED = BASE / "generated" / "accepted_mappings.ttl"
ACCEPTED_CSV = BASE / "data" / "accepted_mappings.csv"
MODULE = BASE / "reports" / "merged_bridge_reasoned.ttl"
MOWL_SCORES = BASE / "data" / "mowl_scores.csv"
METRICS = BASE / "reports" / "mowl_metrics.json"

COSINE_WEIGHT = 0.7 #the cosine similarity weight in the hybrid score calculation, which determines how much influence the MOWL cosine similarity has on the final decision to keep or drop a candidate axiom. A higher weight means that the cosine similarity will have a greater impact on the hybrid score, while a lower weight means that the LLM plausibility will have more influence.
LLM_WEIGHT = 0.3 #the LLM plausibility weight in the hybrid score calculation, which determines how much influence the LLM's assessment of plausibility has on the final decision to keep or drop a candidate axiom. A higher weight means that the LLM's plausibility score will have a greater impact on the hybrid score, while a lower weight means that the MOWL cosine similarity will have more influence.

# 3) Read τ (Step 5) and the MOWL cosine for each pair
metrics = json.loads(METRICS.read_text())
TAU = metrics["tau"]
print("τ from Step 5:", TAU)

mowl = {}                                          # {(cco IRI, fibo IRI): mowl_cos}
with open(MOWL_SCORES, newline="") as f:
    for row in csv.DictReader(f): #create the dictionary
        mowl[(row["cco_iri"], row["fibo_iri"])] = float(row["mowl_cos"])
print("MOWL scores read:", len(mowl))

# 4) Read labels from the merged ontology  (for the messages to be printed)
module = rdflib.Graph()
module.parse(MODULE, format="turtle")

label_map = {}
for s, o in module.subject_objects(RDFS.label):
    label_map[str(s)] = str(o)

# BFO is inside the merged file, so its classes already have labels

##ADD BECASUE OF ACCPETED AXIMONS BEIBG IN DISJOINT CLASSES:
# 4b) Disjoint classes: no instance can be in both classes of a pair
disjoint_pairs = set()
for a, b in module.subject_objects(OWL.disjointWith):
    disjoint_pairs.add((str(a), str(b)))
    disjoint_pairs.add((str(b), str(a)))           # disjointness works both ways

# BFO  writes disjointness as groups: owl:AllDisjointClasses ( A B C ).
# This is how BFO says a person or organization (independent continuant) is never a role.
for group in module.subjects(RDF.type, OWL.AllDisjointClasses):
    members = list(Collection(module, module.value(group, OWL.members)))
    for a in members:
        for b in members:
            if a != b:
                disjoint_pairs.add((str(a), str(b)))

print("Disjoint pairs to check:", len(disjoint_pairs) // 2)

tree = rdflib.Graph()                              # the module's subclass tree ...
for s, o in module.subject_objects(RDFS.subClassOf):
    tree.add((s, RDFS.subClassOf, o))              # ... plus each axiom we accept (6d)    

 

# 5) What we ask the LLM: nothing in Project 6.
#    The relation, confidence and rationale were saved by Step 3b in candidates_llm.csv.


# 6) Read the candidates and score each (sub, super) pair
with open(CANDIDATES, newline="") as f:
    candidates = list(csv.DictReader(f))
print("Candidates read:", len(candidates))

accepted = rdflib.Graph()                          # the axioms we keep
accepted.bind("cco", "https://www.commoncoreontologies.org/")
accepted_rows = []                                 # the same mappings, as CSV rows

total = 0                                          # counters for the report
scored = 0
kept = 0
llm_helped = 0
clashed = 0
none_skipped = 0
in_module = 0
no_score = 0
cycles = 0

for row in candidates:
    total += 1
    cco = URIRef(row["cco_iri"])
    fibo = URIRef(row["fibo_iri"])
    relation = row["relation"]
    if relation == "superclass_of":                # the CSV reads CCO -> FIBO
        sub, sup = fibo, cco
    else:                                          # subclass_of or equivalent (or none)
        sub, sup = cco, fibo
    sub_name = label_map.get(str(sub), str(sub))
    sup_name = label_map.get(str(sup), str(sup))
    if relation == "equivalent":
        axiom = sub_name + " EquivalentTo " + sup_name
    else:
        axiom = sub_name + " SubClassOf " + sup_name

    # 6a) Skip what we cannot score
    if relation == "none":                         # the LLM found no relation, so there is no axiom to score
        none_skipped += 1
        continue
    if (sub, RDFS.subClassOf, sup) in module: #skip axioms already in the module, as they have already been accepted and do not need to be re-evaluated. This prevents unnecessary scoring and ensures that we only evaluate new candidate axioms that are not already part of the ontology.
        print("  skipped (already in module):", axiom)
        in_module += 1
        continue
        # every class above sub (and sub itself), every class above sup (and sup itself)
    sub_up = [str(c) for c in tree.transitive_objects(sub, RDFS.subClassOf)] #childs current lineage
    sup_up = [str(c) for c in tree.transitive_objects(sup, RDFS.subClassOf)] #proposed parents lineage
    clash = None
    for a in sub_up:
        for b in sup_up: #check every possible combination of the subclass's lineage and the proposed superclass's lineage to see if any pair of classes are disjoint. If a disjoint pair is found, it indicates that the proposed axiom would create a logical inconsistency in the ontology, as it would imply that an instance could belong to two disjoint classes. This check helps maintain the integrity of the ontology by preventing the acceptance of axioms that would violate disjointness constraints.
            if (a, b) in disjoint_pairs:
                clash = label_map.get(a, a) + " disjointWith " + label_map.get(b, b)
    if clash is not None:                          # sub would be under two disjoint classes. log the clash and print a message indicating that the axiom is being skipped due to the clash with the disjoint classes. This prevents the acceptance of axioms that would create logical inconsistencies in the ontology.
        print("  skipped (clashes with " + clash + "):", axiom)
        clashed += 1 #count how many axioms were skipped due to clashes with disjoint classes.
        continue                                   # NEW: Project 5 counted the clash but still scored the axiom
    if relation != "equivalent" and sub in tree.transitive_objects(sup, RDFS.subClassOf):
        print("  skipped (would make a cycle):", axiom)   # sup is already below sub
        cycles += 1
        continue
    key = (row["cco_iri"], row["fibo_iri"])
    if key not in mowl:
        print("  skipped (no MOWL score):", axiom)
        no_score += 1
        continue

# 6b) MOWL cosine, already computed in Step 5 (mowl_scores.csv)
    #close to 1 means the two classes are close in the embedding space, which suggests that they are semantically similar and that the proposed subclass-superclass relationship is likely to be valid. A cosine similarity close to 0 indicates that the classes are orthogonal or unrelated in the embedding space, suggesting that the proposed relationship may not be appropriate. A negative cosine similarity would indicate that the classes are diametrically opposed in the embedding space, which would strongly suggest that the proposed relationship is invalid. In this context, we expect values between 0 and 1, as we are interested in how closely related the subclass and superclass are based on their embeddings.
    #close to -1 means the two classes are diametrically opposed in the embedding space, which would strongly suggest that the proposed relationship is invalid. In this context, we expect values between 0 and 1, as we are interested in how closely related the subclass and superclass are based on their embeddings.
    #clsoe to 0 indicates that the classes are orthogonal or unrelated in the embedding space, suggesting that the proposed relationship may not be appropriate. In this context, we expect values between 0 and 1, as we are interested in how closely related the subclass and superclass are based on their embeddings.

    cos = mowl[key]
  

        # 6c) LLM confidence, saved by Step 3b (no new LLM call)
    llm = float(row["confidence"])
    llm = min(1.0, max(0.0, llm))                  # keep it in 0..1 (clamp, as in embedding_example.py)

#LLM Plausibility supports the capture of nuanced judgments, based on the defiintions/comments about the proposed axiom's validity, which may not be fully captured by a sparse ontology. 
# By combining the LLM's assessment with MOWL cosine similarity in a weighted manner, we can create a more robust and comprehensive evaluation of the candidate axiom, taking into account both the semantic similarity of the classes and the LLM's reasoning based on their definitions.

    # 6d) Hybrid score and decision
    hybrid = COSINE_WEIGHT * cos + LLM_WEIGHT * llm
    scored += 1
    if hybrid >= TAU: #acceptance threshold for the hybrid score. 
        print(f"  KEEP  hybrid={hybrid:.3f}  cos={cos:.3f}  llm={llm:.2f}  {axiom}")
        if relation == "equivalent":
            accepted.add((sub, OWL.equivalentClass, sup))
            tree.add((sup, RDFS.subClassOf, sub))  # equivalent = subclass both ways
        else:
            accepted.add((sub, RDFS.subClassOf, sup))
        tree.add((sub, RDFS.subClassOf, sup))      # later pairs are checked against it too
        accepted_rows.append({"cco_iri": row["cco_iri"], "cco_label": row["cco_label"],
                              "fibo_iri": row["fibo_iri"], "fibo_label": row["fibo_label"],
                              "relation": relation, "mowl_cos": round(cos, 3), "confidence": llm,
                              "hybrid": round(hybrid, 3), "rationale": row["rationale"]})
        kept += 1
        if cos < TAU:                              # cosine alone would have dropped it
            llm_helped += 1 #determines the LLM's contribution, even though the MOWL cosine similarity alone would have rejected them. This metric helps quantify the added value of incorporating the LLM's assessment into the hybrid scoring process, demonstrating how the LLM can help identify plausible axioms that may not be captured by the MOWL cosine similarity alone.
    else:
        print(f"  drop  hybrid={hybrid:.3f}  cos={cos:.3f}  llm={llm:.2f}  {axiom}")
    print("        LLM reason:", row["rationale"])


# 7) Save the accepted axioms
ACCEPTED.parent.mkdir(exist_ok=True)               # make generated/ if it is not there yet
accepted.serialize(ACCEPTED, format="turtle")

columns = ["cco_iri", "cco_label", "fibo_iri", "fibo_label", "relation",
           "mowl_cos", "confidence", "hybrid", "rationale"]
with open(ACCEPTED_CSV, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=columns)
    writer.writeheader()
    writer.writerows(accepted_rows)

# 8) Add the hybrid results to mowl_metrics.json (report format from section 13 of embedding_example.py)
if kept > 0:
    contribution = llm_helped / kept
else:
    contribution = 0.0                             # nothing kept: avoid dividing by zero

metrics["hybrid"] = {
    "cosine_weight": COSINE_WEIGHT,
    "llm_weight": LLM_WEIGHT,
    "tau": TAU,
    "llm_answers_from": "data/candidates_llm.csv",
    "candidates": total,
    "scored": scored,
    "accepted": kept,
    "skipped_none": none_skipped,
    "skipped_in_module": in_module,
    "skipped_disjoint": clashed,
    "skipped_cycle": cycles,
    "skipped_no_score": no_score,
    "llm_contribution_rate": round(contribution, 3),
    "llm_contribution_rule": "share of accepted mappings whose cosine alone is below tau",
}
METRICS.write_text(json.dumps(metrics, indent=2))

print(f"\nCandidates: {total}  scored: {scored}  accepted: {kept}  skipped (disjoint): {clashed}")
print(f"Skipped: none {none_skipped}  in module {in_module}  cycle {cycles}  no score {no_score}")
print("Check - every candidate counted once:",
      total == scored + none_skipped + in_module + clashed + cycles + no_score)
print(f"LLM contribution rate: {contribution:.1%}")
print("Saved:", ACCEPTED)
print("Saved:", ACCEPTED_CSV)
print("Saved:", METRICS)