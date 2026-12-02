"""Production Stage 11: replay Stage 10, validate asserted graphs with SPARQL,
SHACL and HermiT, then atomically publish only the resolved ABox.
No API calls, model training, source edits or inferred assertion publication.
Preflight is read-only. A failed run invalidates its report, not prior output.
Run serially with other pipeline stages stopped.
"""
from __future__ import annotations
import argparse
import time
from pathlib import Path
from collections import Counter
from rdflib import Graph, URIRef, Literal, RDF, RDFS, OWL
from rdflib.compare import isomorphic
import generate_candidate_axioms as s4
import merge_and_reason as s8
import generate_knowledge_graph as s9
import generate_qc_llm as s10

ROOT = Path(__file__).resolve().parents[1]
VERSION = 'final_validation_v4_grouped_replay'
REPORT = 'reports/final_validation_report.json'
INPUT = 'generated/final_reasoning_input.owl'
REASONED = 'generated/final_reasoned.owl'
LOG = 'reports/final_hermit.log'
SHACL_TTL = 'reports/final_shacl_report.ttl'
SHACL_TXT = 'reports/final_shacl_report.txt'
PUBLICATION = 'output/kgout.ttl'
require = s4.require


def read(root, rel):
    return s4.read(s4.safe(root, rel, rel.split('/')[0]))


def graph(root, rel):
    return s4.graph_read(s4.safe(root, rel, rel.split('/')[0]))


def publication(root):
    p = root / PUBLICATION
    require(p.resolve() == p and not p.is_symlink(), 'Unsafe final publication path')
    require(not p.exists() or p.is_file(), 'Final publication must be a file')
    return p


def snapshot(root):
    data = s10.snapshot(root)
    for rel in (s10.REPORT, s10.ABOX, s10.SHAPES, s10.QUERIES,
                s10.CONTRACT, s10.PRIMARY, s10.PREPARED, s10.CHECKPOINT, s10.UNMAPPED):
        data[rel] = s4.safe(root, rel, rel.split('/')[0]).read_bytes()
    return data


def checkpoint_plan(root, prepared):
    """Replay only the exact saved response; never invoke an API, even on error.
    Model/endpoint come from the saved request, not current shell credentials.
    """
    saved = read(root, s10.CHECKPOINT)
    require(saved['request'] == read(root, s10.PREPARED), 'Stage 10 prepared request differs from checkpoint')
    plan = s10.replay_plan(prepared, saved)
    require(plan == saved['plan'], 'Stage 10 aggregate plan differs from replay')
    s10.validate_plan(plan, prepared[4])
    return plan


def verify_artifacts(root, prepared, plan):
    """Rebuild all QC artifacts from verified Stage 9 and saved Stage 10 choices."""
    provisional, neo, context, rows, groups, base, _ = prepared
    report = read(root, s10.REPORT)
    require(report['version'] == s10.VERSION and report['status'] == 'passed_pending_stage11'
            and report['input_signature'] == base['input_signature']
            and report['shacl_pending'] is True and report['hermit_pending'] is True
            and report['publication_written'] is False,
            'Successful current Stage 10 report required')
    # compile_outputs executes every selected SPARQL query on the reconstructed
    # asserted scopes and checks the missing-type negative controls.
    resolved, shapes, queries, contract, records, counts, negative = s10.compile_outputs(prepared, plan)
    excluded = s10.exclusion_report(prepared, plan)
    require(excluded == read(root, s10.UNMAPPED), 'Unmapped record report differs from replay')
    excluded_ids = {r['record_id'] for r in excluded['records']}
    excluded_iris = {URIRef(r['individual_iri']) for r in excluded['records']}
    require(sorted(excluded_ids)==contract['excluded_record_ids']==sorted(report['unresolved_record_ids']), 'Exclusion coverage mismatch')
    require({r['record_id'] for r in records}.isdisjoint(excluded_ids) and {r['record_id'] for r in records}|excluded_ids==set(rows), 'Source partition mismatch')
    primary = {'version': s10.VERSION, 'status': 'resolved_pending_stage11',
               'input_signature': base['input_signature'], 'records': records,
               'review_decisions': plan['resolutions'], 'qc_recommendations': plan['checks'],
               'note': 'Fallback choices are new evidence-reviewed assertions, not entailments of withheld hierarchy. Original mapping evidence and metadata retained in Stage 9 report.'}
    require(primary == read(root, s10.PRIMARY), 'Classification provenance differs from replay')
    require(contract == read(root, s10.CONTRACT), 'QC validation contract differs from replay')
    require(queries == read(root, s10.QUERIES), 'SPARQL queries differ from compiled checks')
    require(isomorphic(shapes, graph(root, s10.SHAPES)), 'SHACL shapes differ from compiled constraints')
    require(isomorphic(resolved, graph(root, s10.ABOX)), 'Resolved ABox differs from replay')
    require(contract['inference'] == 'none' and contract['shacl_scope'] == 'asserted_abox_plus_asserted_tbox', 'Unexpected SHACL policy')
    require(contract['paths']['publication'] == PUBLICATION, 'Unexpected publication path')
    require(set(s10.MANDATORY) <= set(queries) and set(queries) == set(contract['checks']), 'Mandatory QC coverage mismatch')
    # Validate report counts independently from the report itself.
    fallback_count = sum(r['selection_origin'] == 'evidence_reviewed_fallback' for r in records)
    type_counts = dict(sorted(Counter(r['selected_class_iri'] for r in records).items()))
    expected_report = dict(record_count=len(rows), retained_provisional_count=len(rows)-len(groups),
                           reviewed_records=len(groups), fallback_count=fallback_count,
                           primary_type_count=len(records), mapped_record_count=len(records), excluded_record_count=len(excluded_ids), exclusion_report=s10.UNMAPPED, asserted_abox_triples=len(resolved),
                           selected_type_counts=type_counts, sparql_counts=counts,
                           negative_control_counts=negative)
    for k, v in expected_report.items():
        require(report[k] == v, 'Stage 10 report mismatch: ' + k)
    require(not any(counts.values()), 'SPARQL violations')
    # Independent exact asserted graph check, including identities, labels,
    # one domain class, no hidden predicates and no unsupported class IRIs.
    expected = Graph()
    known = s8.classes(context)
    forbidden = {URIRef(c) for c in contract['withheld_classes']} | {OWL.Thing, OWL.Nothing, OWL.NamedIndividual}
    ids = set()
    for row in contract['expected_individuals']:
        u, c = URIRef(row['iri']), URIRef(row['type'])
        require(u not in ids, 'Duplicate individual IRI: ' + str(u))
        ids.add(u)
        require(c in known and c not in forbidden, 'Unavailable primary class: ' + str(c))
        expected.add((u, RDF.type, OWL.NamedIndividual))
        expected.add((u, RDF.type, c))
        expected.add((u, RDFS.label, Literal(row['label'])))
    require(len(ids) == len(records) and set(expected) == set(resolved), 'Exact asserted ABox check failed')
    require(not any(u in excluded_iris for t in resolved for u in t), 'Excluded individual in resolved ABox')
    require({r['record_id'] for r in contract['expected_individuals']} == set(rows)-excluded_ids, 'Contract mapped record set mismatch')
    kept_provisional={t for t in provisional if t[0] not in excluded_iris}
    require(kept_provisional <= set(resolved) and len(resolved)-len(kept_provisional) == len(groups)-len(excluded_ids), 'Provisional mapping preservation failed')
    require(not any(t in forbidden for triple in resolved for t in triple if t != OWL.NamedIndividual), 'Withheld/builtin class in ABox')
    full = s4.without_headers(context, base['namespace']+'audit/stage11') + resolved
    require(not list(full.objects(None, OWL.imports)), 'Unexpected unresolved imports in final audit')
    pairs = {(URIRef(a), URIRef(b)) for a,b in contract['approved_parents']}
    new = {URIRef(c) for c in contract['new_classes']}
    result = dict(version=VERSION, status='preflight_passed', contract_version=s10.VERSION,
                  input_signature=base['input_signature'], namespace=base['namespace'],
                  record_count=len(rows), primary_assertions=len(ids), mapped_record_count=len(ids), excluded_record_count=len(excluded_ids), excluded_record_ids=sorted(excluded_ids), exclusion_report=s10.UNMAPPED, retained_provisional_count=len(rows)-len(groups),
                  reviewed_records=len(groups), fallback_count=fallback_count, selected_type_counts=type_counts,
                  abox_triples=len(resolved), tbox_triples=len(neo), new_classes=len(new),
                  reasoning_context_triples=len(full), original_ontology_preserved=True,
                  provisional_assertions_preserved=True, stage10_replay_verified=True,
                  sparql_violation_counts=counts, negative_control_counts=negative,
                  shacl_inference='none', shacl_status='pending', hermit_status='pending',
                  new_api_calls=0, model_training_runs=0, published=False)
    return resolved, neo, shapes, full, pairs, new, result


def build(root):
    prepared = s10.prepare(root)
    plan = checkpoint_plan(root, prepared)
    return verify_artifacts(root, prepared, plan)


def shacl_gate(root, data, shapes):
    try:
        from pyshacl import validate
    except ImportError as exc:
        raise RuntimeError('Install pyshacl in the active environment: python -m pip install pyshacl') from exc
    conforms, validation_graph, txt = validate(
        data_graph=data, shacl_graph=shapes, inference='none', advanced=False,
        js=False, meta_shacl=True, do_owl_imports=False, abort_on_first=False)
    s4.atomic(s4.dest(root, SHACL_TXT), str(txt).encode('utf-8'))
    require(isinstance(validation_graph, Graph), 'SHACL engine returned a validation failure; see '+SHACL_TXT)
    s4.save(s4.dest(root, SHACL_TTL), validation_graph)
    require(conforms is True, 'SHACL nonconformance; see '+SHACL_TXT)
    return {'status': 'passed', 'conforms': True, 'inference': 'none',
            'scope': 'asserted_abox_plus_asserted_tbox', 'report': SHACL_TTL, 'text_report': SHACL_TXT}


def run(root, args):
    started = time.perf_counter()
    result = {}
    dest = publication(root)
    prior = dest.read_bytes() if dest.is_file() else None
    if not args.preflight_only:
        report = s4.dest(root, REPORT)
        s4.write(report, {'version': VERSION, 'status': 'running', 'published': False})
    try:
        require(args.timeout > 0, 'Timeout must be positive')
        before = snapshot(root)
        resolved, neo, shapes, full, pairs, new, result = build(root)
        require(before == snapshot(root), 'Inputs changed during preflight')
        print(f'Stage 11 preflight PASSED: {result["record_count"]} records; {len(result["sparql_violation_counts"])} SPARQL checks; zero violations', flush=True)
        for k in ('primary_assertions', 'fallback_count', 'abox_triples', 'tbox_triples', 'reasoning_context_triples'):
            print(f'  {k}: {result[k]}', flush=True)
        if args.preflight_only:
            return result
        # All audit outputs are separate from the final publication.
        inp = s4.dest(root, INPUT); out = s4.dest(root, REASONED); log = s4.dest(root, LOG)
        for path in (out, log, s4.dest(root, SHACL_TTL), s4.dest(root, SHACL_TXT)):
            path.unlink(missing_ok=True)
        print('  Running SHACL on asserted TBox + resolved ABox (no inference)', flush=True)
        shacl = shacl_gate(root, neo+resolved, shapes)
        result.update(shacl_status='passed', shacl_validation=shacl)
        print('  SHACL PASSED', flush=True)
        command = s4.robot_command(args)
        s4.save(inp, full, 'xml')
        require(isomorphic(full, s4.graph_read(inp)), 'Reasoning input serialization mismatch')
        audited = inp.read_bytes()
        print('  Running HermiT on import-resolved ontology + resolved ABox', flush=True)
        code = s8.invoke(command, ['reason','--reasoner','hermit','--input',str(inp),
            '--output',str(out),'--axiom-generators','SubClass EquivalentClass',
            '--include-indirect','true','--remove-redundant-subclass-axioms','false',
            '--equivalent-classes-allowed','all'], log, args.timeout)
        require(code == 0 and out.is_file(), f'HermiT failed (exit {code}); see {LOG}')
        reasoned = s4.graph_read(out)
        formal = s9.verify_reasoned(reasoned, full, pairs, new, resolved)
        formal['log'] = LOG
        result.update(hermit_status='passed', formal_checks={'final_context':formal},
                      reasoned_triples=len(reasoned), unsatisfiable_checked_classes=0)
        require(before == snapshot(root) and audited == inp.read_bytes(), 'Inputs changed during validation')
        dest = publication(root)
        require((dest.read_bytes() if dest.is_file() else None) == prior, 'Final publication changed during validation')
        dest.parent.mkdir(parents=True, exist_ok=True)
        # Publish exactly the asserted resolved graph, never the reasoned graph.
        # Existing output is allowed to be from a previous run/domain.
        try:
            s4.save(dest, resolved)
            result.update(status='passed', published=True, output=PUBLICATION,
                          tbox_output='output/neomodule.ttl', reasoning_input=INPUT,
                          reasoned_output=REASONED, elapsed_seconds=time.perf_counter()-started,
                          notes=['Only asserted ABox published; no inferred types materialized.',
                                 'Excluded records are listed in output/unmapped_instances.json and are not in the published ABox.',
                                 'One primary direct domain type is a project data policy, not an OWL cardinality axiom.',
                                 'Formal and structural validation do not independently establish semantic truth of source evidence.',
                                 'Stage 3 optimization and cross-domain integration testing remain separate development work.'])
            s4.write(report, result)
        except Exception:
            if prior is None:
                dest.unlink(missing_ok=True)
            else:
                s4.atomic(dest, prior)
            raise
        print(f'Stage 11 PASSED: SHACL, SPARQL, HermiT; published {PUBLICATION}', flush=True)
        return result
    except Exception as exc:
        if not args.preflight_only:
            s4.write(report, {**result, 'version':VERSION, 'status':'failed', 'published':False,
                              'prior_publication_existed':prior is not None, 'error':str(exc),
                              'note':'Any prior publication is not authorized by this failed validation run.'})
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=ROOT)
    p.add_argument('--preflight-only', action='store_true')
    p.add_argument('--robot-jar', type=Path)
    p.add_argument('--timeout', type=int, default=900)
    args = p.parse_args()
    run(args.root.resolve(), args)


if __name__ == '__main__':
    main()
