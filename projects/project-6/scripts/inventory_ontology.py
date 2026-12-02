"""Stage 2: manifest-driven, offline ontology inventory. No writes to src or imports."""
import argparse
import json
from collections import defaultdict
from pathlib import Path
from rdflib import Graph, RDF, RDFS, OWL, SKOS, URIRef, Literal, BNode

ROOT = Path(__file__).resolve().parent.parent
# Published CCO distribution identity, not a domain or filename assumption.
CCO = 'https://www.commoncoreontologies.org/'
BUNDLE = URIRef(CCO + 'CommonCoreOntologiesMerged')
CCO_MODULES = {'AgentOntology','ArtifactOntology','CurrencyUnitOntology','EventOntology',
    'ExtendedRelationOntology','FacilityOntology','GeospatialOntology','InformationEntityOntology',
    'QualityOntology','TimeOntology','UnitsOfMeasureOntology','AllCoreOntology'}

def iris(graph, subject, predicate):
    return sorted({str(v) for v in graph.objects(subject, predicate)
                   if isinstance(v, URIRef)})


def literals(graph, subject, predicate):
    return sorted({str(v) for v in graph.objects(subject, predicate)
                   if isinstance(v, Literal)})


def declared(graph, kind):
    return {s for s in graph.subjects(RDF.type, kind)
            if isinstance(s, URIRef)}


def ontology_ids(graph):
    return declared(graph, OWL.Ontology)


def read_graph(path):
    formats = {'.ttl': 'turtle', '.rdf': 'xml', '.owl': 'xml', '.nt': 'nt'}
    return Graph().parse(path, format=formats[path.suffix.lower()])


def ancestors(graph, cls):
    visited = {cls}
    pending = list(graph.objects(cls, RDFS.subClassOf))
    result = set()
    while pending:
        parent = pending.pop()
        if not isinstance(parent, URIRef) or parent in visited:
            continue
        visited.add(parent)
        result.add(str(parent))
        pending.extend(graph.objects(parent, RDFS.subClassOf))
    return sorted(result)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    tmp.replace(path)


def content(graph):
    headers = ontology_ids(graph)
    return {t for t in graph if t[0] not in headers}


def main(root):
    manifest = json.loads((root/'generated/input_manifest.json').read_text(encoding='utf-8'))
    require(manifest['version']=='input_manifest_v1' and manifest['source_read_only'] is True, 'Invalid Stage 1 manifest')
    source_path = (root/manifest['module']['path']).resolve()
    require(source_path.parent == (root/'src').resolve() and source_path.suffix.lower()=='.ttl', 'Invalid module path')
    require({p.resolve() for p in (root/'src').iterdir() if p.is_file() and p.suffix.lower()=='.ttl'} == {source_path}, 'Source TTL discovery changed; rerun Stage 1')
    source = read_graph(source_path)
    require(len(ontology_ids(source))==1, 'Expected one named source ontology')
    source_id = next(iter(ontology_ids(source)))
    require(str(source_id)==manifest['module']['ontology_iri'] and len(source)==manifest['module']['rdf_triples'], 'Module differs from Stage 1 manifest')
    imports_dir = root/'imports'
    paths = sorted(p for p in imports_dir.rglob('*') if p.is_file() and p.suffix.lower() in {'.ttl','.owl','.rdf','.nt'})
    graphs = {p:read_graph(p) for p in paths}
    index = defaultdict(set)
    for path, graph in graphs.items():
        for oid in ontology_ids(graph):
            for alias in [str(oid)] + iris(graph,oid,OWL.versionIRI):
                index[alias].add(path)
    source_versions = iris(source,source_id,OWL.versionIRI)
    bundles = [p for p,g in graphs.items() if BUNDLE in ontology_ids(g)]
    require(len(bundles)<=1, 'Multiple CCO merged distributions; retain one compatible release')
    bundle = bundles[0] if bundles else None
    bundle_versions = iris(graphs[bundle],BUNDLE,OWL.versionIRI) if bundle else []
    release = bundle_versions[0].rsplit('/',1)[0] if len(bundle_versions)==1 else None
    # The merged distribution explicitly describes its contents as CCO plus BFO.
    # Use its release metadata to cover standard module imports; never alias arbitrary IRIs.
    bundle_bfo = set()
    if bundle:
        import re
        for info in literals(graphs[bundle],BUNDLE,OWL.versionInfo):
            bundle_bfo.update(re.findall(r'Depends on (https?://[^,\s]+)',info))
    def standard_module(iri):
        return iri.startswith(CCO) and (iri[len(CCO):] in CCO_MODULES or
            (release is not None and iri.rsplit('/',1)[0]==release and iri.rsplit('/',1)[-1] in CCO_MODULES))
    if bundle and standard_module(str(source_id)):
        require(release and len(source_versions)==1 and source_versions[0].rsplit('/',1)[0]==release, 'Source CCO module and bundle release mismatch')
    loaded=set(); resolved=set(); covered=set(); unresolved=set(); audit=[]
    source_imports=iris(source,source_id,OWL.imports)
    pending=list(source_imports); seen=set()
    if bundle:
        loaded.add(bundle)
        pending.extend(iris(graphs[bundle],BUNDLE,OWL.imports))
    while pending:
        iri=pending.pop(0)
        if iri in seen: continue
        seen.add(iri)
        if iri==str(source_id) or iri in source_versions:
            resolved.add(iri); audit.append({'iri':iri,'mode':'source','file':source_path.relative_to(root).as_posix()}); continue
        if bundle and (standard_module(iri) or iri in bundle_bfo):
            # Refuse explicitly versioned CCO dependencies from another release.
            covered.add(iri); audit.append({'iri':iri,'mode':'declared_CCO_bundle_coverage','file':bundle.relative_to(root).as_posix()}); continue
        matches=index.get(iri,set())
        require(len(matches)<=1, 'Ambiguous local import: '+iri)
        if not matches:
            unresolved.add(iri); continue
        path=next(iter(matches)); resolved.add(iri)
        audit.append({'iri':iri,'mode':'exact_ontology_or_version_IRI','file':path.relative_to(root).as_posix()})
        if path not in loaded:
            loaded.add(path)
            for oid in ontology_ids(graphs[path]): pending.extend(iris(graphs[path],oid,OWL.imports))
    reference=Graph()
    for path in sorted(loaded):
        for t in graphs[path]: reference.add(t)
    # Compare only ground source triples; blank-node structures are preserved, not claimed verified by set equality.
    ground={t for t in content(source) if not any(isinstance(v,BNode) for v in t)}
    verified=len(ground.intersection(reference))
    merged = Graph()
    origins = defaultdict(set)
    for path, graph in [(source_path, source)] + [(path, graphs[path]) for path in sorted(loaded)]:
        for triple in graph:
            merged.add(triple)
        for kind in (OWL.Class, OWL.ObjectProperty, OWL.DatatypeProperty, OWL.AnnotationProperty):
            for entity in declared(graph, kind):
                origins[entity].add(path.relative_to(root).as_posix())

    def describe(entity):
        return {
            'iri': str(entity),
            'labels': literals(merged, entity, RDFS.label),
            'alternative_labels': literals(merged, entity, SKOS.altLabel),
            'definitions': literals(merged, entity, SKOS.definition),
            'comments': literals(merged, entity, RDFS.comment),
            'declaration_sources': sorted(origins[entity]),
            'in_source_module': any((entity, RDF.type, kind) in source for kind in (OWL.Class, OWL.ObjectProperty, OWL.DatatypeProperty, OWL.AnnotationProperty)),
        }

    classes = []
    for cls in sorted(declared(merged, OWL.Class), key=str):
        item = describe(cls)
        item.update(direct_superclasses=iris(merged, cls, RDFS.subClassOf),
                    named_ancestors=ancestors(merged, cls),
                    anonymous_superclass_count=sum(not isinstance(v, URIRef) for v in merged.objects(cls, RDFS.subClassOf)))
        classes.append(item)

    def properties(kind):
        result = []
        for prop in sorted(declared(merged, kind), key=str):
            item = describe(prop)
            item.update(domains=iris(merged, prop, RDFS.domain),
                        ranges=iris(merged, prop, RDFS.range),
                        direct_superproperties=iris(merged, prop, RDFS.subPropertyOf),
                        anonymous_domain_count=sum(not isinstance(v, URIRef) for v in merged.objects(prop, RDFS.domain)),
                        anonymous_range_count=sum(not isinstance(v, URIRef) for v in merged.objects(prop, RDFS.range)))
            result.append(item)
        return result

    inventory = {
        'version':'ontology_inventory_v2', 'ontology_iri':str(source_id),
        'source_path':source_path.relative_to(root).as_posix(), 'version_iris':source_versions,
        'version_info':literals(source,source_id,OWL.versionInfo), 'source_imports':source_imports,
        'resolved_imports':sorted(resolved), 'imports_covered_by_merged_reference':sorted(covered),
        'reference_ontology_iri':str(BUNDLE) if bundle else None, 'reference_version_iris':bundle_versions,
        'unresolved_imports':sorted(unresolved), 'loaded_files':sorted(p.relative_to(root).as_posix() for p in loaded|{source_path}),
        'reference_files':sorted(p.relative_to(root).as_posix() for p in loaded),
        'discovered_import_files':sorted(p.relative_to(root).as_posix() for p in paths),
        'import_resolution':sorted(audit,key=lambda a:a['iri']), 'classes':classes,
        'object_properties':properties(OWL.ObjectProperty),'data_properties':properties(OWL.DatatypeProperty),
        'annotation_properties':properties(OWL.AnnotationProperty),
    }
    report={'status':'failed' if unresolved else 'passed','source_triples':len(source),'combined_triples':len(merged),
        'reference_triples':len(reference),'source_content_triples_verified':verified,
        'source_ground_content_triples':len(ground),'source_anonymous_content_triples':len(content(source))-len(ground),
        'source_named_classes':len(declared(source,OWL.Class)),'named_classes':len(classes),
        'classes_with_definitions':sum(bool(c['definitions']) for c in classes),
        'classes_missing_labels':[c['iri'] for c in classes if not c['labels']],
        'classes_missing_definitions':[c['iri'] for c in classes if not c['definitions']],
        'named_subclass_axioms':sum(p!=c['iri'] for c in classes for p in c['direct_superclasses']),
        'imports_covered_by_merged_reference':sorted(covered),'resolved_imports':sorted(resolved),
        'unresolved_imports':sorted(unresolved),'reference_files':inventory['reference_files'],
        'unused_import_files':sorted(p.relative_to(root).as_posix() for p in set(paths)-loaded),
        'ancestry_method':'Asserted named subclass links only; not reasoner entailments',
        'import_mode':'Offline exact IRI resolution plus declared CCO bundle coverage',
        'notes':['Bundle coverage relies on published distribution identity and release metadata, not a separate proof of import closure.','Original ontology headers and blank-node axioms are not modified.']}
    for k in ('object_properties','data_properties','annotation_properties'): report[k]=len(inventory[k])
    require(classes,'No named classes found')
    write(root/'reports/ontology_inventory_report.json',report)
    require(not unresolved,'Unresolved imports: '+', '.join(sorted(unresolved)))
    write(root/'generated/ontology_inventory.json',inventory)
    print('Stage 2: Ontology inventory PASSED')
    for k in ('source_triples','source_named_classes','named_classes','classes_with_definitions','named_subclass_axioms','object_properties','data_properties','annotation_properties'): print(f'  {k}: {report[k]}')
    print(f'  Imports covered by merged reference: {len(covered)}')
    print(f'  Exact imports resolved: {len(resolved)}')
    print('  Unresolved imports: 0')
    print('  Inventory: generated/ontology_inventory.json')
    print('  src and imports: read-only')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--root',type=Path,default=ROOT)
    root=parser.parse_args().root.resolve()
    try:
        # Do not write through symlinked output directories into input directories.
        for name in ('generated','reports'):
            require((root/name).resolve()==root/name, 'Output directory must not be redirected: '+name)
        (root/'generated/ontology_inventory.json').unlink(missing_ok=True)
        (root/'reports/ontology_inventory_report.json').unlink(missing_ok=True)
        main(root)
    except Exception as exc:
        report=root/'reports/ontology_inventory_report.json'
        if (root/'reports').resolve()==root/'reports' and not report.exists(): write(report,{'status':'failed','error':str(exc)})
        raise
