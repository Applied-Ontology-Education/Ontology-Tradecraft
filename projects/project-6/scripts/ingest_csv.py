"""Stage 1: discover read-only inputs and normalize tabular records.

The input manifest is the discovery interface for subsequent stages. No file is
created, modified, or deleted in src. Original CSV strings remain in the JSON
record sidecar; canonical fields are only populated from recognized headers.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import tempfile
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

from rdflib import Graph, OWL, RDF, URIRef

ROOT = Path(__file__).resolve().parent.parent
VERSION = 'input_manifest_v1'
FIELDS = ['record_id', 'name', 'source_type', 'location', 'state', 'source_file', 'source_row', 'source_group']
# These are optional schema aliases, not domain classifications. Unknown fields
# survive intact in source_records.json for downstream schema discovery.
ALIASES = {
    'name': {'name', 'label', 'entity_name'},
    'source_type': {'type', 'source_type', 'category', 'class', 'classification'},
    'location': {'location', 'city', 'town'},
    'state': {'state', 'province', 'region'},
}
OUTPUTS = ['generated/master_data.csv', 'generated/source_records.json',
           'generated/input_manifest.json', 'reports/ingestion_report.json']


def require(ok, message):
    if not ok:
        raise ValueError(message)


def normalize(value):
    return ' '.join(value.split())


def header_key(value):
    return re.sub(r'[\s-]+', '_', value.strip().casefold())


def path_in(path, directory):
    return path == directory or directory in path.parents


def guarded_output(root, relative):
    path = root / relative
    resolved = path.resolve()
    require(path_in(resolved, root) and not path_in(resolved, (root/'src').resolve()),
            f'Unsafe output path: {path}')
    require(not path.is_symlink(), f'Output must not be a symlink: {path}')
    return path


def atomic_write(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', newline='',
                                         dir=path.parent, delete=False) as handle:
            temp = Path(handle.name)
            writer(handle)
        os.replace(temp, path)
    finally:
        if temp is not None and temp.exists():
            temp.unlink()


def write_json(path, data):
    atomic_write(path, lambda handle: json.dump(data, handle, indent=2, ensure_ascii=False))


def discover(root):
    src = root / 'src'
    require(src.is_dir() and not src.is_symlink(), 'src must be a real input directory')
    groups = {'.csv': [], '.ttl': [], '.txt': []}
    # Top-level only; subdirectories are not silently treated as input sources.
    for path in sorted(src.iterdir(), key=lambda p: (p.name.casefold(), p.name)):
        if path.suffix.lower() not in groups or not path.is_file():
            continue
        require(not path.is_symlink(), f'Input symlink is not supported: {path.name}')
        groups[path.suffix.lower()].append(path)
    require(groups['.csv'], 'src must contain at least one CSV input file')
    require(len(groups['.ttl']) == 1,
            'src must contain exactly one TTL module; found: ' +
            ', '.join(p.name for p in groups['.ttl']))
    require(groups['.txt'], 'src must contain at least one TXT reference file')
    return groups


def reference_sites(paths, root):
    urls = {}
    files = []
    for path in paths:
        found = []
        for number, raw in enumerate(path.read_text(encoding='utf-8-sig').splitlines(), 1):
            url = raw.strip()
            if not url or url.startswith('#'):
                continue
            try:
                u = urlsplit(url)
                valid = (u.scheme == 'https' and bool(u.hostname) and not u.username
                         and not u.password and u.port is None and not any(c.isspace() for c in url))
            except ValueError:
                valid = False
            require(valid, f'{path.name}:{number}: expected one HTTPS URL per line')
            rel = path.relative_to(root).as_posix()
            urls.setdefault(url, []).append({'file': rel, 'line': number})
            found.append(url)
        require(found, f'{path.name}: no reference URLs')
        files.append({'path': path.relative_to(root).as_posix(), 'url_count': len(set(found))})
    return files, [{'url': url, 'sources': origins} for url, origins in urls.items()]


def canonical_columns(headers):
    result = {}
    for key, aliases in ALIASES.items():
        matches = [h for h in headers if header_key(h) in aliases]
        # Never silently choose among competing columns with different meanings.
        result[key] = matches[0] if len(matches) == 1 else None
    return result


def read_records(paths, root):
    records, source_specs, seen = [], [], set()
    for path in paths:
        with path.open(encoding='utf-8-sig', newline='') as handle:
            reader = csv.DictReader(handle, strict=True)
            headers = reader.fieldnames
            require(headers and all(h.strip() for h in headers), f'{path.name}: empty or missing CSV header')
            require(len({header_key(h) for h in headers}) == len(headers),
                    f'{path.name}: duplicate normalized column headers')
            columns = canonical_columns(headers)
            count = 0
            for row in reader:
                require(None not in row and all(v is not None for v in row.values()),
                        f'{path.name}:{reader.line_num}: malformed CSV row (column count mismatch)')
                require(any(v.strip() for v in row.values()), f'{path.name}:{reader.line_num}: empty record')
                normalized = {h: normalize(v) for h, v in row.items()}
                # Duplicate row detection is scoped to a single source file;
                # cross-source identity is a later semantic reconciliation task.
                signature = (path.name, tuple((header_key(h), normalized[h].casefold()) for h in headers))
                require(signature not in seen, f'{path.name}:{reader.line_num}: duplicate normalized record')
                seen.add(signature)
                canonical = {k: normalized[h] if h is not None else '' for k, h in columns.items()}
                records.append({'record_id': '', **canonical, 'source_file': path.name,
                                'source_row': reader.line_num, 'source_group': path.stem,
                                'source_values': row, 'normalized_values': normalized})
                count += 1
            require(count, f'{path.name}: CSV contains no records')
            source_specs.append({'path': path.relative_to(root).as_posix(), 'headers': headers,
                                 'canonical_columns': columns, 'record_count': count,
                                 'source_group': path.stem})
    records.sort(key=lambda r: tuple(r[k].casefold() for k in ('state', 'source_group', 'name', 'source_type', 'location'))
                 + (r['source_file'], r['source_row']))
    for number, record in enumerate(records, 1):
        record['record_id'] = f'rec_{number:06d}'
    return records, source_specs


def run(root):
    root = root.resolve()
    paths = {name: guarded_output(root, name) for name in OUTPUTS}
    # Remove stale success artifacts before starting. Never remove input files.
    for path in paths.values():
        if path.exists():
            require(path.is_file(), f'Output path is not a file: {path}')
            path.unlink()
    try:
        groups = discover(root)
        module = groups['.ttl'][0]
        graph = Graph().parse(module, format='turtle')
        ontology_ids = sorted(str(s) for s in graph.subjects(RDF.type, OWL.Ontology) if isinstance(s, URIRef))
        require(len(ontology_ids) == 1, f'{module.name}: expected one named owl:Ontology declaration')
        files, sites = reference_sites(groups['.txt'], root)
        records, specs = read_records(groups['.csv'], root)
        missing = {key: sum(not r[key] for r in records) for key in ALIASES}
        manifest = {
            'version': VERSION, 'source_directory': 'src', 'source_read_only': True,
            'module': {'path': module.relative_to(root).as_posix(), 'ontology_iri': ontology_ids[0],
                       'rdf_triples': len(graph)},
            'csv_files': specs, 'reference_files': files, 'reference_sites': sites,
            'reference_urls': [s['url'] for s in sites],
            'reference_domains': sorted({urlsplit(s['url']).hostname for s in sites}),
            'artifacts': {'master_data': OUTPUTS[0], 'source_records': OUTPUTS[1], 'ingestion_report': OUTPUTS[3]},
            'record_count': len(records), 'canonical_fields': FIELDS,
            'missing_canonical_values': missing,
            'normalization_policy': 'optional_header_aliases_v1',
            'duplicate_policy': 'normalized_identical_rows_within_source_file',
            'record_id_policy': 'sequential_after_deterministic_sort; not stable across input changes',
        }
        summary = {'status': 'passed', 'input_manifest': OUTPUTS[2],
                   'source_counts': {Path(s['path']).name: s['record_count'] for s in specs},
                   'total_records': len(records), 'unique_record_ids': len(records),
                   'duplicate_records': 0, 'missing_required_values': 0,
                   'missing_canonical_values': missing,
                   'type_counts': dict(sorted(Counter(r['source_type'] for r in records if r['source_type']).items())),
                   'state_counts': dict(sorted(Counter(r['state'] for r in records if r['state']).items())),
                   'source_group_counts': dict(sorted(Counter(r['source_group'] for r in records).items())),
                   'reference_url_count': len(sites), 'module': manifest['module'],
                   'notes': ['Missing canonical fields are not invented; downstream schema discovery must resolve them.',
                             'Reference URLs were syntactically validated, not fetched.',
                             'Cross-file duplicate identity is not established by CSV equality.']}
        def csv_writer(handle):
            writer = csv.DictWriter(handle, fieldnames=FIELDS, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(records)
        atomic_write(paths[OUTPUTS[0]], csv_writer)
        write_json(paths[OUTPUTS[1]], {'version': VERSION, 'records': records})
        write_json(paths[OUTPUTS[2]], manifest)
        write_json(paths[OUTPUTS[3]], summary)
        return summary
    except Exception as exc:
        for name in OUTPUTS[:-1]:
            path = paths[name]
            if path.exists():
                path.unlink()
        write_json(paths[OUTPUTS[3]], {'status': 'failed', 'error': str(exc)})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT, help='Project root (default: parent of scripts)')
    args = parser.parse_args()
    try:
        summary = run(args.root)
    except Exception as exc:
        print(f'Stage 1 FAILED: {exc}', file=sys.stderr)
        return 1
    print('Stage 1: Dynamic input ingestion PASSED')
    print(f"  Module: {summary['module']['path']}")
    for filename, count in summary['source_counts'].items():
        print(f'  {filename}: {count} records')
    print(f"  Total records: {summary['total_records']}")
    print(f"  Reference URLs: {summary['reference_url_count']}")
    print(f"  Missing optional canonical values: {summary['missing_canonical_values']}")
    print('  Manifest: generated/input_manifest.json')
    print('  src: read-only (no outputs written)')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
