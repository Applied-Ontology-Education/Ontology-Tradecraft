# Project 4: Measurement Graph (`src/measure_cco.ttl`)

`src/scripts/measure_rdflib.py` builds `src/measure_cco.ttl` from `src/data/readings_normalized.csv`. Each CSV row becomes one Measurement Information Content Entity (MICE), following the CCO Measurement Design Pattern in `src/cco_measurement_design_pattern.pptx`.

With sensors A, B, and C loaded, the graph has 9 artifacts, 11 SDCs, 15 MICE, 5 measurement units, and 132 triples.

## The pattern

Rounded nodes are instances, blue boxes are classes, and grey boxes are literals.

```mermaid
flowchart LR
  ART["cco:ont00000995<br/>Material Artifact"]:::cls
  SDC["obo:BFO_0000020<br/>specifically dependent continuant"]:::cls
  MICE["cco:ont00001163<br/>Measurement Information Content Entity"]:::cls
  MU["cco:ont00000120<br/>Measurement Unit"]:::cls

  a(["ex:artifact_{id}"]):::inst
  s(["ex:sdc_{id}_{kind}"]):::inst
  m(["ex:mice_{id}_{kind}_{row}"]):::inst
  u(["ex:unit_{label}"]):::inst

  v["value<br/>xsd:decimal"]:::lit
  t["timestamp<br/>xsd:dateTime"]:::lit
  ul["unit label, e.g. &quot;Pa&quot;<br/>xsd:string"]:::lit
  sk["quantity kind, e.g. &quot;pressure&quot;@en"]:::lit
  uk["quantity kind, e.g. &quot;pressure&quot;@en"]:::lit

  a -->|rdf:type| ART
  s -->|rdf:type| SDC
  m -->|rdf:type| MICE
  u -->|rdf:type| MU

  a -->|"bearer of<br/>obo:BFO_0000196"| s
  m -->|"is a measurement of<br/>cco:ont00001966"| s
  m -->|"uses measurement unit<br/>cco:ont00001863"| u
  m -->|"has decimal value<br/>cco:ont00001769"| v
  m -->|"has datetime value<br/>cco:ont00001767"| t
  u -->|"has text value<br/>cco:ont00001765"| ul
  s -->|skos:altLabel| sk
  u -->|skos:altLabel| uk

  classDef cls fill:#dbeafe,stroke:#1d4ed8,color:#0f172a
  classDef inst fill:#fef3c7,stroke:#b45309,color:#0f172a
  classDef lit fill:#f1f5f9,stroke:#64748b,color:#0f172a
```

The graph reuses instances where it can:

- **One artifact** per distinct `artifact_id`.
- **One SDC** per (artifact, kind) pair. Each artifact's temperature, for example, is a single quality that persists while it is measured several times.
- **One measurement unit** per distinct unit label.
- **One MICE** per reading.

## Example: Boiler-07

This slice of the actual output omits `rdf:type` edges. Boiler-07 reports temperature in °F in sensor A and in °C in sensor B. Both readings measure the same temperature SDC.

```mermaid
flowchart LR
  A(["ex:artifact_Boiler-07"]):::inst

  ST(["ex:sdc_Boiler-07_temperature"]):::inst
  SP(["ex:sdc_Boiler-07_pressure"]):::inst

  M0(["ex:mice_Boiler-07_temperature_0"]):::inst
  M2(["ex:mice_Boiler-07_temperature_2"]):::inst
  M1(["ex:mice_Boiler-07_pressure_1"]):::inst
  M3(["ex:mice_Boiler-07_pressure_3"]):::inst

  UF(["ex:unit_F"]):::inst
  UC(["ex:unit_C"]):::inst
  UP(["ex:unit_Pa"]):::inst

  V0["212.0<br/>2024-03-17T19:03:00Z"]:::lit
  V2["100.0<br/>2024-03-17T23:03:00Z"]:::lit
  V1["101352.93 (from 14.7 psi)<br/>2024-03-17T19:04:00Z"]:::lit
  V3["101325.0 (from 101.325 kPa)<br/>2024-03-17T23:04:00Z"]:::lit

  A -->|bearer of| ST
  A -->|bearer of| SP

  M0 -->|is a measurement of| ST
  M2 -->|is a measurement of| ST
  M1 -->|is a measurement of| SP
  M3 -->|is a measurement of| SP

  M0 -->|uses measurement unit| UF
  M2 -->|uses measurement unit| UC
  M1 -->|uses measurement unit| UP
  M3 -->|uses measurement unit| UP

  M0 -->|has value / datetime| V0
  M2 -->|has value / datetime| V2
  M1 -->|has value / datetime| V1
  M3 -->|has value / datetime| V3

  classDef inst fill:#fef3c7,stroke:#b45309,color:#0f172a
  classDef lit fill:#f1f5f9,stroke:#64748b,color:#0f172a
```

## Modeling notes

- **Pressure is stored in pascals.** The ETL converts psi (× 6894.757) and kPa (× 1000) to Pa. As a result, Boiler-07's two atmospheric-pressure readings land within 0.03% of each other. Temperature keeps its reported scale (C or F) and only has its spelling normalized.
- **Quantity kind** (`skos:altLabel` on SDCs and units) is what SHACL shape 6 checks. It requires a MICE's unit to be the same kind as the SDC it measures, so a temperature SDC can use C or F but not V.
- **`Chiller 3` and `Chiller-3` are separate artifacts.** They come from different sources, and nothing in the data says they are the same device. Merging them would be a guess, so they stay distinct.

## Running the pipeline

From `projects/project-4/assignment`:

```bash
pip install -r requirements.txt
python src/scripts/normalize_readings.py   # src/data/* -> src/data/readings_normalized.csv
python src/scripts/measure_rdflib.py       # -> src/measure_cco.ttl
python src/scripts/run_sparql_qc.py        # 8 queries in src/sparql/, each should return 0 rows
python src/scripts/run_shacl_validate.py   # src/cco_shapes.ttl, should report Conforms: True
```
