# LLM-suggested QC constraints

Model: gemini-3.5-flash-lite. Each suggestion was tested on `generated/accepted_mappings.ttl`. Review each one and copy the useful ones into `shapes/` or `queries/`.

## 1. same_namespace_mapping_check (SPARQL)

**Purpose:** Detects mapping axioms where both the source and target classes belong to the same ontology namespace.

**Automatic test:** Runs: 0 problem(s) found

```sparql
PREFIX owl: <http://www.w3.org/2002/07/owl#>
PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>

SELECT ?axiom ?entity
WHERE {
    ?axiom rdf:type owl:Axiom ;
           owl:annotatedSource ?source ;
           owl:annotatedTarget ?target .
    
    # Check if both share the CommonCoreOntologies namespace
    FILTER(
        (CONTAINS(STR(?source), "CommonCoreOntologies") && CONTAINS(STR(?target), "CommonCoreOntologies")) ||
        (CONTAINS(STR(?source), "obo/MF_") && CONTAINS(STR(?target), "obo/MF_")) ||
        (CONTAINS(STR(?source), "obo/MFOEM_") && CONTAINS(STR(?target), "obo/MFOEM_"))
    )
    BIND(?axiom AS ?entity)
}
```

**Decision:** Adapted. It compares namespaces, but MFO-EM uses two of them (obo/MF_ and obo/MFOEM_), so a mapping from an MF_ class to an MFOEM_ class slipped through even though both are MFO-EM. I changed it to compare ontologies (CPO vs MFO-EM) instead.

## 2. many_to_one_equivalence_check (SPARQL)

**Purpose:** Catches cases where a single source class is mapped via owl:equivalentClass to multiple distinct target classes.

**Automatic test:** Runs: 0 problem(s) found

```sparql
PREFIX owl: <http://www.w3.org/2002/07/owl#>
PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>

SELECT ?source ?entity
WHERE {
    ?axiom1 rdf:type owl:Axiom ;
            owl:annotatedProperty owl:equivalentClass ;
            owl:annotatedSource ?source ;
            owl:annotatedTarget ?target1 .
            
    ?axiom2 rdf:type owl:Axiom ;
            owl:annotatedProperty owl:equivalentClass ;
            owl:annotatedSource ?source ;
            owl:annotatedTarget ?target2 .
            
    FILTER(?target1 != ?target2)
    BIND(?source AS ?entity)
}
```

**Decision:** Adapted. It only checks one CPO class being equivalent to two MFO-EM classes. The reverse case, two CPO classes equivalent to one MFO-EM class, is what broke my entailment tests (Representational Mental Process and Cognitive Process), so I made it check both directions.

## 3. cyclic_subclass_mapping_check (SPARQL)

**Purpose:** Detects reciprocal subClassOf mappings asserted between the same pair of classes in opposite directions.

**Automatic test:** Runs: 0 problem(s) found

```sparql
PREFIX owl: <http://www.w3.org/2002/07/owl#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>

SELECT ?axiom1 ?entity
WHERE {
    ?axiom1 rdf:type owl:Axiom ;
            owl:annotatedProperty rdfs:subClassOf ;
            owl:annotatedSource ?classA ;
            owl:annotatedTarget ?classB .
            
    ?axiom2 rdf:type owl:Axiom ;
            owl:annotatedProperty rdfs:subClassOf ;
            owl:annotatedSource ?classB ;
            owl:annotatedTarget ?classA .
            
    BIND(?classA AS ?entity)
}
```

**Decision:** Adopted as written. It caught a planted A subClassOf B / B subClassOf A pair and found nothing in the real mappings.

## 4. unreified_triple_mapping_check (SPARQL)

**Purpose:** Finds graph mapping triples (equivalentClass or subClassOf) that lack a corresponding reified owl:Axiom annotation wrapper.

**Automatic test:** Runs: 0 problem(s) found

```sparql
PREFIX owl: <http://www.w3.org/2002/07/owl#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>

SELECT ?source ?entity
WHERE {
    {
        ?source owl:equivalentClass ?target .
    }
    UNION
    {
        ?source rdfs:subClassOf ?target .
    }
    FILTER(isIRI(?source) && isIRI(?target))
    
    FILTER NOT EXISTS {
        ?axiom rdf:type owl:Axiom ;
               owl:annotatedSource ?source ;
               owl:annotatedTarget ?target .
    }
    
    BIND(?source AS ?entity)
}
```

**Decision:** Adopted. It caught a planted mapping with no provenance record. I also added the reverse check, a provenance record with no mapping, which Gemini didn't suggest.
