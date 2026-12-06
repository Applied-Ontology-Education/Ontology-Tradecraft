# --- Project 6, 
# combine the 10 FIBO and Commons Ontolgy modules into a single module, then reason with Hermit, in protege, to create the final FIBO module.
# combine the 4 BFO CCO modules into a single module, then reason with Hermit, in protege, to create the final CCO module.
# Input:  5 FIBO and 5 CCO modules, in src/
# Input:  1 BFO and 3 CCO modules, in src/

import rdflib
from rdflib.namespace import RDF, RDFS, OWL, XSD

# ---------------------------------------------------------------
# 1. grouping designation of the source files.
# ---------------------------------------------------------------
CCO_FILES = [
    "src/CCO_AgentOntology.ttl",
    "src/CCO_InformationEntityOntology.ttl",
    "src/CCO_EventOntology.ttl",
    "src/BFO_bfo-core.ttl",
]

FIBO_FILES = [
    "src/FIBO_LegalPersons.rdf",
    "src/FIBO_LEIEntities.rdf",
    "src/FIBO_People.rdf",
    "src/FIBO_FormalOrganizations.rdf",
    "src/CMNS_Organizations.rdf",
    "src/CMNS_PartiesAndSituations.rdf",
    "src/CMNS_RolesAndCompositions.rdf",
    "src/CMNS_Identifiers.rdf",
    "src/CMNS_Designators.rdf",
    "src/FIBO_ProductsAndServices.rdf",
    "src/FIBO_GovernmentEntities.rdf"
]

#2. read tge files for one side (grouping) and merge them into a single graph

def read_files(file_list):
    g = rdflib.Graph()
    for path in file_list: #rdf files can be in turtle, rdf/xml, n3, json-ld, etc.  rdflib.util.guess_format() will figure out the format based on the file extension.
        if path.endswith(".rdf"):
            g.parse(path, format="xml")
        else:
            g.parse(path, format="turtle")
        print(" Read", path)        
    return g

# remove owl:imports from the graph, since they are not needed in the final merged module. 
#imports in the files point to many other modules that are not needed in the final merged module.  
# The final merged module will be self-contained and will not have any imports.  
# This is important for reasoning, since imports can introduce inconsistencies and unsatisfiable classes.  
# The final merged module will be consistent and will have no unsatisfiable classes.
#from project 5 - mowl will fail on imported terms, so we need to remove the imports from the graph before saving it to a file.

def remove_imports(g):
    imports = list(g.triples((None, OWL.imports, None)))
    for triples in imports:
        g.remove(triples)
    return len(imports)

#4 Have one header for the combined module

def keep_one_header(g, header_iri):
    old_headers = list(g.subjects(RDF.type, OWL.Ontology))
    for header in old_headers:
        g.remove((header, None, None))
    g.add((rdflib.URIRef(header_iri), RDF.type, OWL.Ontology))  # keep one header for the combined module


#5 with removal of the imports declare the terms that lost their declaration
# --removing the imports removed the designation of what the term is and without that information
# the parser will not know what the term is and will not be able to reason over it.  
# The declaration will only provide what KIND OF term we have -- not impact or add meaning to the term.  
# The meaning of the term is in the definition and axioms that are in the module.

def is_declared(g, term): 
#the term is declared when it has a type (rdf:type) triple in the graph.  
#The type can be owl:Class, owl:ObjectProperty, owl:DatatypeProperty, owl:AnnotationProperty, or owl:NamedIndividual.  
    return (term, RDF.type, None) in g

def is_data_value(g, value): 
#True for text,numbers, dates, etc.  False for classes.  
    if isinstance(value, rdflib.Literal):
        return True     #a literal is a data value, not a class.
    if str(value).startswith(str(XSD)):  #XSD is a data type, not a class.
        return True
    if value == RDFS.Literal:  #RDFS.Literal is a data type, not a class.
        return True
    return False  #otherwise, it is a class or property, not a data value.

def declare_missing_properties(g): #properties appear in restrictions
    count = 0
    for restriction, prop in g.subject_objects(OWL.onProperty):  #for each restriction, get the property that is being restricted
        if is_declared(g, prop):  #if the property is already declared, skip it
            continue
#check what the restriction points to
        target = g.value(restriction, OWL.someValuesFrom) 
        if target is None:
            target = g.value(restriction, OWL.allValuesFrom)
        if target is None:
            target = g.value(restriction, OWL.hasValue)
        if target is None:
            target = g.value(restriction, OWL.onDataRange)

# Data values --> datatype property; anything else --> obj prop
        if target is not None and is_data_value(g, target):
            g.add((prop, RDF.type, OWL.DatatypeProperty))  #declare the property as a datatype property
        elif g.value(restriction, OWL.onDataRange) is not None:
            g.add((prop, RDF.type, OWL.DatatypeProperty))    #declare the property as a datatype property
        else:
            g.add((prop, RDF.type, OWL.ObjectProperty))  #declare the property as an object property        
        count = count +1
    return count

def declare_missing_classes(g): #classes appear as parents, restriction targetss, equivalent and disjoints. 
    class_places = [RDFS.subClassOf, OWL.equivalentClass, OWL.disjointWith, OWL.someValuesFrom, OWL.allValuesFrom, OWL.onClass]
    count = 0
    for place in class_places:
        for term in list (g.objects(None, place)):  #for each term that appears in the place, check if it is declared
            if not isinstance(term, rdflib.URIRef):  #skip blank nodes
                continue    
            if is_data_value(g, term):  #skip data values
                continue
            if is_declared(g, term):  #skip declared terms
                continue
            g.add((term, RDF.type, OWL.Class))  #declare the term 
            count = count + 1
    return count

# build one of the merged modules, either FIBO or CCO, and save it to a file.  The merged module will have one header, no imports, and all terms declared.

def count_named_classes(g):
    count = 0
    for cls in set(g.subjects(RDF.type, OWL.Class)):
        if isinstance(cls, rdflib.URIRef):
            count = count + 1
    return count

def build_side(name, file_list, out_path, header_iri):
    print("\n==", name, "side")
    g = read_files(file_list)

    removed = remove_imports(g)
    keep_one_header(g, header_iri)
    new_props = declare_missing_properties(g)   # properties first
    new_classes = declare_missing_classes(g)  # classes second

    g.serialize(out_path, format="turtle")

    print("  removed", removed, "owl:imports")
    print("  declared", new_props, "properties and", new_classes, "classes")
    print("  wrote", out_path, ":", len(g), "triples,",
          count_named_classes(g), "named classes")


build_side("CCO", CCO_FILES, "src/cco_side.ttl",
           "http://example.org/project6/cco_side")
build_side("FIBO", FIBO_FILES, "src/fibo_side.ttl",
           "http://example.org/project6/fibo_side")


    