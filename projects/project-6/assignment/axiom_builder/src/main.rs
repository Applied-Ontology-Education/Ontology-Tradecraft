use std::{
    collections::{BTreeMap, BTreeSet},
    error::Error,
    fs::File,
};

use clap::{Parser, Subcommand};
use csv::Writer;
use regex::Regex;
use tabld::{
    model::{
        ANNOTATION_PROPERTY, CLASS, Graph, IndexedMemoryGraph, OBJECT_PROPERTY, ONTOLOGY, Object,
        Objects, SUBCLASS_OF, Subject,
    },
    rdfxml,
};

const IAO_DEF: &str = "http://purl.obolibrary.org/obo/IAO_0000115";
const SKOS_DEF: &str = "http://www.w3.org/2004/02/skos/core#definition";
const IAO_ALT: &str = "http://purl.obolibrary.org/obo/IAO_0000118";
const SKOS_ALT: &str = "http://www.w3.org/2004/02/skos/core#altLabel";

// CLI setup
#[derive(Parser, Debug)]
#[command(name = "axiom_finder", version, about, long_about = None)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand, Debug)]
enum Commands {
    // Identifies axioms based on definitions
    Find {
        // A path to an OWL file
        #[arg(short = 'i', long = "input")]
        input: String,

        // The namespace of terms in the OWL file
        #[arg(short = 'n', long = "namespace")]
        namespace: String,

        // A path for the resulting TSV
        #[arg(short = 'o', long = "output")]
        output: String,
    },
    // Inserts axioms in output of Find command back into file
    Insert {
        // A path to a TSV of classes and axioms created by the Find command
        #[arg(short = 'i', long = "input")]
        input: String,

        // The namespace of terms in the OWL file
        #[arg(short = 'n', long = "namespace")]
        namespace: String,

        // A path for the resulting OWL file
        #[arg(short = 'o', long = "output")]
        output: String,
    },
    // Do Find command and then do Insert command
    All {
        // A path to an OWL file
        #[arg(short = 'i', long = "input")]
        input: String,

        // The namespace of terms in the OWL file
        #[arg(short = 'n', long = "namespace")]
        namespace: String,

        // A path for the resulting TSV
        #[arg(short = 't', long = "tsv-output")]
        tsv_output: String,

        // A path for the resulting OWL file
        #[arg(short = 'o', long = "output")]
        output: String,
    },
}

// Get the text value of an annotation property
fn get_annotation_value(
    subject: &Subject,
    skos_version: &str,
    obo_version: &str,
) -> Result<String, Box<dyn std::error::Error>> {
    let mut vals: BTreeSet<Object> = BTreeSet::new();
    vals = match subject.predicates().get(skos_version) {
        Some(objs) => objs.clone(),
        None => match subject.predicates().get(obo_version) {
            Some(objs) => objs.clone(),
            None => vals,
        },
    };
    let mut def = String::new();
    if let Some(obj) = vals.first() {
        match obj {
            tabld::model::Object::ID { .. } => (),
            tabld::model::Object::LanguageLiteral { value, .. } => {
                def = value.to_string();
            }
            tabld::model::Object::TypedLiteral { value, .. } => {
                def = value.to_string();
            }
            tabld::model::Object::List { .. } => (),
            tabld::model::Object::Map { .. } => (),
        }
    };
    Ok(def)
}

// Return a set of labels of terms used in a class' logical axioms
fn find_labels_used_in_axioms(
    subject: &Subject,
    graph: &IndexedMemoryGraph,
) -> Result<BTreeSet<String>, String> {
    let mut mentioned_labels: BTreeSet<String> = BTreeSet::new();
    let mut all_iris: BTreeSet<String> = BTreeSet::new();
    let mut next_objs: BTreeSet<Object> = BTreeSet::new();
    for (pred, objs) in subject.predicates() {
        if pred != SUBCLASS_OF && pred != "http://www.w3.org/2002/07/owl#equivalentClass" {
            continue;
        }
        all_iris.insert(pred);
        for obj in objs {
            next_objs.insert(obj);
        }
    }
    while next_objs.len() != 0 {
        if let Some(obj) = next_objs.pop_first() {
            match obj {
                Object::ID { id, .. } => {
                    all_iris.insert(id.to_string());
                }
                Object::LanguageLiteral { .. } => {}
                Object::TypedLiteral { .. } => {}
                Object::List { list, .. } => {
                    for i in list {
                        next_objs.insert(i.clone());
                    }
                }
                Object::Map { content, .. } => {
                    for (pred, objs) in content {
                        all_iris.insert(pred);
                        for obj in objs {
                            next_objs.insert(obj.clone());
                        }
                    }
                }
            }
        }
    }
    for iri in all_iris {
        if let Some(subj) = graph.get(&iri) {
            if subj.label() != "" {
                mentioned_labels.insert(subj.label());
            }
        }
    }
    Ok(mentioned_labels)
}

// Find labels that show up in definitions but not axioms
fn check_defs(
    graph: &IndexedMemoryGraph,
    wtr: &mut Writer<File>,
    namespace: &str,
    output_path: &str,
) -> Result<(), String> {
    let mut class_count = 0;
    let mut output_class_count = 0;
    let mut label_variants: BTreeMap<String, String> = BTreeMap::new();
    // Collect labels and alternative labels
    for subject in graph.subjects() {
        if subject.deprecated()
            || subject.name() == "http://www.geneontology.org/formats/oboInOwl#ObsoleteClass"
            || subject.name() == "http://www.w3.org/2002/07/owl#Thing"
        {
            continue;
        }
        if subject.owl_types().contains(CLASS) {
            if !subject
                .name()
                .to_lowercase()
                .contains(&namespace.to_lowercase())
            {
                continue;
            }
        } else if !subject.owl_types().contains(OBJECT_PROPERTY) {
            continue;
        }
        let label = subject.label();
        label_variants.insert(label.clone(), label.clone());
        let altlabel = match get_annotation_value(&subject, SKOS_ALT, IAO_ALT) {
            Ok(alt) => alt,
            Err(_) => String::new(),
        };
        if altlabel != String::new() {
            label_variants.insert(altlabel.clone(), label.clone());
        }
    }
    // Now look at definitions
    for subject in graph.subjects() {
        if !subject.owl_types().contains(CLASS)
            || subject.deprecated()
            || subject.name() == "http://www.geneontology.org/formats/oboInOwl#ObsoleteClass"
            || subject.name() == "http://www.w3.org/2002/07/owl#Thing"
            || !subject
                .name()
                .to_lowercase()
                .contains(&namespace.to_lowercase())
        {
            continue;
        }
        let def = match get_annotation_value(&subject, SKOS_DEF, IAO_DEF) {
            Ok(def) => def,
            Err(_) => continue,
        };
        if def == String::new() {
            continue;
        }
        class_count += 1;
        let label = subject.label();
        let parents = graph.ancestors(&subject.name());
        let mut parent_labels = parents
            .clone()
            .iter()
            .filter_map(|p| graph.get(p))
            .collect::<Vec<_>>()
            .iter()
            .map(|p| p.label())
            .collect::<Vec<_>>();
        let mut used_labels: BTreeSet<String> = BTreeSet::new();
        let mut found_labels: BTreeSet<&String> = BTreeSet::new();
        for l in label_variants.keys() {
            let vl = label_variants.get(l).unwrap();
            if def.to_lowercase().contains(&l.to_lowercase())
                && !parent_labels.contains(&l)
                && !parent_labels.contains(vl)
            {
                let pattern = Regex::new(
                    format!(
                        r"(^|[\s])(?<t>{})(?<pl>(s)|(es)|(ed)|(d)|(ing))?($|[\s])",
                        l.to_lowercase()
                    )
                    .as_str(),
                )
                .unwrap();
                if pattern.captures(&def.to_lowercase()).is_some() {
                    found_labels.insert(l);
                    // println!("\nTERM: {label}\nDEF: {def}\nL: {l}\nVL: {vl}\n",)
                }
            }
        }
        let mut part_of_label = false;
        for t in &found_labels {
            for tt in &found_labels {
                if tt != t && tt.to_lowercase().contains(&t.to_lowercase()) {
                    part_of_label = true;
                    break;
                }
            }
            if !part_of_label {
                used_labels.insert(t.to_string());
            }
        }
        if used_labels.len() > 0 {
            let labels_from_axioms =
                find_labels_used_in_axioms(&subject, &graph).unwrap_or_default();
            let output_labels = &used_labels
                .iter()
                .filter(|l| !labels_from_axioms.contains(l.as_str()))
                .map(|l| {
                    if label_variants.get(l.as_str()).unwrap() != l {
                        format!("{l} ('{}')", label_variants.get(l.as_str()).unwrap())
                    } else {
                        format!("'{l}'")
                    }
                })
                .collect::<Vec<_>>();
            if output_labels.len() > 0 {
                output_class_count += 1;
                // println!(
                //     "\nTERM: {label}\nDEF: {def}\nFOUND: {:#?}\nCONTAINS: {}",
                //     found_labels,
                //     output_labels.join(", ")
                // );
                // println!("Found in axioms of {label}: {:#?}", labels_from_axioms);
                parent_labels.reverse();
                wtr.write_record([
                    &subject.name(),
                    &label,
                    &def,
                    &format!("{}", parent_labels.join(", ")),
                    &format!("{}", output_labels.join(", ")),
                    "",
                ])
                .unwrap();
            }
        }
    }
    println!(
        "Read through {} classes in the namespace. Found {} classes with class or relation labels or alternative labels that appear in their definitions but not their axioms.\nResults written to {}",
        class_count, output_class_count, output_path
    );
    Ok(())
}

fn find_axioms(input_path: &str, namespace: &str, output_path: &str) {
    let rdfxml_input = std::fs::read_to_string(input_path).expect("Read from OWL file");
    let graph = rdfxml::read(&rdfxml_input).expect("Read from string");
    let graph: IndexedMemoryGraph = graph.into();
    let mut wtr = csv::WriterBuilder::new()
        .delimiter(b'\t')
        .quote_style(csv::QuoteStyle::Never)
        .from_path(output_path)
        .unwrap();
    wtr.write_record([
        "Class IRI",
        "Class Label",
        "Definition",
        "Asserted Superclasses",
        "Other Classes in Definition",
        "New Axiom",
    ])
    .unwrap();
    wtr.write_record(["ID", "", "", "", "", "C % SPLIT=|"])
        .unwrap();
    check_defs(&graph, &mut wtr, namespace, output_path).expect("Couldn't analyze definitions");
}

fn main() {
    let cli = Cli::parse();
    match &cli.command {
        Commands::Find {
            input,
            namespace,
            output,
        } => {
            find_axioms(input, namespace, output);
        }
        Commands::Insert {
            input,
            namespace,
            output,
        } => todo!(),
        Commands::All {
            input,
            namespace,
            tsv_output,
            output,
        } => todo!(),
    }
}
