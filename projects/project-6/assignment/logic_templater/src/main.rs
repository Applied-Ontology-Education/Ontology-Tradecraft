use std::collections::{BTreeMap, BTreeSet};

use clap::{Parser, Subcommand};
use tabld::{
    model::{ANNOTATION_PROPERTY, CLASS, Graph, IndexedMemoryGraph, Object, SUBCLASS_OF},
    rdfxml,
};

// CLI setup
#[derive(Parser, Debug)]
#[command(name = "axiom_finder", version, about, long_about = None)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand, Debug)]
enum Commands {
    //  Identifies columns for a ROBOT template
    Template {
        // A path to an OWL file
        #[arg(short = 'i', long = "input")]
        input: String,
        // If present, print all axioms found
        #[arg(short = 'p', long = "print")]
        print: bool,
    },
}

struct AnnotationProperty {
    _id: String,
    label: String,
    multival: bool,
}

// Check whether an annotation property can have multiple values
fn eval_multival(objects: &BTreeSet<Object>) -> bool {
    let mut multival = false;
    if objects.len() > 1 {
        multival = true;
    } else if objects.len() == 1 {
        match objects.first().unwrap() {
            Object::ID { .. } => {}
            Object::LanguageLiteral { .. } => {}
            Object::TypedLiteral { .. } => {}
            Object::List { list, .. } => {
                if list.len() > 1 {
                    multival = true;
                }
            }
            Object::Map { .. } => {}
        }
    }
    multival
}

// Return a BTreeSet of annotation properties used in a graph
fn get_annotation_properties(graph: &IndexedMemoryGraph) -> BTreeMap<String, AnnotationProperty> {
    let mut annot_props: BTreeMap<String, AnnotationProperty> = BTreeMap::new();
    for subject in graph.subjects() {
        if subject.owl_types().contains(CLASS) {
            for (predicate, objects) in subject.predicates() {
                if let Some(pred) = graph.get(&predicate) {
                    if pred.owl_types().contains(ANNOTATION_PROPERTY) {
                        match annot_props.get_mut(&pred.name()) {
                            Some(annotation_property) => {
                                if !annotation_property.multival {
                                    if eval_multival(&objects) {
                                        annotation_property.multival = true;
                                    }
                                }
                            }
                            None => {
                                let prop = AnnotationProperty {
                                    _id: pred.name(),
                                    label: pred.label(),
                                    multival: if eval_multival(&objects) { true } else { false },
                                };
                                annot_props.insert(predicate, prop);
                            }
                        }
                    }
                }
            }
        }
    }
    annot_props
}

struct Axiom {
    obj: Object,
    occurrences: u64,
}

fn blank_obj(obj: &Object, graph: &IndexedMemoryGraph) -> Object {
    let mut new_obj = obj.clone();
    match obj {
        Object::ID { id, .. } => {
            if let Some(subj) = graph.get(id) {
                if subj.owl_types().contains(CLASS) {
                    new_obj = Object::id("https://example.org/genericEntity");
                }
            }
        }
        Object::LanguageLiteral { .. } => {}
        Object::TypedLiteral { .. } => {}
        Object::List { list, .. } => {
            let mut new_list: Vec<Object> = Vec::new();
            for obj in list {
                new_list.push(blank_obj(obj, graph));
            }
            new_obj = Object::list(new_list);
        }
        Object::Map { content, .. } => {
            let mut new_map: BTreeMap<String, BTreeSet<Object>> = BTreeMap::new();
            for (key, val) in content {
                let mut new_val: BTreeSet<Object> = BTreeSet::new();
                for obj in val {
                    new_val.insert(blank_obj(obj, graph));
                }
                new_map.insert(key.to_string(), new_val);
            }
            new_obj = Object::map(new_map);
        }
    }
    new_obj
}

// Find common axiom formats
fn get_common_axiom_styles(graph: &IndexedMemoryGraph) -> Vec<Axiom> {
    let mut outputs: Vec<Axiom> = Vec::new();
    let axiom_types = [SUBCLASS_OF, "http://www.w3.org/2002/07/owl#equivalentClass"];
    for subject in graph.subjects() {
        if !subject.owl_types().contains(CLASS) {
            continue;
        }
        // println!("SUBJECT: {} {}", subject.name(), subject.label());
        for (pred, objs) in subject.predicates() {
            if !axiom_types.contains(&pred.as_str()) {
                continue;
            }
            // println!("PREDICATE: {}", pred);
            for obj in objs {
                // println!("OBJECT: {:#?}", obj);
                let genericized_obj = blank_obj(&obj, graph);
                let mut found = false;
                for axiom in outputs.iter_mut() {
                    if axiom.obj == genericized_obj {
                        axiom.occurrences += 1;
                        found = true;
                        break;
                    }
                }
                if !found {
                    let new_axiom = Axiom {
                        obj: genericized_obj,
                        occurrences: 1,
                    };
                    outputs.push(new_axiom);
                }
            }
        }
    }
    outputs.sort_by_key(|a| a.occurrences);
    outputs.reverse();
    // for axiom in &outputs {
    //     println!("{} OCCURRENCES OF AXIOM", axiom.occurrences)
    // }
    outputs
}

// Create ROBOT template of classes
fn template(input: &str, print: bool) {
    let rdfxml_input = std::fs::read_to_string(input).expect("Read from OWL file");
    let graph = rdfxml::read(&rdfxml_input).expect("Read from string");
    let graph: IndexedMemoryGraph = graph.into();
    let annot_props: BTreeMap<String, AnnotationProperty> = get_annotation_properties(&graph);
    println!("\nANNOTATION PROPERTIES:");
    println!(
        "Found {} annotation properties appearing on classes:",
        annot_props.len()
    );
    for (name, prop) in &annot_props {
        println!("{}: {name}", prop.label,);
    }
    let axioms: Vec<Axiom> = get_common_axiom_styles(&graph);
    println!("\nAXIOMS:");
    println!(
        "Found {} distinct subclass and equivalent class axiom structures{}",
        &axioms.len(),
        if print { ":" } else { "." }
    );
    if print {
        let mut axiom_num = 1;
        for axiom in axioms {
            println!("\nAXIOM {}:", axiom_num,);
            println!("{:#?}", axiom.obj);
            println!(
                "This axiom occurs on {} class{}.",
                axiom.occurrences,
                if axiom.occurrences == 1 { "" } else { "es" }
            );
            axiom_num += 1;
        }
    }
}

fn main() {
    let cli = Cli::parse();
    match &cli.command {
        Commands::Template { input, print } => {
            template(input, *print);
        }
    }
}
