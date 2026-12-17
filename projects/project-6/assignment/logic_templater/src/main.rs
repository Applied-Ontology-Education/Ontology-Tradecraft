use std::{
    collections::{BTreeMap, BTreeSet},
    fs::File,
};

use clap::{Parser, Subcommand};
use csv::Writer;
use tabld::{
    model::{
        ALL_VALUES_FROM, ANNOTATION_PROPERTY, CLASS, Graph, INTERSECTION_OF, IndexedMemoryGraph,
        ON_PROPERTY, Object, RESTRICTION, SOME_VALUES_FROM, SUBCLASS_OF, TYPE, UNION_OF,
    },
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
        // A path for the output TSV
        #[arg(short = 'o', long = "output")]
        output: String,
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

// Create a ROBOT template axiom string from an object
fn obj_string(obj: &Object, graph: &IndexedMemoryGraph, recursive: bool) -> String {
    let mut string = String::new();
    match obj {
        Object::ID { id, .. } => {
            if *id == "https://example.org/genericEntity".to_string() {
                string = "%".to_string();
            }
        }
        Object::LanguageLiteral { .. } => {}
        Object::TypedLiteral { .. } => {}
        Object::List { .. } => {}
        Object::Map { content, .. } => {
            let prop: Option<String> = match content.get(ON_PROPERTY) {
                Some(onprop) => match onprop.first() {
                    Some(p) => {
                        let prop = p.object();
                        let val = match graph.get(&prop) {
                            Some(subj) => Some(subj.label()),
                            None => Some(prop),
                        };
                        val
                    }
                    None => None,
                },
                None => None,
            };
            match content.get(TYPE) {
                Some(type_obj) => {
                    if type_obj.first().unwrap().object() == RESTRICTION.to_string() {
                        let mut quantifier = String::new();
                        let mut quant_string = String::new();
                        if content.get(SOME_VALUES_FROM).is_some() {
                            quantifier = SOME_VALUES_FROM.to_string();
                            quant_string = "some".to_string();
                        } else if content.get(ALL_VALUES_FROM).is_some() {
                            quantifier = ALL_VALUES_FROM.to_string();
                            quant_string = "only".to_string();
                        }
                        if let Some(inner_obj) = content.get(&quantifier) {
                            let inner_obj = inner_obj.first().unwrap();
                            match prop {
                                Some(prop) => {
                                    let mut inner_obj_string = obj_string(&inner_obj, graph, true);
                                    if inner_obj_string != "%".to_string() {
                                        inner_obj_string =
                                            format!("({inner_obj_string})").to_string();
                                    }
                                    string = format!("'{prop}' {quant_string} {inner_obj_string}");
                                }
                                None => {}
                            }
                        }
                    } else if type_obj.first().unwrap().object() == CLASS.to_string() {
                        let mut operator = String::new();
                        let mut op_string = String::new();
                        if content.get(INTERSECTION_OF).is_some() {
                            operator = INTERSECTION_OF.to_string();
                            op_string = "and".to_string();
                        } else if content.get(UNION_OF).is_some() {
                            operator = UNION_OF.to_string();
                            op_string = "or".to_string();
                        } else if content
                            .get("http://www.w3.org/2002/07/owl#complementOf")
                            .is_some()
                        {
                            operator = "http://www.w3.org/2002/07/owl#complementOf".to_string();
                            op_string = "not".to_string();
                        }
                        if let Some(inner_obj) = content.get(&operator) {
                            let inner_obj = inner_obj.first().unwrap();
                            match inner_obj {
                                Object::ID { .. } => {
                                    let obj_str = obj_string(&inner_obj, graph, true);
                                    string = format!("{op_string} {obj_str}").to_string();
                                }
                                Object::LanguageLiteral { .. } => {}
                                Object::TypedLiteral { .. } => {}
                                Object::List { list, .. } => {
                                    let mut list_objs = list.clone();
                                    let mut list_strings: Vec<String> = Vec::new();
                                    // This prevents strings like "C % and ('part of' some %)"
                                    if !recursive && operator == INTERSECTION_OF.to_string() {
                                        let mut new_list: Vec<Object> = Vec::new();
                                        for obj in list_objs {
                                            match obj {
                                                Object::ID { .. } => {
                                                    if obj_string(&obj, graph, true)
                                                        == "%".to_string()
                                                    {
                                                        continue;
                                                    }
                                                }
                                                Object::LanguageLiteral { .. } => {}
                                                Object::TypedLiteral { .. } => {}
                                                Object::List { .. } => {}
                                                Object::Map { .. } => {}
                                            }
                                            new_list.push(obj.clone());
                                        }
                                        list_objs = new_list;
                                    }
                                    let list_length = list_objs.len();
                                    for list_obj in list_objs {
                                        let mut list_obj_string =
                                            obj_string(&list_obj, graph, true);
                                        if list_obj_string != "%".to_string()
                                            && list_length as u64 > 1
                                        {
                                            list_obj_string =
                                                format!("({list_obj_string})").to_string();
                                        }
                                        list_strings.push(list_obj_string);
                                    }
                                    string = list_strings.join(&format!(" {op_string} "));
                                }
                                Object::Map { .. } => {}
                            }
                        }
                    }
                }
                None => {
                    string = "DEBUG".to_string();
                }
            }
        }
    }
    while string.contains("% or %") {
        string = string.replace("% or %", "%");
    }
    while string.contains("% and %") {
        string = string.replace("% and %", "%");
    }
    string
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

// Return the value of an annotation property
fn get_annotation_value(obj: &Object) -> String {
    let mut output = String::new();
    match obj {
        Object::ID { id, .. } => {
            output = id.to_string();
        }
        Object::LanguageLiteral { value, .. } => {
            output = value.to_string();
        }
        Object::TypedLiteral { value, .. } => {
            output = value.to_string();
        }
        Object::List { list, .. } => {
            let mut output_vec: Vec<String> = Vec::new();
            for obj in list {
                let obj_string = get_annotation_value(obj);
                if obj_string != "".to_string() {
                    output_vec.push(obj_string)
                }
            }
            output = output_vec.join("|");
        }
        Object::Map { .. } => {}
    }
    output = output.replace("\t", "").replace("\n", "");
    output
}

// Write rows for classes in OWL file
fn write_template_rows(
    graph: &IndexedMemoryGraph,
    wtr: &mut Writer<File>,
    annot_props: BTreeMap<String, AnnotationProperty>,
    robot_row: &Vec<String>,
) {
    for subject in graph.subjects() {
        if subject.owl_types().contains(CLASS) {
            let mut fill_vals: BTreeMap<String, String> = BTreeMap::new();
            for item in robot_row {
                fill_vals.insert(item.to_string(), "".to_string());
            }
            fill_vals.insert("ID".to_string(), format!("{}", subject.name()));
            fill_vals.insert("A rdfs:label".to_string(), subject.label());
            for (pred, objs) in subject.predicates() {
                if annot_props.contains_key(&pred) {
                    let mut vals: Vec<String> = Vec::new();
                    for obj in objs {
                        let val = get_annotation_value(&obj);
                        if val != "".to_string() {
                            vals.push(val);
                        }
                    }
                    let annotation = vals.join("|");
                    for (key, val) in &fill_vals {
                        if key.contains(&pred) && val.to_string() == "".to_string() {
                            fill_vals.insert(key.to_string(), annotation.clone());
                            break;
                        }
                    }
                }
            }
            let mut row: Vec<String> = Vec::new();
            for field in robot_row {
                row.push(fill_vals.get(field).unwrap().to_string());
            }
            wtr.write_record(row).unwrap();
        }
    }
}

// Create ROBOT template of classes
fn template(input: &str, output: &str, print: bool) {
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
    let mut template_strings: BTreeSet<String> = BTreeSet::new();
    let total_class_count = graph.subjects().len();
    let threshold = total_class_count as u64 / 1000;
    for axiom in &axioms {
        if axiom.occurrences > threshold {
            let axiom_string = obj_string(&axiom.obj, &graph, false);
            if axiom_string == "%".to_string() {
                continue;
            } else {
                template_strings.insert(axiom_string);
            }
        }
    }
    let mut wtr = csv::WriterBuilder::new()
        .delimiter(b'\t')
        .quote_style(csv::QuoteStyle::Never)
        .from_path(output)
        .unwrap();
    let mut headers: Vec<String> = Vec::new();
    let mut robot_row: Vec<String> = Vec::new();
    headers.push("Ontology ID".to_string());
    headers.push("Label".to_string());
    robot_row.push("ID".to_string());
    robot_row.push("A rdfs:label".to_string());
    for (name, prop) in &annot_props {
        let label = if &prop.label == name {
            name.split("/")
                .last()
                .unwrap()
                .split("#")
                .last()
                .unwrap()
                .to_string()
        } else {
            prop.label.clone()
        };
        headers.push(label);
        let split = if prop.multival { " SPLIT=|" } else { "" };
        robot_row.push(format!("A {name}{split}"));
    }
    headers.push("Logical Type".to_string());
    headers.push("Parent Class".to_string());
    robot_row.push("CLASS_TYPE".to_string());
    robot_row.push("C %".to_string());
    for template_string in &template_strings {
        headers.push(template_string.to_string());
        robot_row.push(format!("C {} SPLIT=|", template_string));
    }
    wtr.write_record(headers).unwrap();
    wtr.write_record(robot_row.clone()).unwrap();
    write_template_rows(&graph, &mut wtr, annot_props, &robot_row);
    if print {
        let mut axiom_num = 1;
        for axiom in axioms {
            if axiom.occurrences > threshold {
                println!("\nAXIOM {}:", axiom_num,);
                println!("{:#?}", axiom.obj);
                println!(
                    "This axiom occurs on {} class{}.",
                    axiom.occurrences,
                    if axiom.occurrences == 1 { "" } else { "es" }
                );
                println!(
                    "TEMPLATE STRING: C {}",
                    obj_string(&axiom.obj, &graph, false)
                );
                axiom_num += 1;
            }
        }
    }
    println!(
        "\nWrote template containing annotation property columns and columns for {} most common axiom formats to {}",
        &template_strings.len(),
        &output
    )
}

fn main() {
    let cli = Cli::parse();
    match &cli.command {
        Commands::Template {
            input,
            output,
            print,
        } => {
            template(input, output, *print);
        }
    }
}
