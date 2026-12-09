import csv
import os


def csv2dict(input):
    """
    Make a dict from a CSV with an ontology ID column
    """
    with open(input, "r", encoding="UTF-8") as f:
        reader = csv.DictReader(f)
        output = {}
        for row in reader:
            if "ID" in row.keys():
                id = row["ID"].strip()
            output[id] = row
        return output


def dict2csv(input, output):
    """
    Make a CSV from a dict with an ontology ID column
    """
    indices = [i for i in input.keys()]
    fieldnames = [i for i in input[indices[0]].keys()]
    indices = sorted(indices)
    with open(output, "w", newline="\n", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for index in indices:
            writer.writerow(input[index])
    print(f"Wrote {output}")


def preprocess_definitions(defs, edit):
    new_edit = {}
    edit_count = 0
    for index, rowdict in edit.items():
        if rowdict["Improved Definition"] == "":
            continue
        defs[index]["definition"] = rowdict["Improved Definition"]
        edit_count += 1
    print(f"Moved {edit_count} newly improved definitions to definition table")
    missing_parent_count = 0
    missing_article_count = 0
    for index, rowdict in defs.items():
        defn = rowdict["definition"]
        parent = rowdict["SubClass Of"]
        def_parent = parent
        parent = parent.split("|")
        if len(parent) > 1:
            for p in parent:
                if " some " not in p and " only " not in p:
                    def_parent = parent.pop(parent.index(p))
                    break
            if len(parent) > 1:
                continue
        source = rowdict["is curated in ontology"]
        if source != "https://www.commoncoreontologies.org/ArtifactOntology":
            continue
        if def_parent.lower() not in defn.lower():
            error = "No parent in definition"
            edit_row = rowdict.copy()
            edit_row["Error"] = error
            edit_row["Suggested Definition"] = ""
            edit_row["Improved Definition"] = ""
            new_edit[index] = edit_row
            missing_parent_count += 1
            continue
        words = defn.split(" ")
        if words[0].lower() not in ["a", "an"]:
            error = "Missing article"
            edit_row = rowdict.copy()
            edit_row["Error"] = error
            first_letter = words[0][0]
            a = "A"
            if first_letter.lower() in "aeiou":
                a = "An"
            edit_row["Suggested Definition"] = f"{a} {defn}"
            edit_row["Improved Definition"] = ""
            new_edit[index] = edit_row
            missing_article_count += 1
            continue
    print(f"Found {missing_parent_count} terms without parent in definition")
    print(f"Found {missing_article_count} terms without article in definition")
    return defs, new_edit


def main():
    enriched_file = os.path.join("data", "definitions_enriched.csv")
    if os.path.isfile(enriched_file):
        defs = csv2dict(enriched_file)
    else:
        defs = csv2dict(os.path.join("data", "definitions.csv"))
    edit_file = os.path.join("data", "definitions_edit.csv")
    if os.path.isfile(edit_file):
        edit = csv2dict(edit_file)
    else:
        edit = {}
    defs, edit = preprocess_definitions(defs, edit)
    dict2csv(defs, enriched_file)
    if len(edit.keys()) > 0:
        dict2csv(edit, edit_file)


if __name__ == "__main__":
    main()
