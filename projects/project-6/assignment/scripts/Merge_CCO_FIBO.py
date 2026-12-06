#project 6 - merge the cco and fibon combined files and reason with robot
#leveraging step 7 - run_all.py
 #1. cco
 #2. fibo
 #3. cco + fibo -->src/merged.ttl (baseline)
 #4. cco + fibo + rbidge --> src/merged_brodge.ttl
#if 1`-3 pass then the ontolgies are consistent togethere
# if 4 passes then bridge is consistent

#1 Imports
import subprocess #for robot
import sys #need for the sys.executable to run the scripts in the same environment as this script
from pathlib import Path
import urllib.request #download ROBOT if it is not already present

#2 Paths
BASE = Path(__file__).resolve().parent.parent  #the assignment folder, so the script runs from any folder
CCO_SIDE = BASE / "src" / "cco_side.ttl"  #single bfo/cco file from step0_Build_FIBO.py
FIBO_SIDE = BASE / "src" / "fibo_side.ttl"  #single fibo/commons file from tep0_Build_FIBO.py
BRIDGE = BASE / "data" / "bridge.ttl"  #hand-written bridge axioms
MERGED = BASE / "src" / "merged.ttl"  #baseline: both sides, no mappings
MERGED_BRIDGE = BASE / "src" / "merged_bridge.ttl"  #baseline + bridge axioms
REPORTS = BASE / "reports"
REPORT = REPORTS / "step0_baseline.md"

ROBOT_JAR = BASE / "tools" / "robot.jar"
ROBOT_URL = "https://github.com/ontodev/robot/releases/download/v.1.9.11/robot.jar"

#3) Get ROBOT the first time (about 80 MB), --> Project 5
if not ROBOT_JAR.exists():  #check to see if it is installed
    print("\nDownloading ROBOT to", ROBOT_JAR, flush=True)
    ROBOT_JAR.parent.mkdir(exist_ok=True)  #create the tools folder if it does not exist
    urllib.request.urlretrieve(ROBOT_URL, ROBOT_JAR)  #download robot.jar and save it to ROBOT_JAR

REPORTS.mkdir(exist_ok=True)  #create the reports folder if it does not exist

#4) Run one ROBOT command and report what happened
def run_robot(arguments):
    command = ["java", "-jar", str(ROBOT_JAR)] + arguments
    print("\n$ robot", " ".join(arguments), flush=True)  #show the command you could type yourself
    result = subprocess.run(command, cwd=BASE, capture_output=True, text=True)  #run from the assignment folder
    output = result.stdout + result.stderr

    for line in output.strip().splitlines()[-3:]:  #print only the last 3 lines, so the screen stays readable
        print("  ", line)

    #if a file uses a term without declaring it, ROBOT skips that triple and only logs an error.
    #the run would still "pass" without the axiom we meant to test, so treat that as a failure.
    if "could not be parsed" in output:
        print("   ROBOT skipped triples it could not parse (undeclared terms?)")
        return False

    #ROBOT stops with an error if the ontology is inconsistent or there are unsatisfiable classes.
    #a clean exit (returncode 0) means both checks passed, same as Project 5.
    return result.returncode == 0


#5) ROBOT merge: combine files into one
def merge(input_files, output_file):
    arguments = ["merge"]
    for path in input_files:
        arguments = arguments + ["--input", str(path)]
    arguments = arguments + ["--output", str(output_file)]
    if not run_robot(arguments):
        print("Merge failed:", output_file)
        sys.exit(1)  #stop here: there is nothing to reason over


#6) ROBOT reason with HermiT
#   HermiT, not ELK as in Project 5: FIBO uses unions and cardinality, which ELK ignores,
#   so ELK could miss a real contradiction.
#   --dump-unsatisfiable writes any class that can have no members to a file, so we can see which ones broke.
def reason(name, input_file):
    passed = run_robot([
        "reason", "--reasoner", "hermit",
        "--input", str(input_file),
        "--dump-unsatisfiable", str(REPORTS / ("unsat_" + name + ".ttl")),
        "--output", str(REPORTS / (name + "_reasoned.ttl")),
    ])
    if passed:
        print("PASS -", name, flush=True)
    else:
        print("FAIL -", name, flush=True)
    return passed


#7) The four checks, in order
results = []  #a list of (check name, passed) pairs

print("\n=== Step 0b: ROBOT merge + reason (HermiT), no mappings ===", flush=True)
results.append(("cco_side", reason("cco_side", CCO_SIDE)))
results.append(("fibo_side", reason("fibo_side", FIBO_SIDE)))

merge([CCO_SIDE, FIBO_SIDE], MERGED)
results.append(("merged", reason("merged", MERGED)))

merge([MERGED, BRIDGE], MERGED_BRIDGE)
results.append(("merged_bridge", reason("merged_bridge", MERGED_BRIDGE)))


#8) Final summary: print it and save it for the PR and slides
report = open(REPORT, "w")
report.write("# Step 0 baseline (HermiT, no mappings)\n\n")
report.write("| Check | Result |\n")
report.write("|---|---|\n")

print("\n=== Project 6 Step 0 summary ===")
all_passed = True
for name, passed in results:
    if passed:
        consistency = "CONSISTENT, 0 unsatisfiable classes"
    else:
        consistency = "FAILED (see the ROBOT messages above)"
        all_passed = False
    print(name + ":", consistency)
    report.write("| " + name + " | " + consistency + " |\n")
report.close()
print("Report:", REPORT)

#Stop with  error code if any check failed
if not all_passed:
    sys.exit(1)
