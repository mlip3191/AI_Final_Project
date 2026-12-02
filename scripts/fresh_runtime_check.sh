#!/usr/bin/env bash
# Phase 8 (docs/PLAN.md Prompt 8): use the six submission files exactly as a grader would, in a brand-new runtime,
# and print PASS or FAIL for every check. Needs a CUDA GPU; in Colab, run notebooks/fresh_check.ipynb.
#
#   bash scripts/fresh_runtime_check.sh <folder with the six files> <data/splits/test.csv> <new work folder>
#
# The work folder starts with only the six files. The grader's own commands (unzip, pip install, python predict.py)
# run here; the checks between them are in scripts/fresh_runtime_check.py. test.csv is read for its input columns
# only (essay_id, prompt_id, prompt, essay), never its labels. Exits 1 if any check failed.
set -uo pipefail

if [ $# -ne 3 ]; then
    echo "usage: bash $0 <folder with the six files> <test.csv> <new work folder>" >&2
    exit 2
fi
SUBMISSION=$(cd "$1" && pwd)
TEST_CSV=$(cd "$(dirname "$2")" && pwd)/$(basename "$2")
WORK=$3
CHECK="python $(cd "$(dirname "$0")" && pwd)/fresh_runtime_check.py"
FAILED=0

step() { printf '\n== %s\n' "$1"; }

step "The six files"
$CHECK files "$SUBMISSION" "$WORK" || FAILED=1
cd "$WORK" || exit 1

step "unzip model.zip into model/"
if unzip -q model.zip -d model/; then $CHECK model . || FAILED=1; else echo "FAIL  unzip model.zip"; FAILED=1; fi

step "pip install -r requirements.txt"
if pip install -q -r requirements.txt; then
    echo "PASS  pip install -r requirements.txt"
else
    echo "FAIL  pip install -r requirements.txt"
    FAILED=1
fi
$CHECK versions . || FAILED=1

step "prompt_examples.jsonl under the installed versions"
$CHECK examples . || FAILED=1

step "Inputs: all test essays (no labels), one essay, edge cases"
$CHECK inputs . "$TEST_CSV" || FAILED=1

for name in one evaluation edge_cases; do
    step "python predict.py --model-dir model/ --input $name.csv --output ${name}_pred.csv"
    python predict.py --model-dir model/ --input "$name.csv" --output "${name}_pred.csv" 2> "$name.log"
    status=$?
    grep '^\[predict\]' "$name.log"
    if [ $status -ne 0 ]; then
        echo "FAIL  predict.py on $name.csv exited with status $status; the end of $name.log:"
        tail -n 20 "$name.log"
        FAILED=1
    fi
done

step "Outputs"
$CHECK outputs . || FAILED=1

echo
if [ $FAILED -eq 0 ]; then echo "ALL CHECKS PASSED"; else echo "SOME CHECKS FAILED (see FAIL lines above)"; fi
exit $FAILED
