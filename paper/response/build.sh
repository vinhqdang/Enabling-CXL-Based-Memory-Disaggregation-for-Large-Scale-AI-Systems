#!/bin/bash
# build.sh BUILD_DIR OUT_DIR : compile the response with the numbers and labels of the manuscript built by make_ieee.py
set -e
H=$(cd "$(dirname "$0")" && pwd); O=$(mkdir -p "$2" && cd "$2" && pwd); T=$(mktemp -d)
cp "$H/response.tex" "$H/../numbers.tex" "$H/../numbers_robust.tex" "$1/manuscript.aux" "$T"
cd "$T"; for i in 1 2 3; do pdflatex -interaction=nonstopmode response.tex > out.txt || true; done
grep -E "^!|undefined" response.log || true
grep -c PENDING response.tex | sed 's/^/pending markers (incl. definition): /'
cp response.pdf "$O/response_to_reviewers.pdf"; rm -rf "$T"
