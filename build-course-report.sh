#!/bin/sh
set -eu
report_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$report_dir"
mkdir -p build-course-report/cache

# Keep temporary files and font caches together; no changes to system TeX.
export XDG_CACHE_HOME="$report_dir/build-course-report/cache"
latexmk -Werror -pdf \
  -interaction=nonstopmode -halt-on-error -file-line-error \
  -outdir=build-course-report main.tex
cp build-course-report/main.pdf course-report.pdf
printf '\nPDF: %s/course-report.pdf\n' "$report_dir"
