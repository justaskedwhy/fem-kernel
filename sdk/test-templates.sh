#!/bin/bash
# Makes a module of every type with `fem new` and runs the test that comes with it.
#
#   sdk/test-templates.sh python|cpp [<cmake option>...]
#
# `fem` must be on the PATH, and the SDK installed: for python3, or in a folder
# named by CMAKE_PREFIX_PATH.
set -euo pipefail

lang=$1
shift
types="bc element form_compiler form_transform formulation function_space linalg
       mesh_transform mesher monolithic postprocessor quadrature time_integrator writer"
work=$(mktemp -d)
echo "in $work"
cd "$work"

ruff_if_there() {
  ! python3 -m ruff --version > /dev/null 2>&1 ||
    python3 -m ruff check -q .
}

for type in $types; do
  fem new --lang "$lang" "$type" "mylab.my-$type"
done

failed=""
for type in $types; do
  echo "== $lang $type"
  dir=mylab.my-$type
  case $lang in
    python)
      (cd "$dir" && python3 -m pytest -q && ruff_if_there) || failed+=" $type"
      ;;
    cpp)
      { cmake -S "$dir" -B "$dir/build" "$@" > /dev/null && cmake --build "$dir/build" &&
        ctest --test-dir "$dir/build" --output-on-failure; } || failed+=" $type"
      ;;
  esac
done

if [ -n "$failed" ]; then
  echo "failed:$failed"
  exit 1
fi
echo "all passed"
