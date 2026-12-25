#!/bin/bash
# Makes a module of every type with `fem new` and runs the tests that come with it, `fem
# conform` at both levels included, and the standard examples with those that
# run in them as they are.
#
#   sdk/test-templates.sh python|cpp [<cmake option>...]
#
# `fem` must be on the PATH, and the SDK installed: for python3, or in a folder
# named by CMAKE_PREFIX_PATH.
set -euo pipefail

lang=$1
shift
types="bc element form_compiler form_transform formulation function_space linalg
       mesh_transform mesher monolithic postprocessor provider quadrature time_integrator writer"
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
      (cd "$dir" && python3 -m pytest -q -rs && ruff_if_there) || failed+=" $type"
      ;;
    cpp)
      { cmake -S "$dir" -B "$dir/build" "$@" > /dev/null && cmake --build "$dir/build" &&
        ctest --test-dir "$dir/build" --output-on-failure -LE examples; } || failed+=" $type"
      ;;
  esac
done

# The templates that take part in the examples as they are.
for type in time_integrator quadrature mesh_transform provider; do
  echo "== $lang standard examples: $type"
  fem test --examples "mylab.my-$type" || failed+=" examples-$type"
done

if [ -n "$failed" ]; then
  echo "failed:$failed"
  exit 1
fi
echo "all passed"
