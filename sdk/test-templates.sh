#!/bin/bash
# Makes a module of every type with `fem new` and runs the tests that come with it, `fem
# conform` at both levels included, and the standard examples with all that have a
# place in one: a template is a module that works. Python ones pass pyright too.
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

lint_if_there() {
  ! python3 -m ruff --version > /dev/null 2>&1 || python3 -m ruff check -q .
  ! command -v pyright > /dev/null || pyright .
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
      (cd "$dir" && python3 -m pytest -q -rs && lint_if_there) || failed+=" $type"
      ;;
    cpp)
      { cmake -S "$dir" -B "$dir/build" "$@" > /dev/null && cmake --build "$dir/build" &&
        ctest --test-dir "$dir/build" --output-on-failure -LE examples; } || failed+=" $type"
      ;;
  esac
done

# No standard example has a bc, formulation or monolithic module. Two at a time:
# every run has threads of its own.
examples() {
  local log=$1.examples.log
  fem test --examples "mylab.my-$1" > "$log" 2>&1 || touch "$1.failed"
  echo "== standard examples: $1"
  tail -n 40 "$log"
}
export -f examples
# shellcheck disable=SC2086
printf '%s\n' $types | grep -vxE 'bc|formulation|monolithic' | xargs -P 2 -I{} bash -c 'examples {}'
for type in $types; do
  [ ! -e "$type.failed" ] || failed+=" examples-$type"
done

if [ -n "$failed" ]; then
  echo "failed:$failed"
  exit 1
fi
echo "all passed"
