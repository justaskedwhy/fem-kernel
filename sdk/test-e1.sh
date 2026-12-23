#!/bin/bash
# Runs example E1 with the linear solver example of an SDK in the place of the
# built-in one. E1 checks its own convergence rates, so it fails on a wrong answer.
#
#   sdk/test-e1.sh python|cpp
#
# `fem` must be on the PATH, FEM_BUILTIN_MODULES must name the reference modules,
# and the example must be installed or built in its folder.
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
work=$(mktemp -d)

# e1 <module folder> <tier>: leaves only the drivers of that tier in the manifest.
e1() {
  local name
  name=$(basename "$1")
  echo "== E1 with $name in $2"
  mkdir -p "$work/$2/modules"
  cp -R "$1" "$work/$2/modules/$name"
  python3 - "$work/$2/modules/$name/fem-module.toml" "$2" <<'EOF'
import re, sys
path, tier = sys.argv[1:]
text = open(path).read()
drivers = re.findall(r"\[\[entry\.driver\]\]\n(?:[^\[\n].*\n)*", text)
mine = [d for d in drivers if f'tier = "{tier}"' in d]
assert mine, f"no driver of tier {tier}"
for d in drivers:
    text = text.replace(d, "" if d not in mine else d)
open(path, "w").write(text)
EOF
  fem run "$root/examples/E01_poisson/problem.toml" --project "$work/$2" --dev \
    --set "linalg.default.use=example.$name@^0.1"
}

case $1 in
  python) e1 "$root/sdk/python/examples/scipy_direct" T1 ;;
  cpp)
    e1 "$root/sdk/cpp/examples/eigen_direct" T2
    e1 "$root/sdk/cpp/examples/eigen_direct" T1
    ;;
esac
