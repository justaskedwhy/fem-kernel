#!/usr/bin/env bash
# Runs fuzz targets one after the other, each from the examples, samples and
# seeds in the repository on: fuzz/run.sh SECONDS [TARGET]...
set -euo pipefail
cd "$(dirname "$0")/.."
seconds=${1:?how many seconds for each target?}
shift
targets=("$@")
[ ${#targets[@]} -gt 0 ] || mapfile -t targets < <(cargo +nightly fuzz list)

seeds() { # what the target reads, as files
    case $1 in
        problem_file) ls examples/*/*.toml schemas/examples/{valid,invalid}/problem/*.toml ;;
        manifest) git ls-files '*fem-module.toml' 'schemas/examples/*/manifest/*.toml' 'schemas/examples/*/lock/*.lock' ;;
        schema_from_json) ls schemas/examples/{valid,invalid}/{msg,error}/*.json ;;
        transport_message) ls schemas/examples/frames/* ;;
        weak_form) ls fuzz/seeds/weak_form/* ;;
    esac
}

for t in "${targets[@]}"; do
    corpus=fuzz/corpus/$t
    mkdir -p "$corpus"
    n=0
    for f in $(seeds "$t"); do
        cp "$f" "$corpus/seed-$((n++))"
    done
    words=()
    [ ! -f "fuzz/seeds/$t.dict" ] || words=(-dict="fuzz/seeds/$t.dict")
    echo "== $t, from $n seeds"
    cargo +nightly fuzz run "$t" -- -max_total_time="$seconds" -timeout=10 -rss_limit_mb=2048 \
        -print_final_stats=1 "${words[@]}"
done
