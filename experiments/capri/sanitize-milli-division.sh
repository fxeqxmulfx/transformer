#!/usr/bin/env bash
# The division grid's tests under sanitizers, a test to a process so that each run is short:
# valgrind's memcheck on the CPU engine (its kernite kernels are assembly, which no compiler
# instruments), compute-sanitizer's four tools on the GPU's replays and kernels, and
# AddressSanitizer and ThreadSanitizer on the Rust around them, the queue's threads included.
# Logs go to runs/sanitize/TOOL/TEST.log; the script fails if any run does.
set -euo pipefail

cd -- "$(dirname -- "$0")"
jobs=${1:-$(nproc)}
logs=runs/sanitize
rm -rf -- "$logs"
mkdir -p "$logs"
target=x86_64-unknown-linux-gnu

# The test binary that `cargo ARGS` builds, ARGS including `test`; a failed build prints its output.
binary() {
    local log
    log=$(cargo "$@" --release --locked --offline --no-run 2>&1) || { echo "$log" >&2; return 1; }
    grep -oP 'Executable unittests src/main.rs \(\K[^)]+' <<<"$log"
}

# The tests of `binary` whose names contain `filter`: those that run by default, or with
# `--ignored` those that are ignored, which need CUDA.
tests() {
    list() { "$1" --list --format terse "${@:3}" "$2" | sed -n 's/: test$//p' | LC_ALL=C sort; }
    if [[ ${3:-} == --ignored ]]; then list "$@"; else LC_ALL=C comm -23 <(list "$1" "$2") <(list "$1" "$2" --ignored); fi
}

# Runs `command TEST` for each test on stdin under the name `tool`, `jobs` at a time.
each() {
    local tool=$1 jobs=$2
    shift 2
    mkdir -p "$logs/$tool"
    export logs tool
    xargs -r -P "$jobs" -I{} bash -c '
        if "$@" {} > "$logs/$tool/{}.log" 2>&1; then echo "ok      $tool {}";
        else echo "FAILED  $tool {}"; fi' _ "$@"
}

plain=$(binary test)
cpu=(milli_division::cpu::tests::)
# memcheck takes seconds for each GPU test; racecheck takes minutes for each update, so the
# slower tools run the small cases, a score and an update by each graph of a depth-1 case.
gpu=(milli_division::replay::tests:: milli_division::cpu::tests::gpu_agrees
    milli_division::batch::tests::a_ milli_division::batch::tests::small milli_division::grid::tests::a_)
small=(milli_division::replay::tests::small_case milli_division::replay::tests::clip
    milli_division::batch::tests::small)

{
for filter in "${cpu[@]}"; do tests "$plain" "$filter"; done |
    each valgrind "$jobs" valgrind --tool=memcheck --error-exitcode=9 --leak-check=full \
        --errors-for-leak-kinds=definite "$plain" --exact --test-threads=1

for tool in memcheck racecheck initcheck synccheck; do
    if [[ $tool == memcheck ]]; then filters=("${gpu[@]}"); else filters=("${small[@]}"); fi
    for filter in "${filters[@]}"; do tests "$plain" "$filter" --ignored; done |
        each "$tool" 1 compute-sanitizer --tool "$tool" --error-exitcode 9 \
            "$plain" --ignored --exact --test-threads=1
done

for sanitizer in address thread; do
    built=$(RUSTFLAGS="-Zsanitizer=$sanitizer -C target-cpu=native" \
        binary +nightly -Zbuild-std test --target "$target" --target-dir "target/$sanitizer")
    tests "$built" milli_division |
        ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 TSAN_OPTIONS=halt_on_error=1 \
        each "$sanitizer" "$jobs" "$built" --exact --test-threads=1
done
} | tee "$logs/summary"
grep -h '^FAILED' "$logs/summary" && exit 1
echo "All sanitizer runs passed: $(grep -c '^ok' "$logs/summary")"
