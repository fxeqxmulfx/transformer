#!/usr/bin/env bash
# Reproduce the four-block modular-division experiments. Each CSV resumes by trial and seed.
set -euo pipefail
cd "$(dirname "$0")"
mode=${1:?select historical, tune, capacity, quartet, schedule, validate, aspect, quant_capacity, repair, paired64, nvfp4, mosaic, mosaic_rotation, mosaic_tune, mosaic_cross, capri_coverage, capri_coverage_long, four_bit_ports, four_bit_ports_long, four_bit_1000, native_nvfp4, three_plus_one, native_conversion, coin_alternatives, nibble_default, fitted_4x8, peak_slots, profile, or all}
out=${2:?provide the results directory}
mkdir -p "$out"
bin=target/release/rotate90-analytic
tuning=11,17,23
six=11,17,23,31,47,71
fresh=31,47,71,101,137,181
adam=0.9,0.98,1e-8
small_silu="wsd:20:500,200,0.1,0.01,0.01,$adam"
small_relu="wsd:40:1000,400,0.02,0.03,0.03,$adam"
wide="anneal:10,100,0.1,0.03,0.03,$adam"
legacy="anneal:20,200,0.2,0.01,0.01,$adam"

historical() {
    "$bin" capri-micro 16 4 16 "$out/historical-full-d4.csv" 17 "$legacy" --full-table
    "$bin" capri-micro 16 8 16 "$out/historical-full-d8.csv" 17 "anneal:5,50,0.2,0.03,0.03,$adam" --full-table
    for i in 1 2 3 4 5; do
        "$bin" capri-micro 16 4 16 "$out/time/$i-reference.csv" 17 "$legacy"
        "$bin" capri-micro 16 4 16 "$out/time/$i-narrow.csv" 17 "$legacy" --narrow
    done
}

tune() {
    local trials=()
    for plan in anneal:20 wsd:20:500; do
        for lr in 0.05 0.1 0.2; do
            for wd in 0.01 0.03; do
                trials+=("$plan,200,$lr,$wd,$wd,$adam")
            done
        done
    done
    trials+=("anneal:40,400,0.01,0.01,0.01,$adam" "anneal:40,400,0.02,0.03,0.03,$adam"
             "anneal:40,400,0.05,0.03,0.03,$adam" "$small_relu" "anneal:80,800,0.02,0.03,0.03,$adam")
    for gate in silu relu; do
        "$bin" "capri-micro-v1-$gate" 16 4 16 "$out/tune" "$tuning" "${trials[@]}"
    done
}

capacity() {
    for shape in '8 4 8' '8 4 16' '16 2 16' '16 4 8' '24 4 8'; do
        read -r w d h <<< "$shape"
        "$bin" capri-micro-v1-silu "$w" "$d" "$h" "$out/capacity" "$tuning" "$small_silu" "$wide" --narrow
    done
    for gate in silu relu; do
        local trial=$small_silu
        if [[ $gate == relu ]]; then trial=$small_relu; fi
        "$bin" "capri-micro-v1-$gate" 16 4 16 "$out/full" "$six" "$trial" --narrow --full-table
        for shape in '24 24' '32 32' '64 64' '32 64' '64 32' '128 32'; do
            read -r w h <<< "$shape"
            "$bin" "capri-micro-v1-$gate" "$w" 4 "$h" "$out/full" "$six" "$wide" --narrow --full-table
        done
    done
}

quartet() {
    for forward in bf16 46; do
        local flags=(--narrow --full-table)
        if [[ $forward == 46 ]]; then flags+=(--forward46); fi
        for encoder in pivot eden lane; do
            for w in 16 24 32 64; do
                local trial=$wide
                if [[ $w == 16 ]]; then trial=$small_silu; fi
                "$bin" capri-micro-v1-silu "$w" 4 "$w" "$out/final" "$six" "$trial" "--backward=$encoder" "${flags[@]}"
            done
        done
    done
}

schedule() {
    local finalist=("anneal:10,150,0.1,0.03,0.03,$adam" "wsd:10:500,100,0.05,0.01,0.01,$adam" "wsd:20:500,150,0.1,0.01,0.01,$adam")
    for shape in '24 24' '32 32' '64 64' '64 128' '128 128'; do
        read -r w h <<< "$shape"
        "$bin" capri-micro-v1-silu "$w" 4 "$h" "$out/fast" "$tuning" "anneal:10,100,0.08,0.01,0.01,$adam" "${finalist[@]}" --narrow --full-table
    done
    "$bin" capri-micro-v1-silu 64 4 64 "$out/schedule" "$fresh" "${finalist[@]}" --narrow --full-table
    for encoder in eden lane pivot; do
        for w in 64 128; do
            "$bin" capri-micro-v1-silu "$w" 4 "$w" "$out/schedule" "$tuning" \
                "anneal:20,200,0.05,0.03,0.03,$adam" "wsd:20:1000,200,0.08,0.01,0.01,$adam" \
                --narrow --full-table --forward46 "--backward=$encoder"
        done
    done
}

validate() {
    # Four blocks, testing every supported shape below 3,600 trainable weights.
    for shape in '8 8' '8 16' '8 24' '8 32' '16 8'; do
        read -r w h <<< "$shape"
        "$bin" capri-micro-v1-silu "$w" 4 "$h" "$out/below" "$tuning" "$small_silu" "$wide" \
            "anneal:80,800,0.02,0.03,0.03,$adam" --narrow --full-table
    done
    for w in 16 24 32; do
        "$bin" capri-micro-v1-silu "$w" 4 "$w" "$out/validate" "$tuning" \
            "anneal:20,200,0.05,0.03,0.03,$adam" --narrow --full-table --forward46 --backward=eden
    done
    "$bin" capri-micro-v1-silu 64 4 64 "$out/validate" "$fresh" \
        "anneal:20,200,0.05,0.03,0.03,$adam" --narrow --full-table --forward46 --backward=eden
}

aspect() {
    # Vary the hidden width independently to look below W64/H64 under Four Over Six.
    local trial="anneal:20,200,0.05,0.03,0.03,$adam"
    for shape in '16 24' '16 32' '24 16' '24 32' '32 16' '32 64' '64 16' '64 24' '64 32'; do
        read -r w h <<< "$shape"
        "$bin" capri-micro-v1-silu "$w" 4 "$h" "$out/aspect" "$tuning" "$trial" \
            --narrow --full-table --forward46 --backward=eden
    done
    for encoder in pivot lane; do
        for shape in '32 64' '64 32'; do
            read -r w h <<< "$shape"
            "$bin" capri-micro-v1-silu "$w" 4 "$h" "$out/aspect" "$tuning" "$trial" \
                --narrow --full-table --forward46 "--backward=$encoder"
        done
    done
}

quant_capacity() {
    # Exhaust the trainer's supported four-block shapes through the W32/H64 parameter count.
    local trial="anneal:20,200,0.05,0.03,0.03,$adam"
    for w in 8 16 24 32 64 128; do
        for h in 8 16 24 32 64 128 256 512; do
            if ((97*w + 8*w*h > 19488)); then continue; fi
            local destination=$out/aspect
            if ((w == h && w >= 16)); then destination=$out/validate; fi
            "$bin" capri-micro-v1-silu "$w" 4 "$h" "$destination" "$tuning" "$trial" \
                --narrow --full-table --forward46 --backward=eden
        done
    done
    for encoder in eden lane pivot; do
        "$bin" capri-micro-v1-silu 32 4 64 "$out/aspect-confirm" "$fresh" "$trial" \
            --narrow --full-table --forward46 "--backward=$encoder"
    done
}

repair() {
    local original=11,17,23,31,47,71,101,137,181
    local confirm=211,223,227,229,233,239,241,251,257
    local base="anneal:20,200,0.05,0.03,0.03,$adam"
    local selected_short="wsd:20:500,200,0.035,0.03,0.03,$adam"
    local selected_long="anneal:30,400,0.035,0.03,0.03,$adam"
    local model=("$bin" capri-micro-v1-silu 32 4 64)
    local flags=(--narrow --full-table --forward46)
    "${model[@]}" "$out/tune" "$original" --backward=lane "${flags[@]}" \
        "anneal:20,200,0.035,0.03,0.03,$adam" "anneal:20,200,0.065,0.03,0.03,$adam" \
        "anneal:20,200,0.04,0.06,0.06,$adam" "anneal:20,200,0.035,0.1,0.1,$adam" \
        "wsd:20:1800,400,0.05,0.03,0.03,$adam"
    for encoder in eden lane variance stratified; do
        local directory=tune
        if [[ $encoder == variance || $encoder == stratified ]]; then directory=encode; fi
        "${model[@]}" "$out/$directory" "$original" "--backward=$encoder" "${flags[@]}" \
            "$base" "$selected_short" "$selected_long"
        "${model[@]}" "$out/confirm" "$confirm" "--backward=$encoder" "${flags[@]}" \
            "$base" "$selected_short" "$selected_long"
    done
}

paired64() {
    local cosine="anneal:20,200,0.05,0.03,0.03,$adam"
    local hold="wsd:20:500,200,0.035,0.03,0.03,$adam"
    local encoders=(eden lane eden lane)
    local schedules=("$cosine" "$cosine" "$hold" "$hold")
    local seed slot arm
    # Each configuration occupies each timing position equally often.
    for ((seed=50000; seed<50064; seed++)); do
        for ((slot=0; slot<4; slot++)); do
            arm=$(((seed + slot) % 4))
            "$bin" capri-micro-v1-silu 32 4 64 "$out" "$seed" "${schedules[arm]}" \
                --narrow --full-table --forward46 "--backward=${encoders[arm]}"
        done
    done
}

micro_recipe() {
    local name=$1
    shift
    local flags=("--recipe=$name")
    case "$name" in
        eden-46) flags=(--backward=eden --forward46) ;;
        # Preserve the original local-gradient measurements and CSV names.
        capri-nvfp4) flags=(--recipe=capri-nvfp4-v1) ;;
        capri-nvfp4-identity) flags=(--recipe=capri-nvfp4-v1 --backward-rotation=identity) ;;
    esac
    "$bin" capri-micro-v1-silu 32 4 64 "$@" --narrow --full-table "${flags[@]}"
}

# Replay the decoded, 24-bit Capri control used in the original comparisons.
micro_reference() {
    case "$1" in
        capri-nvfp4|capri-nvfp4-identity) micro_recipe "$@" --decoded-nvfp4 --rounding-coins=24 ;;
        *) micro_recipe "$@" ;;
    esac
}

nvfp4_sweep() {
    local comparison=$1
    local trial="wsd:20:500,200,0.035,0.03,0.03,$adam"
    local seeds=(11 17 23 31 47 71 101 137 181)
    local i slot seed arm
    for ((i=61000; i<61032; i++)); do seeds+=("$i"); done
    local recipes=(eden-46 quartet-mixed nvidia)
    if [[ $comparison == mosaic || $comparison == rotation ]]; then
        recipes=(four-over-six-nvidia quartet-mixed nvidia mosaic capri-nvfp4)
        for ((i=62000; i<62032; i++)); do seeds+=("$i"); done
        if [[ $comparison == rotation ]]; then recipes=(capri-nvfp4 capri-nvfp4-identity); fi
    fi
    for i in "${!seeds[@]}"; do
        seed=${seeds[i]}
        for ((slot=0; slot<${#recipes[@]}; slot++)); do
            arm=$(((i + slot) % ${#recipes[@]}))
            micro_reference "${recipes[arm]}" "$out" "$seed" "$trial"
        done
    done
}

nvfp4() { nvfp4_sweep original; }
mosaic() { nvfp4_sweep mosaic; }
mosaic_rotation() { nvfp4_sweep rotation; }

mosaic_tune() {
    local original=11,17,23,31,47,71,101,137,181
    local recipes=(quartet-mixed mosaic capri-nvfp4 capri-nvfp4-identity)
    local trials=("wsd:20:500,200,0.035,0.03,0.03,$adam"
                 "wsd:20:500,200,0.025,0.03,0.03,$adam"
                 "wsd:20:500,200,0.05,0.03,0.03,$adam"
                 "anneal:20,200,0.05,0.03,0.03,$adam")
    local selected=() name trial seed slot arm
    rustc --edition=2024 -O tools/mosaic_results.rs -o "$out/mosaic-results"
    for name in "${recipes[@]}"; do
        micro_reference "$name" "$out/tune" "$original" "${trials[@]}"
        trial=$("$out/mosaic-results" select "$out/tune/capri-micro-v1-silu-w32-d4-h64-narrow-$name-full.csv")
        selected+=("$trial")
    done
    # Interleave fresh runs after selecting every schedule on the original nine seeds.
    for ((seed=63000; seed<63032; seed++)); do
        for ((slot=0; slot<4; slot++)); do
            arm=$(((seed + slot) % 4))
            micro_reference "${recipes[arm]}" "$out/confirm" "$seed" "${selected[arm]}"
        done
    done
}

capri_coverage() {
    local scopes=(recipe all-projections all-weights)
    local seeds=(11 17 23 31 47 71 101 137 181)
    local epochs=200
    if [[ $mode == capri_coverage_long ]]; then
        scopes=(recipe all-weights)
        seeds=()
        epochs=400
    fi
    local trial="wsd:20:500,$epochs,0.035,0.03,0.03,$adam"
    local i slot scope seed
    for ((seed=64000; seed<64032; seed++)); do seeds+=("$seed"); done
    for i in "${!seeds[@]}"; do
        for ((slot=0; slot<${#scopes[@]}; slot++)); do
            scope=${scopes[(i+slot)%${#scopes[@]}]}
            local flags=()
            if [[ $scope != recipe ]]; then flags=("--nvfp4-coverage=$scope"); fi
            micro_reference capri-nvfp4 "$out" "${seeds[i]}" "$trial" "${flags[@]}"
        done
    done
}

four_bit_ports() {
    local recipes=(capri-nvfp4 capri-mxfp4 capri-int4)
    local epochs=200 arms=6 seed_end=65032
    if [[ $mode == four_bit_ports_long ]]; then
        epochs=400 arms=3 seed_end=65009
    fi
    local trial="wsd:20:500,$epochs,0.035,0.03,0.03,$adam"
    local seed slot arm
    for ((seed=65000; seed<seed_end; seed++)); do
        for ((slot=0; slot<arms; slot++)); do
            arm=$(((seed-65000+slot)%arms))
            local flags=()
            if ((arm>=3 || epochs==400)); then flags=(--four-bit-coverage=all-weights); fi
            micro_reference "${recipes[arm%3]}" "$out" "$seed" "$trial" "${flags[@]}"
        done
    done
}

four_bit_1000() {
    local formats=(capri-nvfp4 capri-mxfp4 capri-int4)
    local comparisons=(mosaic quartet-mixed nvidia four-over-six-nvidia)
    local trial="wsd:20:500,1000,0.035,0.03,0.03,$adam"
    local seed slot arm name
    for ((seed=65000; seed<65032; seed++)); do
        for ((slot=0; slot<16; slot++)); do
            arm=$(((seed-65000+slot)%16))
            local flags=()
            if ((arm<12)); then
                name=${formats[arm%3]}
                if ((arm>=6)); then flags+=(--backward-rotation=identity); fi
                if (((arm/3)%2)); then flags+=(--four-bit-coverage=all-weights); fi
            else
                name=${comparisons[arm-12]}
            fi
            micro_reference "$name" "$out" "$seed" "$trial" "${flags[@]}"
        done
    done
}

native_nvfp4() {
    local trial="wsd:20:500,1000,0.035,0.03,0.03,$adam"
    local group slot arm first seeds recipe
    for ((group=0; group<8; group++)); do
        first=$((65000+4*group))
        seeds=$(seq -s, "$first" "$((first+3))")
        for ((slot=0; slot<6; slot++)); do
            arm=$(((group+slot)%6))
            recipe=capri-nvfp4
            local flags=()
            if ((arm==2 || arm==3)); then recipe=mosaic; fi
            if ((arm%2==0)); then flags+=(--native-nvfp4); else flags+=(--decoded-nvfp4); fi
            if [[ $recipe == capri-nvfp4 ]]; then flags+=(--rounding-coins=24); fi
            if ((arm>=4)); then flags+=(--four-bit-coverage=all-weights); fi
            micro_recipe "$recipe" "$out" "$seeds" "$trial" "${flags[@]}"
        done
    done
}

three_plus_one() {
    local trial="wsd:20:500,1000,0.035,0.03,0.03,$adam"
    local group slot arm first seeds coins
    for ((group=0; group<8; group++)); do
        first=$((65000+4*group))
        seeds=$(seq -s, "$first" "$((first+3))")
        for ((slot=0; slot<4; slot++)); do
            arm=$(((group+slot)%4))
            coins=4
            if ((arm%2)); then coins=3+1; fi
            local flags=(--native-nvfp4 "--rounding-coins=$coins")
            if ((arm>=2)); then flags+=(--four-bit-coverage=all-weights); fi
            micro_recipe capri-nvfp4 "$out" "$seeds" "$trial" "${flags[@]}"
        done
    done
}

# Compare encoders at the fastest mixed and all-weights policies observed in the coin sweep.
native_conversion() {
    local trial="wsd:20:500,1000,0.035,0.03,0.03,$adam"
    local group slot arm first seeds
    for ((group=0; group<8; group++)); do
        first=$((65000+4*group))
        seeds=$(seq -s, "$first" "$((first+3))")
        for ((slot=0; slot<4; slot++)); do
            arm=$(((group+slot)%4))
            local flags=(--native-nvfp4)
            if ((arm%2)); then flags+=(--native-convert); fi
            if ((arm>=2)); then
                flags+=(--four-bit-coverage=all-weights --rounding-coins=3+1)
            else
                flags+=(--rounding-coins=24)
            fi
            micro_recipe capri-nvfp4 "$out" "$seeds" "$trial" "${flags[@]}"
        done
    done
}

coin_alternatives() {
    local trial="wsd:20:500,1000,0.035,0.03,0.03,$adam"
    local policies=(3+1 2+2 3)
    local group slot arm first seeds
    for ((group=0; group<8; group++)); do
        first=$((65000+4*group))
        seeds=$(seq -s, "$first" "$((first+3))")
        for ((slot=0; slot<6; slot++)); do
            arm=$(((group+slot)%6))
            local flags=(--native-convert "--rounding-coins=${policies[arm%3]}")
            if ((arm>=3)); then flags+=(--four-bit-coverage=all-weights); fi
            micro_recipe capri-nvfp4 "$out" "$seeds" "$trial" "${flags[@]}"
        done
    done
}

# The 4x8 default against 24-bit draws at both coverages, interleaved by seed group.
nibble_default() {
    local trial="wsd:20:500,1000,0.035,0.03,0.03,$adam"
    local policies=(24 4x8)
    local group slot arm first seeds
    for ((group=0; group<8; group++)); do
        first=$((65000+4*group))
        seeds=$(seq -s, "$first" "$((first+3))")
        for ((slot=0; slot<4; slot++)); do
            arm=$(((group+slot)%4))
            local flags=(--native-convert "--rounding-coins=${policies[arm%2]}")
            if ((arm>=2)); then flags+=(--four-bit-coverage=all-weights); fi
            micro_recipe capri-nvfp4 "$out" "$seeds" "$trial" "${flags[@]}"
        done
    done
}

# Equal work for both encoders. Timings include the trainer's epoch evaluations.
fitted_4x8() {
    local trial="hold:20,100,0.035,0.03,0.03,$adam"
    local seed coins
    for ((seed=65999; seed<66008; seed++)); do
        local dest="$out/measured" policies=(4x8 4x8-fit)
        if ((seed == 65999)); then dest="$out/warmup"; fi
        if ((seed % 2)); then policies=(4x8-fit 4x8); fi
        for coins in "${policies[@]}"; do
            micro_recipe capri-nvfp4 "$dest" "$seed" "$trial" --whole \
                --four-bit-coverage=all-weights --native-convert "--rounding-coins=$coins"
        done
    done
}

# Compare binaries from before and after peak scratch reuse without changing the 24-bit draw.
peak_slots() {
    local base=${CAPRI_REFERENCE_BIN:?set CAPRI_REFERENCE_BIN to the pre-change executable}
    local trial="wsd:20:500,1000,0.035,0.03,0.03,$adam"
    local group slot arm first seeds exe label coins recipe
    for label in previous current; do
        exe=$bin
        recipe=capri-nvfp4-v1
        if [[ $label == previous ]]; then exe=$base; recipe=capri-nvfp4; fi
        "$exe" capri-micro-v1-silu 32 4 64 "$out/warmup/$label" 64999 \
            "wsd:2:2,3,0.035,0.03,0.03,$adam" "--recipe=$recipe" --native-convert --rounding-coins=24 --narrow --full-table
    done
    for ((group=0; group<8; group++)); do
        first=$((65000+4*group))
        seeds=$(seq -s, "$first" "$((first+3))")
        for ((slot=0; slot<6; slot++)); do
            arm=$(((group+slot)%6))
            label=current
            exe=$bin
            coins=24
            recipe=capri-nvfp4-v1
            if ((arm%3==0)); then label=previous; exe=$base; recipe=capri-nvfp4; fi
            if ((arm%3==2)); then coins=2+2; fi
            local flags=(--native-convert "--rounding-coins=$coins")
            if ((arm>=3)); then flags+=(--four-bit-coverage=all-weights); fi
            "$exe" capri-micro-v1-silu 32 4 64 "$out/$label" "$seeds" "$trial" \
                "--recipe=$recipe" --narrow --full-table "${flags[@]}"
        done
    done
}

mosaic_cross() {
    # Complete the two missing rotation-by-rate cells on the confirmation split.
    local seed slot
    for ((seed=63000; seed<63032; seed++)); do
        for slot in 0 1; do
            if (((seed + slot) % 2 == 0)); then
                micro_reference capri-nvfp4 "$out" "$seed" "wsd:20:500,200,0.035,0.03,0.03,$adam"
            else
                micro_reference capri-nvfp4-identity "$out" "$seed" "wsd:20:500,200,0.025,0.03,0.03,$adam"
            fi
        done
    done
}

profile() {

    # A fresh directory is needed so the CSV resume logic actually trains during the trace.
    local dir
    dir=$(mktemp -d "$out/profile.XXXXXX")
    for kernel in reference narrow; do
        local flags=()
        if [[ $kernel == narrow ]]; then flags+=(--narrow); fi
        nsys profile --trace=cuda --sample=none --cpuctxsw=none --stats=true -o "$dir/$kernel" \
            "$bin" capri-micro 16 4 16 "$dir/$kernel.csv" 17 "anneal:2,3,0.2,0.01,0.01,$adam" "${flags[@]}"
    done
}

case "$mode" in
    historical|tune|capacity|quartet|schedule|validate|aspect|quant_capacity|repair|paired64|nvfp4|mosaic|mosaic_rotation|mosaic_tune|mosaic_cross|capri_coverage|profile) "$mode" ;;
    capri_coverage_long) capri_coverage ;;
    four_bit_ports|four_bit_ports_long) four_bit_ports ;;
    four_bit_1000|native_nvfp4|three_plus_one|native_conversion|coin_alternatives|nibble_default|fitted_4x8|peak_slots) "$mode" ;;
    all) historical; tune; capacity; quartet; schedule; validate; aspect; quant_capacity ;;
    *) echo "unknown sweep: $mode" >&2; exit 2 ;;
esac
