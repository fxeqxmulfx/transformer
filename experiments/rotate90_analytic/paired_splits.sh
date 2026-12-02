#!/usr/bin/env bash
# Paired splits and exact two-sided sign tests for steps 7-12 of the
# projected normalization screen. A pair is two runs at the same depth and
# seed whose masks differ in one switch; only pairs where exactly one run
# reaches 100% held-out accuracy count. Run from experiments/rotate90_analytic.
set -euo pipefail

runs=${1:-runs}
grid="$runs/capri-projected-embedding-grid-x1.sqlite3"
cells=$(mktemp)
trap 'rm -f "$cells" "$cells.grid"' EXIT

# mask,depth,seed,first100 for every 10,000-update run of steps 8-12.
{
    awk -F, 'NR > 1 { print $1 "," $2 "," $3 "," $10 }' \
        "$runs/capri-projected-first-seven-cap10000/verified-results.csv"
    for group in first-nine-seeds29-31 first-ten-seeds37-53 \
        first-nine-seeds37-53 first-eleven-seeds59-151; do
        for summary in "$runs/capri-projected-$group-cap10000"/s*-d*/summary.csv; do
            cell=$(basename "$(dirname "$summary")")
            seed=${cell#s}
            seed=${seed%-d*}
            awk -F, -v seed="$seed" -v depth="${cell#*-d}" '
                NR == 1 { for (i = 1; i <= NF; i++) column[$i] = i; next }
                { print $column["mask"] "," depth "," seed "," $column["first100"] }
            ' "$summary"
        done
    done
} > "$cells"

# Pairs at 1,000 updates in the grid, as label|only off|only on. The masks left by
# steps 1-6 have these bits at 512; the rows switch is bits 1, 2 and 128 together.
steps1to6="(16384 | 8192 | 512 | 8 | 1024 | 256 | 4096 | 32768)"
grid_pairs() {
    sqlite3 -readonly -separator '|' "$grid" "
        WITH run AS (
            SELECT sweeps.seed, sweeps.depth, masks.mask,
                   (masks.first100 IS NOT NULL AND masks.first100 <= 1000) AS hit
            FROM masks JOIN sweeps ON masks.sweep_id = sweeps.id
            WHERE sweeps.activation = 'relu' AND sweeps.ffn_width = 32)
        SELECT '$1', sum(off.hit AND NOT on_.hit), sum(on_.hit AND NOT off.hit)
        FROM run AS off JOIN run AS on_
          ON on_.seed = off.seed AND on_.depth = off.depth AND on_.mask = off.mask + $2
        WHERE (off.mask & $2) = 0 $3;"
}
{
    grid_pairs "sweep, rows (bits 1, 2, 128)" 131 ""
    grid_pairs "sweep, before ReLU (bit 16)" 16 ""
    grid_pairs "sweep, after ReLU (bit 32)" 32 ""
    grid_pairs "step 7, final state (bit 64)" 64 "AND (off.mask & $steps1to6) = 512"
    grid_pairs "step 8, rows, final norm off" 131 "AND (off.mask & ($steps1to6 | 64)) = 512"
    grid_pairs "step 8, rows, final norm on" 131 "AND (off.mask & ($steps1to6 | 64)) = 576"
    grid_pairs "sweep outside the step-8 pool, rows" 131 "AND (off.mask & ($steps1to6 | 64)) != 512"
} > "$cells.grid"

awk -F, -v grid="$cells.grid" '
function hit(v) { return v != "" && v + 0 <= 10000 }
# Two-sided exact sign test: twice the lower binomial tail, capped at 1.
function sign(a, b,    n, k, i, c, s, p) {
    n = a + b; k = a < b ? a : b; c = 1; s = 0
    for (i = 0; i <= k; i++) { if (i > 0) c = c * (n - i + 1) / i; s += c }
    p = 2 * s / 2 ^ n
    return p > 1 ? 1 : p
}
# Two-sided Fisher exact test on the 2 x 2 table (a b / c d): the probability,
# with all margins fixed, of a table no likelier than the one observed.
function logfact(n,    i, s) { s = 0; for (i = 2; i <= n; i++) s += log(i); return s }
function table(a, b, c, d) {
    return exp(logfact(a + b) + logfact(c + d) + logfact(a + c) + logfact(b + d) \
        - logfact(a + b + c + d) - logfact(a) - logfact(b) - logfact(c) - logfact(d))
}
function fisher(a, b, c, d,    row, col, n, x, lo, hi, observed, p, s) {
    row = a + b; col = a + c; n = a + b + c + d; observed = table(a, b, c, d); s = 0
    lo = col - (n - row) > 0 ? col - (n - row) : 0; hi = row < col ? row : col
    for (x = lo; x <= hi; x++) {
        p = table(x, row - x, col - x, n - row - col + x)
        if (p <= observed * (1 + 1e-7)) s += p
    }
    return s > 1 ? 1 : s
}
function compare(name, offs, bit, seeds,    m, sd, i, j, d, a, b, only_off, only_on) {
    split(offs, m, " "); split(seeds, sd, " "); only_off = 0; only_on = 0
    for (i in m) for (j in sd) for (d = 32; d <= 128; d *= 2) {
        a = m[i] "," d "," sd[j]; b = (m[i] + bit) "," d "," sd[j]
        if (!(a in first) || !(b in first)) { print "missing run: " a " or " b > "/dev/stderr"; exit 1 }
        only_off += hit(first[a]) && !hit(first[b])
        only_on += hit(first[b]) && !hit(first[a])
    }
    printf "%-44s %4d %4d   p = %.3f\n", name, only_off, only_on, sign(only_off, only_on)
}
{ first[$1 "," $2 "," $3] = $4 }
END {
    three = "11 17 23"; five = three " 29 31"; added = "37 41 43 47 53"; ten = five " " added
    thirty = ten " 59 61 67 71 73 79 83 89 97 101 103 107 109 113 127 131 137 139 149 151"
    printf "%-44s %4s %4s\n", "at 1,000 updates", "off", "on"
    while ((getline line < grid) > 0) {
        split(line, f, "|")
        printf "%-44s %4d %4d   p = %.2g\n", f[1], f[2], f[3], sign(f[2], f[3])
        pool[f[1]] = f[2] " " f[3]
    }
    split(pool["step 8, rows, final norm off"], x, " "); split(pool["step 8, rows, final norm on"], y, " ")
    printf "%-54s p = %.2g\n", "step 8, row splits with final norm off vs on (Fisher)", fisher(x[1], x[2], y[1], y[2])
    printf "%-44s %4s %4s\n", "at 10,000 updates", "off", "on"
    compare("step 8, rows, final norm off", "512 516 528 532 544 548 560 564 2560 2564 2576 2580 2592 2596 2608 2612", 131, three)
    compare("step 9, FFN input (bit 4)", "643 659 675 691 2691 2707 2723 2739", 4, three)
    compare("step 9, before ReLU (bit 16)", "643 647 675 679 2691 2695 2723 2727", 16, three)
    compare("step 10, operand sum (bit 2048), seeds 11-31", "643 659 675 691", 2048, five)
    compare("step 10, operand sum (bit 2048), seeds 37-53", "643 659 675 691", 2048, added)
    compare("step 10, operand sum (bit 2048), ten seeds", "643 659 675 691", 2048, ten)
    compare("step 11, after ReLU (bit 32), ten seeds", "643 659", 32, ten)
    compare("step 12, before ReLU (bit 16), thirty seeds", "675", 16, thirty)
    split(thirty, sd, " "); first675 = 0; first691 = 0
    for (j in sd) for (d = 32; d <= 128; d *= 2) {
        a = first["675," d "," sd[j]]; b = first["691," d "," sd[j]]
        if (hit(a) && hit(b)) { first675 += a + 0 < b + 0; first691 += b + 0 < a + 0 }
    }
    printf "%-44s %4d %4d   p = %.3f\n", "step 12, first to 100% (675, 691)", first675, first691, sign(first675, first691)
}' "$cells"
