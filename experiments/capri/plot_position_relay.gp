# Run with gnuplot -c plot_position_relay.gp RUN_DIRECTORY LAST_SHOWN_UPDATE.
directory = ARG1
last_update = int(ARG2)
set terminal pngcairo size 1536,810 enhanced font "DejaVu Sans,12"
set output sprintf("%s/relay-validation.png", directory)
set datafile separator ","
set datafile columnheaders
set border 3 lw 1.2 lc rgb "#465569"
set tics out nomirror
set grid ytics lc rgb "#dce3eb" lw 0.8
set xrange [0:last_update]
set yrange [-2:103]
set xtics last_update / 4
set ytics 25
set xlabel "Training updates"
set ylabel "Both prompts correct (%)"
set style line 1 lc rgb "#716b79" lw 1.8 dt 3
set style line 2 lc rgb "#0072B2" lw 2.2
set style line 3 lc rgb "#D55E00" lw 2.2 dt 2
set key outside bottom center horizontal

rules = "nope rope lerope"
labels = "NoPE RoPE LeRoPE"
architectures = "l3-p2 l4-p1"
set multiplot layout 2,3 title "Capri | Four-hop positional relay\n16 validation pairs per configuration" font ",17"
do for [model=1:2] {
    do for [seed in "11 17 23"] {
        set title sprintf("%s | Seed %s", model == 1 ? "3 layers, 2 passes" : "4 layers, 1 pass", seed)
        path = sprintf("%s/bit-%s-seed%s/validation.csv", directory, word(architectures, model), seed)
        plot for [i=1:3] path using (strcol(1) eq word(rules,i) ? $2 : 1/0):(100.0 * $4 / $3) \
            with lines ls i title word(labels,i)
    }
}
unset multiplot
