# Run with gnuplot -c plot_lerope_pair.gp RUN_DIRECTORY UPDATE_CAP.
directory = ARG1
cap = int(ARG2)
set terminal pngcairo size 1536,540 enhanced font "DejaVu Sans,12"
set output sprintf("%s/validation-accuracy.png", directory)
set datafile separator ","
set datafile columnheaders
set border 3 lw 1.2 lc rgb "#465569"
set tics out nomirror
set grid ytics lc rgb "#dce3eb" lw 0.8
set xrange [0:cap]
set yrange [0:103]
set xtics cap / 3
set ytics 25
set xlabel "Training updates"
set ylabel "Exact accuracy (%)"
set style line 1 lc rgb "#0072B2" lw 2 pt 7 ps 0.55
set style line 2 lc rgb "#D55E00" lw 2 dt 2 pt 5 ps 0.55
set arrow from 0,25 to cap,25 nohead back dt 3 lc rgb "#8996a7"
set key outside bottom center horizontal

set multiplot layout 1,3 title "Capri LeRoPE comparison | Four-key retrieval\n352 validation prompts per seed; dotted guide shows random choice among present values" font ",17"
do for [seed in "42 43 44"] {
    set title sprintf("Seed %s", seed)
    file = sprintf("%s/pair-seed%s/validation.csv", directory, seed)
    # The four-key score is the second row of every evaluation.
    plot file every 2::1 using (strcol(1) eq "rope" ? $2 : 1/0):(100.0 * $4 / $5) \
        with linespoints ls 1 title "RoPE", \
        file every 2::1 using (strcol(1) eq "lerope" ? $2 : 1/0):(100.0 * $4 / $5) \
        with linespoints ls 2 title "LeRoPE"
}
unset multiplot
