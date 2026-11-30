# Run with gnuplot -c plot_projected_division.gp RUN_DIRECTORY UPDATE_CAP.
directory = ARG1
cap = int(ARG2)
set terminal pngcairo size 1536,540 enhanced font "DejaVu Sans,12"
set output sprintf("%s/heldout-accuracy.png", directory)
set datafile separator ","
set datafile columnheaders
set border 3 lw 1.2 lc rgb "#465569"
set tics out nomirror
set grid ytics lc rgb "#dce3eb" lw 0.8
set xrange [0:cap]
set yrange [0:103]
set xtics cap / 4
set ytics 25
set xlabel "Training updates"
set ylabel "Exact accuracy (%)"
set style line 1 lc rgb "#0072B2" lw 1.8
set style line 2 lc rgb "#D55E00" lw 1.8 dt 2
set style line 3 lc rgb "#009E73" lw 1.8 dt 3
if (cap > 8000) {
    set arrow 1 from 8000, graph 0 to 8000, graph 1 nohead back dt 3 lc rgb "#8996a7"
}
set key outside bottom center horizontal

seeds = "11 17 23"
set multiplot layout 1,3 title "Capri-mini modular division\nW32, depth 3, mask 92  |  4,656 held-out equations per seed" font ",17"
do for [width in "64 128 256"] {
    set title sprintf("FFN width %s", width)
    plot for [i=1:3] sprintf("%s/ffn%s-seed%s/case-092/curve.csv", directory, width, word(seeds, i)) \
        using 1:(100.0 * column(2) / column(3)) with lines ls i title sprintf("Seed %s", word(seeds, i))
}
unset multiplot
