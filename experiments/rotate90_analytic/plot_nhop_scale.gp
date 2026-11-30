# Run with gnuplot -c plot_nhop_scale.gp RUN_DIRECTORY UPDATE_CAP [RULE].
directory = ARG1
cap = int(ARG2)
set terminal pngcairo size 1536,540 enhanced font "DejaVu Sans,12"
set output sprintf("%s/scale-depth-validation.png", directory)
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
set style line 1 lc rgb "#0072B2" lw 2.4
set style line 2 lc rgb "#D55E00" lw 2.4 dt 2
set style line 3 lc rgb "#009E73" lw 2.4 dt 3
set key outside bottom center horizontal

seeds = "11 17 23"
if (ARGC == 3) {
    set title sprintf("Capri-mini N-Hop | %s scale\n256 ten-hop validation questions, ten passes", ARG3) font ",17"
    plot for [i=1:3] sprintf("%s/%s-seed%s/validation.csv", directory, ARG3, word(seeds, i)) every 10::9 \
        using 1:(100.0 * column(4) / column(3)) with lines ls i title sprintf("Seed %s", word(seeds, i))
    exit
}

set multiplot layout 1,3 title "Capri-mini N-Hop | Scale depth\n256 ten-hop validation questions, ten passes" font ",17"
do for [seed in seeds] {
    set title sprintf("Seed %s", seed)
    # The ten-hop row is last in each group of ten validation rows.
    plot sprintf("%s/stored-seed%s/validation.csv", directory, seed) every 10::9 \
        using 1:(100.0 * column(4) / column(3)) with lines ls 1 title "Stored depth", \
        sprintf("%s/executed-seed%s/validation.csv", directory, seed) every 10::9 \
        using 1:(100.0 * column(4) / column(3)) with lines ls 2 title "Executed depth", \
        sprintf("%s/executed-writes-seed%s/validation.csv", directory, seed) every 10::9 \
        using 1:(100.0 * column(4) / column(3)) with lines ls 3 title "FFN only"
}
unset multiplot
