# Run with gnuplot -c plot_nhop_capri.gp RUN_DIRECTORY.
directory = ARG1
set terminal pngcairo size 1536,530 enhanced font "DejaVu Sans,12"
set output sprintf("%s/capri-validation.png", directory)
set datafile separator ","
set datafile columnheaders
set border 3 lw 1.2 lc rgb "#465569"
set tics out nomirror
set grid ytics lc rgb "#dce3eb" lw 0.8
set xrange [0:4000]
set yrange [0:103]
set xtics 1000
set ytics 25
set xlabel "Training updates"
set ylabel "Exact accuracy (%)"
set style line 1 lc rgb "#0072B2" lw 2.4
set style line 2 lc rgb "#D55E00" lw 2.4 dt 2
set key outside bottom center horizontal

set multiplot layout 1,3 title "Capri and capri-mini | Point-read N-Hop\n256 ten-hop validation questions, first 4,000 of 8,000 updates" font ",17"
do for [seed in "11 17 23"] {
    set title sprintf("Seed %s", seed)
    # Each evaluation writes ten consecutive rows, ordered by hop count.
    plot sprintf("%s/mini-seed%s/validation.csv", directory, seed) every 10::9 \
        using 1:(100.0 * column(4) / column(3)) with lines ls 1 title "Capri-mini", \
        sprintf("%s/capri-seed%s/validation.csv", directory, seed) every 10::9 \
        using 1:(100.0 * column(4) / column(3)) with lines ls 2 title "Capri, one position"
}
unset multiplot
