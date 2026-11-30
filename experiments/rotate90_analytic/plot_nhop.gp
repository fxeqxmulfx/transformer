# Run with gnuplot -c plot_nhop.gp RUN_DIRECTORY.
directory = ARG1
set terminal pngcairo size 1536,500 enhanced font "DejaVu Sans,12"
set output sprintf("%s/validation-accuracy.png", directory)
set datafile separator ","
set datafile columnheaders
set border 3 lw 1.2 lc rgb "#465569"
set tics out nomirror
set grid ytics lc rgb "#dce3eb" lw 0.8
set xrange [0:8200]
set yrange [0:103]
set xtics 2000
set ytics 25
set xlabel "Training updates"
set ylabel "Exact accuracy (%)"
set style line 1 lc rgb "#0072B2" lw 2.6
set style line 2 lc rgb "#D55E00" lw 2.6 dt 2
set style line 3 lc rgb "#009E73" lw 2.6 dt 3
set arrow 1 from 2000, graph 0 to 2000, graph 1 nohead back dt 3 lc rgb "#8996a7"
set key bottom right opaque

seeds = "11 17 23"
lengths = "1 5 10"
set multiplot layout 1,3 title "Capri-mini N-Hop Lookup\n256 validation questions per length  |  passes = hops" font ",17"
do for [panel=1:3] {
    hops = int(word(lengths, panel))
    set title sprintf("%d %s", hops, hops == 1 ? "hop" : "hops")
    # Each evaluation writes ten consecutive rows, ordered by hop count.
    plot for [i=1:3] sprintf("%s/cap8000-seed%s/validation.csv", directory, word(seeds, i)) \
        every 10::(hops - 1) using 1:(100.0 * column(4) / column(3)) \
        with lines ls i title sprintf("Seed %s", word(seeds, i))
}
unset multiplot
