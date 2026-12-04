# Run with gnuplot -c plot_milli_division_v_input.gp RUN_DIRECTORY.
directory = ARG1
set terminal pngcairo size 1500,1000 enhanced font "DejaVu Sans,12"
set output sprintf("%s/held-out-accuracy.png", directory)
set datafile separator ","
set datafile columnheaders
set border 3 lw 1.2 lc rgb "#465569"
set tics out nomirror
set grid ytics lc rgb "#dce3eb" lw 0.8
set arrow from 1000, graph 0 to 1000, graph 1 nohead back dt 3 lw 1.2 lc rgb "#8793a3"
set xrange [0:10000]
set yrange [0:103]
set xtics 2000
set ytics 25
set xlabel "Updates"
set ylabel "Held-out accuracy (%)"
set key bottom right opaque font ",10"
set style line 1 lc rgb "#0072B2" lw 1.8
set style line 2 lc rgb "#D55E00" lw 1.8 dt 2

set multiplot layout 3,3 title "Capri-Milli | V input RMSNorm\nDotted line marks 1,000 updates. Each score uses 4,656 held-out divisions." font ",17"
do for [depth in "32 64 128"] {
    do for [seed in "11 17 23"] {
        set title sprintf("Depth %s · seed %s", depth, seed)
        off = sprintf("%s/d%s-s%s-m12290/curve.csv", directory, depth, seed)
        on = sprintf("%s/d%s-s%s-m13827/curve.csv", directory, depth, seed)
        plot off using 1:(100.0 * $3 / 4656) with lines ls 1 title "12290 · Off", \
             on using 1:(100.0 * $3 / 4656) with lines ls 2 title "13827 · On"
        unset key
    }
}
unset multiplot
