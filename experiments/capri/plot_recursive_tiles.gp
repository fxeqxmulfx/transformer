# gnuplot -c plot_recursive_tiles.gp OUTPUT.png LAST_UPDATE CURVE.csv [CURVE.csv ...]
set terminal pngcairo size 1400,980 enhanced font "DejaVu Sans,13"
set output ARG1
set datafile separator ","
set datafile columnheaders
set border 3 lw 1.2 lc rgb "#465569"
set grid ytics lc rgb "#dce3eb" lw 0.8
set tics out nomirror
set xrange [0:int(ARG2)]
set yrange [-2:103]
set ytics 25
set xlabel "AdamW updates"
set style line 1 lc rgb "#766c7f" lw 2 dt 3
set style line 2 lc rgb "#009E73" lw 2 dt 2
set style line 3 lc rgb "#0072B2" lw 2.5
set key bottom right box opaque font ",11"
set multiplot layout 2,1 title "Capri | Validation with generated tiles re-encoded into context" font ",17"
set ylabel "Exact images (%)"
plot for [i=3:ARGC] value(sprintf("ARG%d", i)) using 1:2 with lines ls (i - 2) title columnhead(2)
set ylabel "Correct pixels (%)"
plot for [i=3:ARGC] value(sprintf("ARG%d", i)) using 1:3 with lines ls (i - 2) title columnhead(2)
unset multiplot
