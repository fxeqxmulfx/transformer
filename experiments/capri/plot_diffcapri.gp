# gnuplot -c plot_diffcapri.gp RUN_DIRECTORY
dir = ARG1
set terminal pngcairo size 1500,820 enhanced font "DejaVu Sans,12"
set output sprintf("%s/diffcapri-accuracy.png", dir)
set datafile separator ","
set border 3 lc rgb "#4d5c70"
set grid ytics lc rgb "#dce3eb"
set tics out nomirror
set yrange [-2:103]
set ytics 25
set ylabel "Decoded levels correct (%)"
set key bottom center box opaque
set style line 1 lc rgb "#0072B2" lw 2.2 pt 7
set style line 2 lc rgb "#D55E00" lw 2.2 dt 2 pt 5
codecs = "lgt mash mash-half"
labels = "LGT MASH MASH-half"
set multiplot layout 2,3 title "DiffCapri | Forecasting with larger seasonal grids" font ",17"
set xlabel "Optimizer updates at 64x64"
set xtics 1000
do for [i=1:3] {
    set title sprintf("%s | Validation", word(labels, i))
    data = sprintf("%s/%s-validation.csv", dir, word(codecs, i))
    plot data using 1:2 with lines ls 1 title "1D planner", \
        data using 1:3 with lines ls 2 title "2D planner"
}
set xlabel "History grid"
set xrange [-0.15:2.15]
set xtics ("64x64" 0, "256x256" 1, "1024x1024" 2)
do for [i=1:3] {
    set title sprintf("%s | Frozen checkpoint test", word(labels, i))
    data = sprintf("%s/%s-test.csv", dir, word(codecs, i))
    plot data using 1:2 with linespoints ls 1 title "1D planner", \
        data using 1:3 with linespoints ls 2 title "2D planner"
}
unset multiplot
