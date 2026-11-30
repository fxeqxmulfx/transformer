# gnuplot -c plot_forecast_grid.gp RUN_DIRECTORY
dir = ARG1
set terminal pngcairo size 1536,790 enhanced font "DejaVu Sans,12"
set output sprintf("%s/grid-accuracy.png", dir)
set datafile separator ","
set border 3 lw 1.2 lc rgb "#465569"
set grid ytics lc rgb "#dce3eb"
set tics out nomirror
set xrange [-0.22:4.22]
set yrange [-2:103]
set xtics ("2x2" 0, "4x2" 1, "4x4" 2, "8x4" 3, "8x8" 4)
set ytics 25
set xlabel "Cycles x period"
set ylabel "Decoded future correct (%)"
set style line 1 lc rgb "#0072B2" lw 2.2 pt 7
set style line 2 lc rgb "#D55E00" lw 2.2 dt 2 pt 5
set key bottom center box opaque
codecs = "lgt mash mash-half"
labels = "LGT MASH MASH-half"
set multiplot layout 2,3 title "Capri | Forecasting as the seasonal grid grows" font ",17"
do for [protocol=0:1] {
    do for [i=1:3] {
        set title sprintf("%s | %s", word(labels, i), protocol == 0 ? "Trained at this size" : "Frozen 2x2 with YaRN")
        data = sprintf("%s/%s.csv", dir, word(codecs, i))
        plot data using 1:(column(2 + 2 * protocol)) with linespoints ls 1 title "1D", \
            data using 1:(column(3 + 2 * protocol)) with linespoints ls 2 title "2D"
    }
}
unset multiplot

set terminal pngcairo size 1536,1040 enhanced font "DejaVu Sans,12"
set output sprintf("%s/validation-accuracy.png", dir)
set xrange [0:6100]
set x2range [0:6100]
set xtics 1200
set x2tics ("2x2" 600, "4x2" 1800, "4x4" 3000, "8x4" 4200, "8x8" 5400) scale 0
set grid xtics ytics lc rgb "#dce3eb"
set xlabel "Optimizer updates"
set ylabel "Validation correct (%)"
set multiplot layout 3,1 title "Capri | Learning curves by seasonal grid" font ",17"
do for [i=1:3] {
    set title word(labels, i)
    data = sprintf("%s/%s-validation.csv", dir, word(codecs, i))
    plot data using 1:2 with linespoints ls 1 title "1D", \
        data using 1:3 with linespoints ls 2 title "2D"
}
unset multiplot
