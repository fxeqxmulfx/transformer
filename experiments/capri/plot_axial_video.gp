# gnuplot -c plot_axial_video.gp RUN_DIRECTORY LAST_UPDATE
dir = ARG1
set terminal pngcairo size 1200,700 enhanced font "DejaVu Sans,13"
set output sprintf("%s/validation.png", dir)
set datafile separator ","
set border 3 lw 1.2 lc rgb "#465569"
set grid ytics lc rgb "#dce3eb"
set tics out nomirror
set xrange [0:int(ARG2)]
set yrange [-2:103]
set ytics 25
set xlabel "AdamW updates"
set ylabel "Both tokens correct (%)"
set style line 1 lc rgb "#0072B2" lw 2.2
set style line 2 lc rgb "#D55E00" lw 2.2 dt 2
set style line 3 lc rgb "#009E73" lw 2.2 dt 3
set key bottom right box opaque
seeds = "11 17 23"
curve(axes, seed) = sprintf("%s/d%d-seed%s.csv", dir, axes, seed)
set multiplot layout 2,1 title "Capri | Greedy video continuation on validation" font ",17"
do for [axes=3:4] {
    set title axes == 3 ? "3D (time + frame)" : "4D (time + volume)"
    plot for [i=1:3] curve(axes, word(seeds, i)) using 1:2 with lines ls i title sprintf("Seed %s", word(seeds, i))
}
unset multiplot
