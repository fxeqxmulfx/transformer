# gnuplot -c plot_volume_choice.gp RUN_DIRECTORY
dir = ARG1
set terminal pngcairo size 1100,580 enhanced font "DejaVu Sans,12"
set output sprintf("%s/volume-choice-learning.png", dir)
set datafile separator ","
set border 3 lc rgb "#4d5c70"
set grid ytics lc rgb "#dce3eb"
set tics out nomirror
set yrange [0:103]
set ytics 25
set xlabel "Optimizer updates"
set ylabel "Exact joint answer on validation (%)"
set title "Capri | 4D volume and PCM16 choice" font ",17"
set key bottom right box opaque
set style line 1 lc rgb "#0072B2" lw 2.4
set style line 2 lc rgb "#D55E00" lw 2.2 dt 2
set style line 3 lc rgb "#636d79" lw 2.2 dt 3
data = sprintf("%s/validation.csv", dir)
plot data using 1:2 with lines ls 1 title "4D", \
    data using 1:3 with lines ls 2 title "4D without track", \
    data using 1:4 with lines ls 3 title "1D"
