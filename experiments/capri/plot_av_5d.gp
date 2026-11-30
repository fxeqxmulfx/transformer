# gnuplot -c plot_av_5d.gp RUN_DIRECTORY
dir = ARG1
set terminal pngcairo size 1400,540 enhanced font "DejaVu Sans,12"
set output sprintf("%s/av-learning.png", dir)
set datafile separator ","
set border 3 lc rgb "#4d5c70"
set grid ytics lc rgb "#dce3eb"
set tics out nomirror
set yrange [0:103]
set ytics 25
set xlabel "Optimizer updates"
set ylabel "Validation correct (%)"
set key bottom right box opaque
set style line 1 lc rgb "#0072B2" lw 2.2
set style line 2 lc rgb "#D55E00" lw 2.2 dt 2
set style line 3 lc rgb "#636d79" lw 2.2 dt 3
data = sprintf("%s/validation.csv", dir)
set multiplot layout 1,2 title "Capri | Synchronized voxel and PCM16 readout" font ",17"
set title "Combined audiovisual symbol"
plot data using 1:2 with lines ls 1 title "5D", \
    data using 1:3 with lines ls 2 title "4D", \
    data using 1:4 with lines ls 3 title "1D"
set title "Voxel and both audio bytes"
plot data using 1:5 with lines ls 1 title "5D", \
    data using 1:6 with lines ls 2 title "4D", \
    data using 1:7 with lines ls 3 title "1D"
unset multiplot
