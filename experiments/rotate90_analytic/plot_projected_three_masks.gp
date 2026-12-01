# Run from the experiment directory after the 2,000-update comparison.
baseline(seed, depth, mask) = sprintf("runs/capri-projected-embedding-grid-x1-s%d-cap1000/d%d-relu-h32/case-%d/curve.csv", seed, depth, mask)
replay(seed, depth, mask) = sprintf("runs/capri-projected-three-mask-cap2000/s%d-d%d/case-%d/curve.csv", seed, depth, mask)
extended = " 11/32/2624 11/128/663 11/128/2624 17/32/2624 17/64/2624 23/64/2624 23/128/663 23/128/675 23/128/2624 "
curve(seed, depth, mask) = strstrt(extended, sprintf(" %d/%d/%d ", seed, depth, mask)) \
    ? replay(seed, depth, mask) : baseline(seed, depth, mask)

set encoding utf8
set terminal pngcairo size 1600,1180 enhanced font "DejaVu Sans,14" background rgb "#ffffff"
set output "runs/capri-projected-three-mask-cap2000/learning-curves.png"
set datafile separator comma
set datafile columnheaders
set border 3 lw 1.1 lc rgb "#597080"
set tics out nomirror scale 0.45 textcolor rgb "#344d5c" font ",12"
set grid ytics back lw 1 lc rgb "#dce5e9"
set xrange [0:2010]
set yrange [0:103]
set xtics 500
set ytics 25
set style line 1 lc rgb "#0072B2" lw 2.5
set style line 2 lc rgb "#C04C00" lw 2.6 dt (7,4)
set style line 3 lc rgb "#007F61" lw 2.6 dt (12,4,3,4)
set arrow 1 from first 1000, graph 0 to first 1000, graph 1 nohead back dt 2 lc rgb "#8798a2"
unset key

set multiplot layout 3,3 rowsfirst title "Кривые обучения масок 2624, 675 и 663" font "DejaVu Sans Bold,24" margins 0.10,0.98,0.15,0.90 spacing 0.055,0.073
do for [seed in "11 17 23"] {
    do for [depth in "32 64 128"] {
        set title sprintf("Глубина %s  ·  сид %s", depth, seed) font "DejaVu Sans Bold,14" textcolor rgb "#233b49"
        if (seed eq "23" && depth eq "128") {
            set label 1 "Обновления оптимизатора" at screen 0.54,0.093 center textcolor rgb "#233b49" font ",15"
            set label 2 "Точность на отложенной выборке, %" at screen 0.030,0.525 center rotate by 90 textcolor rgb "#233b49" font ",15"
            set arrow 2 from screen 0.325,0.043 to screen 0.365,0.043 nohead front ls 1
            set label 3 "2624" at screen 0.374,0.043 left textcolor rgb "#233b49" font ",15"
            set arrow 3 from screen 0.486,0.043 to screen 0.526,0.043 nohead front ls 2
            set label 4 "675" at screen 0.535,0.043 left textcolor rgb "#233b49" font ",15"
            set arrow 4 from screen 0.635,0.043 to screen 0.675,0.043 nohead front ls 3
            set label 5 "663" at screen 0.684,0.043 left textcolor rgb "#233b49" font ",15"
        }
        plot for [series=1:3] curve(int(seed),int(depth),int(word("2624 675 663", series))) \
            using 1:(100.0 * column(2) / column(3)) with lines ls series
    }
}
unset multiplot
unset output
