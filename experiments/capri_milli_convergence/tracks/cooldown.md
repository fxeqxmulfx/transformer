# Track cooldown: what the falling rate of the last updates does

## Question

All ten recorded networks answer every seen triple right after their last update, 441,047. After 400,000 updates the same ten
have between 5 and 6,164 of the 451,632 seen triples wrong ([`stays-right`](stays-right.md)). The recorded schedule holds the
rate at 0.01 up to update 396,942 and then lowers it to 0 along a cosine. Can the falling rate alone do this? And how many
wrong triples does a model of it foretell from the weights after 400,000 updates?

## The model

One direction of the weights near a minimum, with the noise of the batches kept. `place` is the distance from the minimum. A
batch gives there the slope `bend · place + spread / √batch · draw`, where `draw` has mean 0 and variance 1. AdamW divides it
by the root of its second moment and adds the decay:

```text
place ← place − rate · (decay · place + (bend · place + spread / √batch · draw) / root)
```

So an update takes the share `rate · pull` of the distance away, `pull = decay + bend / root`, and kicks the place by `rate ·
kick`, `kick = spread / √batch / root`. The mean square of the distance follows

```text
square ← (1 − rate · pull)² · square + (rate · kick)²
```

At a constant rate it rests near `kick² · rate / (2 · pull)`. So a lower rate means a smaller spread, if the place has the
time to follow.

A seen triple has a margin, the score of its answer less the largest other score. In the model it is `margin + place`, with a
`margin` at the minimum that the noise does not change, and the answer is wrong when the sum is not positive.

**Put in by hand:**

- the minimum stays where it is, though the decay pulls towards 0 and the balance of the two pulls moves with the root;
- the root is fixed before the batch is drawn, where that of AdamW holds the slope of the update itself with the share 0.02;
- no momentum;
- for the chances, normal draws with one pull and one kick for each triple.

## What is proved

In [`src/Transformer/TwoBases/Cooldown`](../../../src/Transformer/TwoBases/Cooldown.lean). `length` is the number of updates
of the cooldown, `peak` the rate before it.

| Theorem | In words |
| --- | --- |
| `IsBowlRun.rest_le_mean_sq` | if the mean square begins at `lowKick² · rate / (2 · highPull)` for the first rate or above, it never falls below this number for the rate of the last update |
| `IsBowlRun.mean_sq_le_rest` | if it begins at most at `highKick² · rate / (lowPull · (1 − lowPull · peak))` for the first rate, it stays at most at this number for the next rate until `left` updates before the end, for any `left` in the last quarter with `length² ≤ lowPull · peak · left³` |
| `IsBowlRun.mean_sq_end_le`, `IsBowlRun.le_mean_sq_end` | whatever the start, after the last update it is at least a fifth of `kick² · peak · (stall / length)² / pull`, where `stall³ · pull · peak = length²`, and at most five times that and the share `exp(−pull · peak · (length − 1))` of the start; for `100 ≤ stall ≤ length / 5`, and from above for `pull · peak ≤ 0.3` |
| `half_le_meanSquare_end` | if `pull · peak · length ≤ 0.3`, at least half of the mean square is still there at the end |
| `IsBowlRun.far_le` | the chance to be `margin` away is at most `2 · exp(−margin² / (2 · square))`, for noise with a normal tail; `square` is the recursion with the smallest pull and with the largest kick times the size of this tail, from the square of the farthest start on |
| `IsNormalRun.wrong_eq` | for normal draws a triple is wrong with the probability `tail(margin / √square)`, exactly |
| `card_wrong_mem` | if every mean square falls by at most the factor `scale²`, a mean number of `wrong` among `N` falls to at least `N / 2 · (2 · wrong / N)^(scale²)` and at most `wrong` |
| `count_alone_does_not_tell` | for every whole number of wrong answers that is less than half of the triples, two sets of margins have this mean number before; when the spreads fall far enough the one, with margins that are all alike, has as few as one likes, and the other always has all but a half of them still |
| `recipe_fall` | with the numbers of the recipe and a pull between 3/4 and 30 the mean square falls from the weights after 400,000 updates to the last ones by a factor between 4.6 and 3,200, if it begins near the rest of the first rate |
| `cooldown_against_constant` | every margin is chosen to be 3.5 times the spread that its triple has after 400,000 updates, and the start is the rest of the peak rate: then between 100 and 120 of 451,632 triples are wrong on the mean after 400,000 updates, and with a probability of at most 10⁻⁶ any is wrong after the last; with the same margins and the constant rate between 100 and 140 are wrong on the mean after every update |

The first three rows are for a loss that need not be a parabola, a root that may swing, and any fresh and bounded noise. They
ask that no update takes more than the whole distance, `highPull · peak ≤ 1`.

**The two sides do not meet.** With one pull and one kick they are a factor `2 / (1 − pull · peak)` apart until `left` updates
before the end, and a factor of 25 at the end. There the recursion itself gives 0.79 to 0.80 times `kick² · peak · (stall /
length)² / pull` for pulls from 3/4 to 30. If the kicks swing, the factor grows by the square of their ratio; if the pulls
swing, by their ratio during the cooldown and by its power 5/3 at the end.

**The start matters.** From a start at 0 the first update gives `(rate · kick)²`, which is less than the rest `kick² · rate / (2 ·
pull)` of its rate if `rate · pull < 1/2`. So the first row needs its condition. The last mean square grows with that of the
start, by a share that is at most `exp(−441)` for the pull 1 and the recipe's cooldown. A first version of these notes named
neither.

### How long the weights can follow

An update lowers the rate by some share of itself, and the mean square goes towards its rest by about the share `2 · rate ·
pull`. While the first share is the smaller one the mean square stays near the rest of the present rate. For the cosine this
holds as long as `length² ≤ pull · peak · left³`, and up to there `mean_sq_le_rest` allows it about twice the rest. With the
pull 1, the peak 0.01 and the length 44,105 this is `left ≥ 5,800`, or up to update 435,250 of 441,047. At a constant rate the
distance from the rest falls by the factor `e` in `1 / (2 · rate · pull)` updates, 50 at the rate 0.01 and the pull 1.

### The end of the cooldown

`left` updates before the end the rate is about `peak · (π/2 · left / length)²`. An update lowers it by the share `2 / left`,
and a place can follow at the share `rate · pull`. The two are equal at `left³ ≈ length² / (peak · pull)`, up to a factor near
one. From there on the place stays where it is. So the rates of the last updates, which go to 0, do not count: the spread that
is left is that of the rate `stall` updates before the end.

| Pull | Updates before the end at which it stops to follow (`stall`) | Mean square at the end over that after 400,000 updates | The same for the distance |
| ---: | ---: | ---: | ---: |
| 0.01, the decay alone | 26,900 | 0.48 | 0.69 |
| 0.1 | 12,500 | 0.124 | 0.35 |
| 1 | 5,800 | 0.028 | 0.17 |
| 3 | 4,000 | 0.013 | 0.11 |
| 10.8 | 2,600 | 0.0054 | 0.07 |

(From the recursion, with the recorded rates; `stall` for the first two rows is above a fifth of the cooldown, where the
theorem does not speak.)

### The chance of a wrong answer

For normal draws the place is normal after every update, and a triple is wrong with the probability `tail(margin / √square)`,
the area of the normal law above that height. As the mean square falls, the height goes up as its root, and the chance goes
down as its inverse in the exponent: a height of 3.5 is passed with the probability 2.3 · 10⁻⁴, and a height of 7, after the
mean square has fallen to a quarter, with 1.3 · 10⁻¹². For any fresh noise whose tail is no heavier than that of a normal draw
there is a bound from above of the same kind (`far_le`).

### The number of wrong answers

If all margins are alike in units of their spreads, the number after 400,000 updates gives this one height, and with it the
number at any later update. The lower bound of `card_wrong_mem` is not far from that: for the numbers of this study both are
below 10⁻⁹⁰ at the end. The bound from above is the number itself, and `count_alone_does_not_tell` shows that both ends occur:
a triple whose margin at the minimum is 0 stays wrong half of the time at every spread. **So the number after 400,000 updates
alone says no more of the last number than that it is somewhere between 0 and itself**, and even this only if no margin at the
minimum is negative.

### With the numbers of the recipe

Peak 0.01, 44,105 updates of cooldown, of which the weights after 400,000 updates have had 3,058, and a pull anywhere between
3/4 and 30: the last mean square is at most `1 / 4.6` of that after 400,000 updates. So if every triple has a margin of 3.5
spreads at 400,000, it has one of at least `3.5 · √4.6 = 7.5` at the end. From 105 wrong triples on the mean, which is
`451,632 · tail(3.5)`, it goes to a chance of at most 10⁻⁶ that there is one. With the same margins and the constant rate the
mean number is 113 to 115 for ever, by the recursion; the theorem has 100 to 140. So in this model the falling rate alone makes
the difference. **The model can do what the ten runs do, with margins that I chose.** Whether the runs do it for this reason is
the question of the next sections.

The factor 4.6 is loose: from the rest of the first rate the recursion gives 30 for the pull 3/4 and 406 for the pull 30.

## What the weights after 400,000 updates say

[`cooldown`](../cooldown) reads the weight files in binary64 on the processor:

```sh
cd experiments/capri_milli_convergence/cooldown
cargo test --release
cargo run --release -- read THREADS 400000 RUN...
cargo run --release -- foretell WRONG:PULL...
cargo run --release -- drop THREADS RUN 300 1000 1 0.1 0.01
cargo run --release -- compare THREADS RUN...
```

**The linear theory.** Take the network as linear in its weights near the file. The gradients of the loss at single seen
triples give the root of each weight, the kick of each margin at an update, and the bend of the loss (the triples with the
largest residuals, 40,000 at most, which hold 0.80 (seed 3) to 0.98 of all of them; the bend for two classes, the answer and
the rest). So each margin gets a pull and, at rest, a spread. Middle values of 64 margins drawn at random:

| Seed | Wrong | Mean margin | Scatter of the margins | Pull | Spread by the theory | Wrong by the theory |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 111 | 11.7 | 2.4 | 1.3 | 6.3 | 18,000 |
| 1 | 305 | 12.1 | 3.2 | 4.4 | 5.4 | 12,100 |
| 2 | 1,536 | 9.0 | 2.7 | 10.8 | 4.2 | 16,400 |
| 3 | 5 | 12.5 | 2.3 | 2.4 | 4.1 | 1,700 |
| 4 | 661 | 11.7 | 3.2 | 1.8 | 6.2 | 20,300 |
| 5 | 6,164 | 7.3 | 2.9 | 11.5 | 4.2 | 33,000 |
| 6 | 168 | 11.9 | 2.8 | 1.7 | 5.8 | 14,100 |
| 7 | 4,711 | 8.0 | 3.1 | 12.4 | 4.6 | 32,300 |
| 8 | 354 | 12.3 | 3.1 | 2.0 | 6.8 | 22,500 |
| 9 | 338 | 9.8 | 2.0 | 1.6 | 5.2 | 16,900 |

The last column is the mean number of wrong triples if the margins of the file were those at the minimum and each had the
spread of the theory. **So the theory is refuted at 400,000 updates already**: it foretells far more wrong triples than there
are, and spreads larger than the scatter of all margins of one file. What I keep of it below are the pulls.

The pulls differ from triple to triple. The middle values are between 3/4 and 30 in every seed, but not all pulls are: at the
10% and 90% points of the 64 they are 0.75 and 2.08 in seed 0, and 8.06 and 32.56 in seed 7. So the interval of `recipe_fall`
is one for the middle triples. `cooldown_against_constant` asks it of all.

**Two versions of the model** (written after the outcome, on the word of a second reader; the forecast below stands as it was).
They differ in the margins at the minimum, and they must not be mixed:

- *The margins of the file are those at the minimum*, with the spread of the theory. This gives the last column of the table,
  and it is refuted there. For the last update it would foretell at least half of the wrong triples of the file, since a triple
  with a margin of 0 or less at the minimum is wrong at least half of the time at every spread.
- *All margins at the minimum are alike*, in units of their spreads, and their height is read from the number of wrong triples
  in the file. So this version has the number after 400,000 updates as an input and foretells nothing about it. All of A, B
  and D below are of this version.

**The function sees little of the noise that the decay alone would allow.** A weight that only the decay holds has at rest the
mean square 0.5 for steps of the size of the rate. A hundredth of that, added to every decayed weight, makes 70 to 7,704 of
41,058 seen triples wrong where 0 to 547 were; a tenth makes at least 34,758 wrong in every seed. So along the directions on
which the answers hang the weights have much less noise than this: something pulls harder there than the decay.

## The forecast

Written on 2026-12-26 before I read any file or any line of a log from after update 400,000 with a program of this track.

**What I knew.** [`stays-right`](stays-right.md) had told me that no seen triple is wrong after the last update in any of the
ten, the losses and the penalties of the last files, and that the last wrong answer in the reports of the logs, which score
16,384 seen triples every 250 updates, comes after 427,250 to 433,250 updates. So the forecast of the last number is no blind
one, and I know of B below that it will fail.

**A. The last number.** With the pulls of the table and margins that are all alike, the mean number of wrong triples after
441,047 updates is below 10⁻⁹⁰ for each seed. By `card_wrong_mem` it is between about that and the number after 400,000
updates.

**B. The reports in between.** For margins that are all alike:

| Seed | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fewer than one of 16,384 wrong on the mean from update (thousands) | 409.5 | 413.5 | 419 | 400 | 416.5 | 423.8 | 411.3 | 422.8 | 414.3 | 414 |

If the last wrong answers come later, the margins are not alike: some triples are nearer to being wrong at the minimum than
the others, by more than a common spread explains.

**C. The weights.** The weights themselves are the one place where a spread can be read from a file. If a matrix were nothing
but the noise of the steps against the decay (pull 0.01, minimum at 0), its mean square would fall to 0.48 of that after
400,000 updates, and the correlation of its numbers in the two files would be 0.22. For a matrix that sits at a minimum far
from 0 the correlation is near 1.

**D. A sudden drop.** The test that can be done with everything else held. From the weights after 400,000 updates I train on,
on the processor, with empty moments and new batches: 300 updates at the rate 0.0099 that they had, then from there 1,000
updates at this rate, at a tenth and at a hundredth of it, with the same batches in all three. Every 50 updates a fixed
eleventh of the seen triples, 41,058, is scored. The model says for margins that are all alike:

| Seed | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Updates until fewer than one is wrong on the mean, a tenth | 140 | 63 | 45 | 0 | 209 | 66 | 128 | 56 | 144 | 174 |
| The same, a hundredth | 1,244 | 555 | 386 | 0 | 1,825 | 547 | 1,140 | 469 | 1,271 | 1,530 |

1. At the full rate the wrong answers stay: their number over the last 500 updates, summed over the seeds, is within a factor
   of 5 of the 1,300 or so that the files have among these triples.
2. At a tenth it is at most a hundredth of that at the full rate, over the same updates.
3. At a hundredth the wrong answers go *later* than at a tenth, though the noise is ten times smaller: the weights need `1 /
   (rate · pull)` updates. This is what tells the model from the simple view that less noise means fewer errors at once.

**E. The scatter of the margins, written after I had seen the last files of seeds 0 and 1 and before those of the others.**
The scatter of all margins of a file, the root of their mean squared distance from their mean, was meant for a check only. In
the last files it had fallen from 2.42 to 0.38 (seed 0) and from 3.19 to 0.32 (seed 1): its square to 0.025 and 0.010 of what
it was. The recursion with the pulls of the table, 1.26 and 4.38, gives 0.024 and 0.010. If that is no accident, the last
scatter of the other seeds is, within a factor of 1.5:

| Seed | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mean square, last over first | 0.0054 | 0.015 | 0.019 | 0.0052 | 0.020 | 0.0049 | 0.017 | 0.020 |
| Scatter after 400,000 updates | 2.67 | 2.29 | 3.22 | 2.85 | 2.79 | 3.05 | 3.13 | 2.03 |
| Last scatter, foretold | 0.20 | 0.28 | 0.44 | 0.21 | 0.39 | 0.21 | 0.41 | 0.29 |

## What came out

`cooldown compare THREADS RUN...` sets the two files side by side; the reports are the lines of `train.log`.

**A holds: none of the 451,632 seen triples is wrong after the last update in any of the ten.** It is no test of the model by
itself. I knew it, and it hangs on the assumption that all margins at the minimum are alike: with other margins of at least 0
the model allows nearly as many wrong triples at the end as in the file. The same assumption gives the wrong times in B. But the last
files say how safely A holds: the smallest last margin of the triples that were wrong after 400,000 updates is 9.1 (seed 7) to
12.8 (seeds 3 and 9), and their last margins are those of the others, 13.8 beside 13.7 for seed 0.

**B fails: the wrong answers stay longer than margins that are all alike say.** The first ten reports in a row with fewer than
one wrong answer on the mean begin at:

| Seed | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Foretold (thousands) | 409.5 | 413.5 | 419 | 400 | 416.5 | 423.8 | 411.3 | 422.8 | 414.3 | 414 |
| Counted | 421.8 | 418.8 | 427 | 422.5 | 423 | 429.5 | 420.8 | 430.3 | 423.5 | 425.5 |

It is later in all ten, by 5,000 to 22,500 updates. The order of the seeds is about right: the correlation of the ranks is
0.82. Over all ten seeds, in tenths of the cooldown:

| Rate in the middle of the tenth | 0.01 before the cooldown | 0.0099 | 0.0095 | 0.0085 | 0.0073 | 0.0058 | 0.0042 | 0.0027 | 0.0015 | 0.0005 | 0.0001 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Wrong of 16,384, mean of the reports | 50 | 48 | 43 | 35 | 25 | 16 | 8.1 | 2.2 | 1.1 | 0.05 | 0 |

So the number falls with the rate from the start, but down to a rate of 0.004 it falls little faster than the rate, and not as
the tail of a normal draw. My reading in the forecast, that some triples are nearer to being wrong at the minimum, is not
supported: the triples that were wrong have the same last margins as the others. What the files do show is a heavy tail. Were
the margins of a file normal with their own mean and scatter, there would be 0.3 wrong in seed 0 and not 111, and in all ten
seeds 2.4 to 1,100 times fewer than there are. A mixture of spreads and a noise that is not normal both do this; which it is
was not separated. Triples also go wrong together: before the cooldown the variance of the count from report to report is 6 to
18 times its mean in each seed, and 1 would be that of triples that go wrong one by one.

**C: the weights are not noise against the decay alone.** From the first file to the last the mean square of a matrix falls to
0.27 to 0.57, and of all decayed weights together to 0.33 to 0.47. That is near the 0.48 of pure noise, but the correlation is
0.71 to 0.91 for all, not 0.22, and in the matrices 0.23 (the first block's Q of seed 9) to 0.97. So a large part of the
weights is held. Two files do not tell how much of the fall is noise that went and how much a minimum that moved towards 0.

**E holds in four of the eight seeds not seen before, 4, 6, 8 and 9. It fails by a factor of 1.6 in seed 3 and of 4 to 6 in
the seeds 2, 5 and 7.**

| Seed | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Last scatter, foretold | (0.37) | (0.32) | 0.20 | 0.28 | 0.44 | 0.21 | 0.39 | 0.21 | 0.41 | 0.29 |
| Last scatter, read | 0.38 | 0.32 | 0.88 | 0.45 | 0.37 | 0.91 | 0.43 | 1.19 | 0.46 | 0.42 |
| Mean margin, first and last | 11.7, 13.7 | 12.1, 13.7 | 9.0, 15.3 | 12.5, 13.6 | 11.7, 14.0 | 7.3, 16.8 | 11.9, 13.9 | 8.0, 15.7 | 12.3, 13.9 | 9.8, 14.0 |

(Seeds 0 and 1 were seen before.) The last scatter is what the noise leaves *and* what the margins at the minimum differ by,
so in the model it lies at or above the foretold one; in seed 4 it is a little below. In the seeds 2, 5 and 7, with more than
a thousand wrong triples, the mean margin rises by 6 to 9.5 points: there the minimum itself moves, and the model has no word
for that.

**D: the rate alone makes the answers right, and the weights need time for it.** Wrong of 41,058, after some updates at each
rate, all from the same weights and with the same batches:

| Seed | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | All |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| In the file | 4 | 33 | 132 | 0 | 64 | 547 | 12 | 429 | 31 | 23 | 1,275 |
| Full rate, mean of the last ten counts | 35.9 | 29.0 | 182.8 | 44.4 | 35.5 | 390.6 | 26.4 | 447.5 | 43.5 | 45.6 | 1,281 |
| A tenth, after 50 updates | 3 | 4 | 10 | 2 | 0 | 10 | 2 | 12 | 5 | 0 | 48 |
| A tenth, mean of the last ten counts | 0 | 0 | 0 | 0 | 0 | 1.3 | 0 | 0.7 | 0 | 0 | 2.0 |
| A hundredth, after 50 updates | 10 | 15 | 80 | 12 | 3 | 147 | 15 | 78 | 32 | 12 | 404 |
| A hundredth, after 200 updates | 2 | 6 | 16 | 2 | 2 | 13 | 4 | 9 | 5 | 1 | 60 |
| A hundredth, mean of the last ten counts | 0.3 | 0 | 0 | 0 | 0 | 0 | 0 | 0.3 | 0 | 0 | 0.6 |
| A hundredth, updates until the first count of 0 | 700 | 450 | 550 | 300 | 300 | 350 | 400 | 650 | 350 | 250 | |
| The same, foretold for a mean below 1 | 1,244 | 555 | 386 | 0 | 1,825 | 547 | 1,140 | 469 | 1,271 | 1,530 | |

1. At the full rate the wrong answers stay: 1,281 against 1,275 in the files.
2. At a tenth they fall to 2.0, one part in 640; single counts of up to 5 still come in the seeds 5 and 7. So from these
   weights some hundred updates at a lower rate are enough to make nearly all seen answers right, and the start, the data and
   the batches are the same as at the full rate.
3. After 50 updates there are 404 wrong at a hundredth of the rate against 48 at a tenth, and more in each of the ten seeds.
   The smaller rate has ten times less noise and is behind all the same.

The times for the single seeds are not right. They are foretold from 0 to 1,825 updates and are 250 to 700, and the
correlation of the ranks is −0.33. The pulls that the linear theory reads from a file say how far the scatter falls in six
seeds, but not how fast the wrong answers go.

## Against the hypotheses of the task

None of A to G of [`task.md`](../task.md) is about the end of the training, and this track decides none of them. For the
reader of the others: the wrong *seen* answers of the weights after 400,000 updates are noise of the steps. They go when the
rate is lowered.

## What is not explained

- **Why the wrong answers fall about as the rate at first.** The model needs the law of the margins for this, and a normal law
  with the scatter of a file is wrong. In each file 40,000 of the 451,632 triples hold 0.80 to 0.98 of the residuals, so a
  batch that draws more of them than usual can move many margins together. AdamW bounds such a step, as the root holds the
  slope of the same batch, and the model leaves this out.
- **Why the linear theory has spreads 1.5 to 2.6 times the scatter of all margins of a file.** The same root may be the
  reason. It was not tested.
- **What moves in the seeds 2, 5 and 7**, whose mean margin rises to about twice its value during the cooldown. The model has
  a minimum that stands still.
- **The margins at the minimum.** By `count_alone_does_not_tell` no count of wrong answers gives them. The last files come
  near to them, and they are read after the fact.
