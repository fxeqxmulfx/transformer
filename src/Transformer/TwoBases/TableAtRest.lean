module

public import Transformer.TwoBases.TableAtRest.Race

/-!
# Why some runs stay with the table

Source: `experiments/capri_milli_convergence/task.md`, *What is known*. Of the 32 seeds of the
shared runs 11 learn the table of the pairs `(x, c)` and stay with it, some for 100,000 updates. The
guess to decide: with weight decay the table alone is a local minimum, for a small new product unit
is dear, and the clock has to pass a least share before loss plus decay falls all the way to it.

* `Race`: two blocks of units of three factors, a clock and a table, under one loss.

## What was expected before the runs were looked at

Written on 2026-12-26 with only `Race.lean` proved, before the notes of the tracks `table-ripening`
and `foretelling` were opened. The brief of this track had told that the seeds that stay have a
clock's share of the scores below `0.08`. *Share* is here the clock's part of the lead of the answer
at a seen pair.

1. If a clock and a table that each lead by `1` have the weight decays `C` and `T`, the share from
   which on the clock wins is `C³ / (C³ + T³)`. The coefficient of the decay is not in it.
2. For the plainest table, one unit for each of the 8,909 seen pairs, beside a clock of eight waves,
   that is `1.04 · 10⁻⁴`. No recorded seed is expected to turn at so small a share.
3. For a table in the sense of the experiment, whose lifts sum to nothing over all pairs, made of as
   many units of one size as the clock, it is at most `1 / (1 + 2.94²) = 0.104`, and for the
   cheapest such table at least `1 / (1 + 8.01²) = 0.015`. The recorded shares are expected between
   these two.
4. Below the threshold the model's clock dies, by the factor `e` in `1 / (rate · decay) = 10,000`
   updates or faster. In the recorded seeds that stay the share is expected to rest and not to die,
   so this part of the model is expected to fail.
-/
