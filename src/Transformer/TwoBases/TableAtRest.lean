module

public import Transformer.TwoBases.TableAtRest.EqualUnits
public import Transformer.TwoBases.TableAtRest.NotAtRest
public import Transformer.TwoBases.TableAtRest.PairWitness
public import Transformer.TwoBases.TableAtRest.PlainDescent
public import Transformer.TwoBases.TableAtRest.RaceDies
public import Transformer.TwoBases.TableAtRest.RecordedDecay
public import Transformer.TwoBases.TableAtRest.RestWitness
public import Transformer.TwoBases.TableAtRest.WallNone
public import Transformer.TwoBases.TableAtRest.WayToClock

/-!
# Is a table without a clock at rest?

Source: `experiments/capri_milli_convergence/task.md`, *What is known*. Of the 32 seeds of the
shared runs 11 learn the table of the pairs `(x, c)` and have not switched to the clock by the last
of 160,000 updates. The guess to decide: with weight decay the table alone is a local minimum, for a
small new product unit is dear, and the clock has to pass a least share before loss plus decay falls
all the way to it.

**In short.** The setting is one layer of product units with real weights, gradient flow, and the
weight decay as a term of the loss.

1. At the recorded coefficient `0.01` no table pays: on every recorded split a layer with weights,
   table or clock, is worse than none (`recorded_none_best`). A table that is better than no weights
   needs a smaller decay, so what follows does not explain the seeds that keep the table.
2. A clock that stands beside a table in units of its own is held down by the decay while it is small.
   That part of the guess is right.
3. If the units of the table may move too, the plain table at rest is a strict saddle under the squared
   error, with any recorded split hidden. Under the cross-entropy the layer that the plain table comes
   to is one if no pair is hidden, or if the hidden pairs have a symmetry, at decays at which the
   plain table is better than no weights. With a recorded split hidden it is open.
4. If clock and table keep their shape, the least share depends on their two weight decays alone.
   Modulo 97, for a clock of eight waves beside the plainest table, it is `1.04 · 10⁻⁴` of the scores.

## Which decays leave anything standing

* `AnswerGain`, `RecordedDecay`: `recorded_none_best`, for the mean cross-entropy on the 8,909 seen
  pairs and every decay from `0.01` on. It compares with no weights and does not exclude a place at
  rest higher up.
* `RaceDecay`, `RaceDies`: for two blocks that keep their shape. A block that has the lead `1` at the
  weight decay `C` is better than no weights at some length if `decay · C ≤ 2.8`, and at none if
  `decay · C ≥ 2.92` (`beatsNone_range`). From `10` on both blocks die (`IsRace.both_die`).

| Layer | `C` | Better than none up to the decay | Not from |
| --- | ---: | ---: | ---: |
| the clock of eight waves | 1,252 | `0.0022` | `0.00234` |
| that clock less one unit for each hidden pair | 4,140 | `0.00067` | `0.00071` |
| the cheapest table of one unit for each seen pair | 26,634 | `0.000105` | `0.00011` |

## A clock beside a table

* `Wall`: new units, of any kind, whose squares sum to less than `27 / 8 · decay² · N` raise the mean
  cross-entropy on `N` seen pairs plus decay, beside any layer (`objective_lt_beside`). So a local
  minimum of a layer stays one with silent units beside it (`isLocalMin_beside_zero`), and no
  weights at all is one (`isLocalMin_zero`). `WallNone`: without decay there is no wall.
* `SmallUnits`: along gradient flow of the whole layer a unit whose squares are once below
  `3 / 2 · decay² · N` dies, whatever the others are and do (`IsDescent.small_unit_dies`).
* `Pass`, `PassLayers`: two layers that lead by `1` or more at the seen pairs, side by side. Up to the
  part `C³ / (C³ + T³)` of the scores for the first the weight decay rises, and from there on it falls
  all the way (`mix_pass`). `C` and `T` are the weight decays of the two.
* `Race`, `RaceEnds`, `RaceWinner`, `RaceFlow`: the same share divides gradient flow of the two
  lengths. The one that is ahead stays ahead (`IsRace.ahead_iff`) and the other dies, for any loss of
  the common lead and any positive decay. The winner keeps a lead if the start is better than no
  weights (`IsRace.clock_takes_over`, `IsRace.table_stays`), which needs a small decay. In the model
  of two factors a unit, `Takeover`, there is no such share.

| Beside a clock of eight waves, 500 hidden pairs | Least share |
| --- | --- |
| the cheapest table of one unit for each seen pair (`onePair_share`) | `1.04 · 10⁻⁴` |
| the clock less one unit for each hidden pair (`silent_share`) | `2.7` percent |
| at least 384 equal units whose lifts sum to nothing (`recorded_sunk_share`) | below `1.3` percent |

Beside the clock of all waves the last number is `10.4` percent. The coefficient of the decay is in
none of them. A clock with less weight decay than that of eight waves, if there is one, needs less.

## The table's own units

* `Turn`, `TurnTable`, `Saddle`: two units that write the same can be mixed by a rotation without a
  change of the scores or the squares, and on that way a slope opens. So a layer with a box of four
  such units is no local minimum (`box_not_isLocalMin`), and if it is at rest it is at a strict
  saddle (`falls_from_box`).
* `SquaredTable`: under the squared error the plain table is at rest at the right height, and so it
  is a strict saddle, with the pairs of any recorded split hidden (`plainTable_falls`).
* `NotAtRest`: under the cross-entropy a table whose units read one pair each and write a peak is not
  at rest on any recorded split. That such tables are no local minima
  (`recorded_table_not_isLocalMin`) is then no news, and says nothing of the table at rest near them.
* `FlatWeights`, `DescentExists`, `Shifted`, `TableDescent`, `PlainDescent`: gradient flow from the plain
  table under the cross-entropy converges (`IsDescent.exists_limit`). If the seen pairs do not change when
  either number is moved by one step, the flow keeps this symmetry, its end has a box of four units,
  and is a strict saddle or no weights at all (`table_descent_ends`). Modulo 97 only the case with
  every pair seen has the symmetry (`full_table_descent_97`).
* `AlmostNever`: from almost every start no descent ends at a layer with such a box
  (`ae_not_tendsto_box`).
* `WayToClock`, with `Rotations`, `RealWaves`, `CrossLayer`, `WavesLeft`: with every pair seen, where the
  scores of the table are a clock's already, its 9,409 units can be exchanged for 194 that hold one
  wave each. Loss plus decay is never above its start on the way, and the weight decay ends below 35
  percent (`way_to_clock_97`). That is no switch: no score changes and no pair is hidden.

For the pairs of five numbers some layer with weights is a local minimum (`exists_least_ne_zero`), but
the proof does not tell which.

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

Two of these had faults that the runs are not needed for. The third takes the table of the experiment
for one that leads at all seen pairs, and no term of that kind does (`recorded_term_not_right`). The
fourth reads the recorded `0.01` as the decay of the model, where both blocks die at it.

## What the runs say

The readings are those of the track `table-ripening`, every 10,000 updates from 20,000 to 160,000. They
give the clock's part of the squares of clock and table, not of the lead. If both had one shape, a part
`s` of the squares would be the part `r / (1 + r)` of the lead with `r = √(s / (1 - s))`.

* **To stay means here that no switch had come by 160,000 updates.** Three of the eleven were trained on
  by that track: seed 109 switched 18,000 updates later, and in 102 and 110 the clock's part went on
  growing for 25,000 without a switch. By its notes they are slow seeds and not another kind.
* **No seed that stays falls to nothing.** In all eleven the clock's part of the squares is larger at
  160,000 updates than at 100,000. It goes from between `0.0022` and `0.046` to between `0.0047` and
  `0.084`. So none of them behaves as the model does below its least share, and the fourth
  expectation, a share at rest, was wrong too.
* **No least share divides the seeds.** Seed 107 had `0.0087` at 50,000 updates, with 92 percent of
  its seen pairs right, and switched. Seed 110, which stays, was never below `0.033`. The third
  expectation fails with it: at 160,000 the seeds that stay have, read as above, between `6` and `23`
  percent of the lead.
* **The share turns.** In ten of the eleven it falls at some time before 60,000 updates, most often
  while the table still grows, and rises later. In the model it does not turn while the loss falls
  with the lead, as the cross-entropy does (`IsRace.leadShare_monotoneOn`). A table that is still being
  made is outside of the model, which holds its shape.
* The second expectation holds, but says little: all shares are far above `1.04 · 10⁻⁴`.

So the seeds that stay are not held as the model holds a clock that is too small. The readings look
like a slow way and not like a rest, in agreement with both tracks, by which the share grows at a
rate that goes with the share itself. Why the rate differs between the seeds is open.

## What is not said

Nothing here is about attention, RMSNorm or AdamW. The recorded decay is AdamW's, which is no term of
the loss. By `experiments/capri_milli_mixed/README.md`, where seed 4 was taken apart, it works through the size
of the steps, and its own pull on the table is slightly upward (`Takeover.lean`, `HiddenScale.lean`,
`TakeoverPace.lean`). The wall of the small units is made by the pull of the decay, so of the two cases
of `Wall` and `WallNone` the one without decay is the nearer to that run.

It is open whether the layer that the plain table comes to under the cross-entropy with a recorded split
hidden is a local minimum or a saddle, whether some layer that is no clock is a local minimum when all
its weights may move, where a descent goes that leaves a table, and how large the least share is beside
the cheapest table in the plain weight decay, as that table is not known.
-/
