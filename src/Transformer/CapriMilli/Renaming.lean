module

public import Transformer.CapriMilli.Renaming.CharactersApart
public import Transformer.CapriMilli.Renaming.FirstUpdate
public import Transformer.CapriMilli.Renaming.Rotation
public import Transformer.CapriMilli.Renaming.StartShare
public import Transformer.CapriMilli.Renaming.Uneven
public import Transformer.CapriMilli.Renaming.WavesCounted

/-!
# Capri-Milli v3 under other names of its tokens

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `train_division`, for the network and its
training, with `initial`, `finish_backward` and `adamw` of
`experiments/capri_milli_v2/capri_milli_v2.cu`; `experiments/capri_milli_mixed/src/data.rs` for the
halves, the hidden pairs and the batches;
`experiments/capri_milli_convergence/tracks/clock-waves.md` (commit `53e4a9965`, branch
`why-clock-waves`) for the question. The arithmetic is real, and even draws stand in for the
program's generator.

**The question.** The page `clock-waves` says that for `m ≠ 0` the map
`(a, b, c, q) → (m a, b, m c, m q)` "maps the table on itself […]. So the law of the whole run is
the same after the map, and each of the 48 frequencies wins with one probability".

**The answer.** For the recorded program the argument fails. The map keeps the task, but it is no
renaming of the tokens: the program has one table for `a`, `b`, `c` and `q`, and the row of a token
cannot move for one place and stay for another. No renaming but the identity keeps `a / b + c`. The
first conclusion, that the law of the whole run is the same after the map, is false for all first
rates of the program but isolated ones: the first update already changes the law of the weights
under the multiplications (`first_update_moves_law`). That the recorded rate is not one of the
isolated ones is not proved. The second conclusion, that the frequencies are as likely as each
other, does not follow and is open. The page also takes from the map "an
exact test": to multiply the winners of a run by a random `m`. For the recorded program nothing here
makes it exact.

What is proved of the program:

* *Training does not see the names.* The gradient with its cap, AdamW and the whole run commute with
  every permutation of the tokens (`batchField_renamed`, `lessonRun_renamed`), and the start has the
  same law after it (`measurePreserving_renamed`). AdamW acts on each number by itself: it commutes
  with signed permutations (`scheduledAdamRun_signed`) and not with a turn by 45°
  (`first_update_not_turned`).
* *So two tasks that are one under other names have one law of training*
  (`chance_training_renamed`): for random halves, hidden pairs, windows drawn in any way that does
  not depend on the start and the shuffles, and the full batch (`trainedPath_fullBatch`).
* *`a / b + c` has no renaming to itself* (`names_eq_refl_of_keeps_task`). Multiplication by `m`
  carries it to `m (a / b) + c`. So these `96` tasks are one for the program
  (`chance_multiplied`), with one chance to end right (`chance_right_multiplied`).
* *The waves.* The chance of the wave `k` for `a / b + c` is that of the wave `1` for
  `k (a / b) + c` (`chance_wave_eq_chance_one`), for every rule that reads waves from the weights
  and moves with the names; the leading waves of the table and of the clock are such rules. The same
  holds in the runs with enough of the hidden pairs right (`chance_counted_wave_eq_chance_one`).
  Over the `96` tasks together all waves are as likely (`sum_chance_wave_eq`). Two waves of one
  training are not compared.
* *The first update breaks the symmetry.* Before it all names keep the law of the weights
  (`trainedChance_zero_renamed`). After it no multiplication by `m ≠ 1` does, for every recipe with
  an analytic activation, `ε > 0` and `β ≠ 1`, and every first rate but isolated ones
  (`first_update_moves_law`), so for all small ones (`first_update_moves_law_of_small`). The rates
  that are exceptions are not found. On the full table the gradient itself does not commute with the
  multiplications (`batchField_not_renamed`).
* *Later updates.* The symmetry cannot come back while the chance that all answers are right is over
  `1 / 96`: after every update this chance is at most `1 / 96`, or some multiplication changes the
  law of the weights (`right_le_or_law_moves`, for an analytic activation and `ε > 0`). The ten
  recorded seeds all ended right.

Where the quoted sentence is true, for every update, recipe and rule that moves with the names:

* with the quotient in the clear, the windows `x, b, c` or `a, x, c` (`chance_wave_clearFirst`,
  `chance_wave_clearSecond`), arms of the track `division-first`;
* for `a / b + c` when `b` has rows of its own in the table (`chance_wave_apart`). No program of the
  repository is that one.

The general statement is `chance_wave_eq_of_kept`.

**The characters of `a / b`.** For the program the function of the quotient at any position has one
law for all `96` tasks (`chance_quotient_multiplied`). When `b` has rows of its own, the symmetry
turns the phase of each character and leaves its power (`characterPart_moved`,
`characterPower_moved`). It never carries one character to another. A real function has the same
power at a character and at its mirror (`characterPower_inv`), and a law of real functions that all
multiplications keep can have one such pair always (`turned_character_family`).

**The score by chance.** Before the first update all tokens that are not in a window are as likely
to be its answer, so a random start answers a random triple right with a chance of at most
`3 / 97 + 1 / 94` (`programStart_share_le`). Right means here a strictly largest logit; the program
counts the first of equal ones (`Defs`).

**What is open.** Whether the leading waves of the clock are as likely as each other for the
recorded network. The names do not say so, and nothing here says the contrary: a law that changes
under the multiplications can still give all waves of the clock one chance. Only renamings of the
rows were looked at, so another change of the weights that moves the waves of the clock and keeps
the law is not excluded. That a run learns at all is not proved here either.

The files: `Defs`, `Run`, `Rotation`, `Law` (names, run and law), `Data`, `Training`, `FullBatch`
(the draws), `Tasks`, `Multiplied` (the tasks), `Waves`, `WavesTasks`, `WavesCounted`, `Kept`,
`Clear`, `Apart` (the waves), `Answered`, `Uneven` (one network, one task), `Characters`,
`CharactersApart`, `Start`, `StartShare`. The first update: `Glance`, `GlanceLogits`, `GlanceSlope`,
`GlancePoint`, `GlanceTasks`, `FullTable`, `Field` (the checkpoint and its gradient), `EvenDraws`
(the mean over the draws), `FirstStep`, `ToldSlope`, `SmallRate` (small rates),
`ExponentialMoments`, `EntireRate` (all other rates), `TaskLaw`, `FirstUpdate`.
-/
