module

public import Transformer.CapriMilli.Renaming.CharactersApart
public import Transformer.CapriMilli.Renaming.Field
public import Transformer.CapriMilli.Renaming.FullBatch
public import Transformer.CapriMilli.Renaming.Rotation
public import Transformer.CapriMilli.Renaming.StartShare

/-!
# Capri-Milli v3 under other names of its tokens

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `train_division`, for the network and its
training, with `initial`, `finish_backward` and `adamw` of
`experiments/capri_milli_v2/capri_milli_v2.cu`; `experiments/capri_milli_mixed/src/data.rs` for the
halves, the hidden pairs and the batches;
`experiments/capri_milli_convergence/tracks/clock-waves.md` for the question. The arithmetic is
real, and even draws stand in for the program's generator.

**The question.** The page `clock-waves` says that for `m ≠ 0` the map
`(a, b, c, q) → (m a, b, m c, m q)` "maps the table on itself […]. So the law of the whole run is
the same after the map, and each of the 48 frequencies wins with one probability".

**The answer.** For the recorded program the argument fails. The map keeps the task, but it is no
renaming of the tokens: the program has one table for `a`, `b`, `c` and `q`, and the row of a token
cannot move for one place and stay for another. No renaming but the identity keeps `a / b + c`. A
program that learns this task cannot have a law that the multiplications keep. Whether the
frequencies are as likely as each other all the same is open. The page also takes from the map "an
exact test": to multiply the winners of a run by a random `m`. For the recorded program nothing here
makes it exact.

What is proved of the program:

* *Training does not see the names.* The gradient with its cap, AdamW and the whole run commute with
  every permutation of the tokens (`batchField_renamed`, `lessonRun_renamed`), and the start has the
  same law after it (`measurePreserving_renamed`). Rotations do not commute with AdamW
  (`first_update_not_turned`).
* *So two tasks that are one under other names have one law of training*
  (`chance_training_renamed`): for random halves, hidden pairs, windows drawn in any way that does
  not depend on the start and the shuffles, and the full batch (`trainedPath_fullBatch`).
* *`a / b + c` has no renaming to itself* (`names_eq_refl_of_keeps_task`). Multiplication by `m`
  carries it to `m (a / b) + c`. So these `96` tasks are one for the program
  (`chance_multiplied`), with one chance to end right (`chance_right_multiplied`).
* *The waves.* The chance of the wave `k` for `a / b + c` is that of the wave `1` for
  `k (a / b) + c` (`chance_wave_eq_chance_one`), for every rule that reads waves from the weights
  and moves with the names; the leading waves of the table and of the clock are such rules. Over the
  `96` tasks together all waves are as likely (`sum_chance_wave_eq`). Two waves of one training are
  not compared.
* *The symmetry would forbid learning.* For every recipe, either all answers are right with a chance
  of at most `1 / 96`, or the law of the weights is not kept by the multiplications
  (`right_le_or_law_moves`). The ten recorded seeds all ended right. On the full table the gradient
  itself does not commute with them (`exists_batchField_not_renamed`, for the bounded SiLU).

Where the quoted sentence is true, for every update, recipe and rule that moves with the names:

* with the quotient in the clear, the windows `x, b, c` or `a, x, c` (`chance_wave_clearFirst`,
  `chance_wave_clearSecond`), arms of the track `division-first`;
* for `a / b + c` when `b` has rows of its own in the table (`chance_wave_apart`). No program of the
  repository is that one.

The general statement is `chance_wave_eq_of_kept`.

**The characters of `a / b`.** For the program the function of the quotient at any position has one
law for all `96` tasks (`chance_quotient_multiplied`). When `b` has rows of its own, the symmetry
turns the phase of each character and leaves its power (`characterPart_moved`,
`characterPower_moved`). It never carries one character to another, and a law that all
multiplications keep can have one character always (`turned_character_family`).

**The score by chance.** Before the first update all tokens that are not in a window are as likely
to be its answer, so a random start answers a random triple right with a chance of at most
`3 / 97 + 1 / 94` (`programStart_share_le`).

**What is open.** Whether the leading waves of the clock are as likely as each other for the
recorded network. The names do not say so, and nothing here says the contrary: the rule that shows
an uneven law, `answeredWaves`, is made for the proof. Only renamings of the rows were looked at, so
another change of the weights that moves the waves of the clock and keeps the law is not excluded.
That a run learns at all is not proved here either.

The files: `Defs`, `Run`, `Rotation`, `Law` (names, run and law), `Data`, `Training`, `FullBatch`
(the draws), `Tasks`, `Multiplied` (the tasks), `Waves`, `WavesTasks`, `Kept`, `Clear`, `Apart` (the
waves), `Answered`, `Uneven`, `FullTable`, `Field` (what the symmetry would forbid), `Characters`,
`CharactersApart`, `Start`, `StartShare`.
-/
