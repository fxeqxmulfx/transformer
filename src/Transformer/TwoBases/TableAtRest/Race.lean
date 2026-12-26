module

public import Mathlib.Analysis.Calculus.Deriv.Inv
public import Transformer.TwoBases.TakeoverLaw

/-!
# A clock beside a table, both made of units of three factors: the law of the race

Source: `experiments/capri_milli_convergence/task.md`, *What is known*, 2 and 3: the table comes
first, and the clock takes its place in some seeds and not in others. This is a model of two
numbers. A block of units whose three functions grow together by the factor `scale` has scores that
grow as `scale ^ 3` and a weight decay that grows as `scale ^ 2`. So let `clock` and `table` be the
lengths of the weights of two blocks. On a seen pair the answer leads by
`clockGain * clock ^ 3 + tableGain * table ^ 3`, and what is descended is the loss of this lead plus
`decay / 2` times the square of all weights.

`TakeoverLaw.lean` has the same with two factors in place of three. There the block of the larger
gain wins from every start. With three factors it does not (`RaceEnds.lean`).

* `sharedObjective`, `hasDerivAt_sharedObjective`: `IsRace` is the descent of the objective.
* `IsRace.gap_law`: along the flow `1 / (clockGain * clock) - 1 / (tableGain * table)` grows by the
  factor `exp (decay * t)`, whatever the loss.

What is assumed and not shown: each block keeps its shape and only its size moves, the two blocks
have the same lead at every seen pair, and the descent is gradient flow and not AdamW.
-/

@[expose] public section

namespace Transformer.TwoBases.TableAtRest

open Set

/-- The loss of the lead that two blocks of units of three factors have together, plus the plain
weight decay. -/
noncomputable def sharedObjective (loss : ℝ → ℝ) (clockGain tableGain decay clock table : ℝ) : ℝ :=
  loss (clockGain * clock ^ 3 + tableGain * table ^ 3) + decay / 2 * (clock ^ 2 + table ^ 2)

/-- **The flow of the two lengths.** `pull t` is how fast the loss falls with the lead at the time
`t`. It is the same for both blocks, and otherwise any function of time. -/
structure IsRace (pull : ℝ → ℝ) (clockGain tableGain decay : ℝ) (clock table : ℝ → ℝ) : Prop where
  /-- The length of the clock. -/
  clock : ∀ t, 0 ≤ t →
    HasDerivAt clock ((3 * clockGain * pull t * clock t - decay) * clock t) t
  /-- The length of the table. -/
  table : ∀ t, 0 ≤ t →
    HasDerivAt table ((3 * tableGain * pull t * table t - decay) * table t) t

/-- **The race is the descent of the objective**, with the pull `-loss'` at the common lead. -/
theorem hasDerivAt_sharedObjective {loss pull : ℝ → ℝ}
    (slope : ∀ lead, HasDerivAt loss (-pull lead) lead) (clockGain tableGain decay clock table : ℝ) :
    HasDerivAt (fun clock => sharedObjective loss clockGain tableGain decay clock table)
      (-((3 * clockGain * pull (clockGain * clock ^ 3 + tableGain * table ^ 3) * clock - decay) *
        clock)) clock ∧
    HasDerivAt (fun table => sharedObjective loss clockGain tableGain decay clock table)
      (-((3 * tableGain * pull (clockGain * clock ^ 3 + tableGain * table ^ 3) * table - decay) *
        table)) table := by
  have cube : ∀ s : ℝ, HasDerivAt (fun s => s ^ 3) (3 * s ^ 2) s := fun s => by
    simpa using hasDerivAt_pow 3 s
  have square : ∀ s : ℝ, HasDerivAt (fun s => s ^ 2) (2 * s) s := fun s => by
    simpa using hasDerivAt_pow 2 s
  constructor
  · have lead := ((cube clock).const_mul clockGain).add_const (tableGain * table ^ 3)
    have price := ((square clock).add_const (table ^ 2)).const_mul (decay / 2)
    refine (((slope _).comp clock lead).add price).congr_deriv ?_
    ring
  · have lead := ((cube table).const_mul tableGain).const_add (clockGain * clock ^ 3)
    have price := ((square table).const_add (clock ^ 2)).const_mul (decay / 2)
    refine (((slope _).comp table lead).add price).congr_deriv ?_
    ring

namespace IsRace

variable {pull : ℝ → ℝ} {clockGain tableGain decay : ℝ} {clock table : ℝ → ℝ}

/-- The two blocks may be exchanged. -/
lemma swap (race : IsRace pull clockGain tableGain decay clock table) :
    IsRace pull tableGain clockGain decay table clock := ⟨race.table, race.clock⟩

/-- A clock that starts with some length keeps some. -/
lemma clock_pos (race : IsRace pull clockGain tableGain decay clock table)
    (continuous : ContinuousOn pull (Ici 0)) (start : 0 < clock 0) {t : ℝ} (after : 0 ≤ t) : 0 < clock t := by
  have clock_continuous : ContinuousOn clock (Ici 0) := fun s hs =>
    (race.clock s hs).continuousAt.continuousWithinAt
  rw [eq_mul_exp_integral (rate := fun s => 3 * clockGain * pull s * clock s - decay)
    (((continuousOn_const.mul continuous).mul clock_continuous).sub
      continuousOn_const) race.clock after]
  positivity

/-- A table that starts with some length keeps some. -/
lemma table_pos (race : IsRace pull clockGain tableGain decay clock table)
    (continuous : ContinuousOn pull (Ici 0)) (start : 0 < table 0) {t : ℝ} (after : 0 ≤ t) : 0 < table t :=
  race.swap.clock_pos continuous start after

/-- What stands against a block, `1 / (gain * length)`, falls with the pull and grows with the
decay. -/
lemma hasDerivAt_inverse (race : IsRace pull clockGain tableGain decay clock table)
    (gain : clockGain ≠ 0) {t : ℝ} (after : 0 ≤ t) (length : clock t ≠ 0) :
    HasDerivAt (fun s => 1 / (clockGain * clock s))
      (decay * (1 / (clockGain * clock t)) - 3 * pull t) t := by
  have product : clockGain * clock t ≠ 0 := mul_ne_zero gain length
  have grown : HasDerivAt (fun s => clockGain * clock s) _ t :=
    (race.clock t after).const_mul clockGain
  simp only [one_div]
  refine (grown.fun_inv product).congr_deriv ?_
  field_simp
  ring

/-- **The law of the race.** The difference of the two inverses grows by the factor
`exp (decay * t)`. The pull is not in it: it falls out for every loss, also when the pull changes
with time in any continuous way. Without decay the difference never changes. -/
theorem gap_law (race : IsRace pull clockGain tableGain decay clock table)
    (continuous : ContinuousOn pull (Ici 0)) (clock_gain : 0 < clockGain) (table_gain : 0 < tableGain)
    (clock_start : 0 < clock 0) (table_start : 0 < table 0) {t : ℝ} (after : 0 ≤ t) :
    1 / (clockGain * clock t) - 1 / (tableGain * table t) =
      (1 / (clockGain * clock 0) - 1 / (tableGain * table 0)) * Real.exp (decay * t) := by
  have law := eq_mul_exp_integral (rate := fun _ => decay)
    (f := fun s => 1 / (clockGain * clock s) - 1 / (tableGain * table s)) continuousOn_const
    (fun s hs => ((race.hasDerivAt_inverse clock_gain.ne' hs
      (race.clock_pos continuous clock_start hs).ne').sub
      (race.swap.hasDerivAt_inverse table_gain.ne' hs
        (race.table_pos continuous table_start hs).ne')).congr_deriv (by ring)) after
  rw [law, intervalIntegral.integral_const]
  simp [mul_comm]

end IsRace

/-- With no pull both lengths shrink at the rate of the decay. -/
lemma isRace_no_pull : IsRace (fun _ => 0) 2 1 1 (fun t => 3 * Real.exp (-t))
    fun t => Real.exp (-t) where
  clock t _ := (((hasDerivAt_neg t).exp).const_mul 3).congr_deriv (by ring)
  table t _ := ((hasDerivAt_neg t).exp).congr_deriv (by ring)

/-- The slopes of the objective for the loss `-lead`, whose pull is one everywhere. -/
example := hasDerivAt_sharedObjective (loss := fun lead => -lead) (pull := fun _ => 1)
  (fun lead => hasDerivAt_neg lead) 2 1 1 3 4

example (t : ℝ) (after : 0 ≤ t) :=
  isRace_no_pull.gap_law continuousOn_const two_pos one_pos (by simp) (by simp) after

end Transformer.TwoBases.TableAtRest
