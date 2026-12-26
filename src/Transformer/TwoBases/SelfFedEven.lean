module

public import Transformer.TwoBases.SelfFedStep
public import Mathlib.Analysis.Calculus.Deriv.Pow
public import Mathlib.Analysis.Calculus.MeanValue
public import Mathlib.Analysis.SpecialFunctions.Exp

/-!
# With right labels and two layers the clock does not speed up

Source: `experiments/capri_milli_mixed/README.md`, §§ *What makes the clock grow by its share* and
*A model in Lean, and where it fails*. There the clock's advantage over the table is read to grow
faster the larger the clock is, and why is open. Here is what a model says whose assumptions are
about the loss and the steps alone:

* the loss is the mean of any function of the margins of the seen pairs, and the margin of a pair is
  `clockGain · clock² + tableGain · entry²`, each part a product of two equal factors, the clock one
  number for all pairs and the table an entry for each (`seenMean`);
* the weights go down this loss (`hasDerivAt_seenMean_clock`, `hasDerivAt_seenMean_table`), all
  gradients over one denominator, which is part of the pace, and the steps, whose size against the
  weights is fixed, take a part of every factor that does not depend on its size
  (`integral_reading_step`): `clockBlur` of the clock and `tableBlur` of the table.

`TakeoverLaw.lean` has one pair and one blur for both.

* `IsBlurred.even_law`: then `tableGain · log clock − clockGain · Σ log entry` goes at a constant
  rate, whatever the loss, the margins and the sizes of the clock and of the table are. The pulls,
  which may change with the time in any way, cancel.
* `IsBlurred.no_speed_up`: so of two legs of one length, the logs of the entries fall less, in sum,
  in the one in which the clock grows more.

**What was read in the network is another thing.** In seed 4 the logs of the root mean squares of
the clock and of the table go by `+0.249` and `−0.024` from update 100,000 to 110,000, and by
`+0.440` and `−0.084` in the next 10,000: both go faster in the second leg. But the log of a root
mean square is not the sum of the logs, and under pulls that go any way with the time it can speed
up along with the clock (`exists_both_speed_up`). If each pair is pulled by the loss of its own
margin it cannot, at any moment at which the clock grows and speeds up (`IsBlurred.rootRate_turn`).
So the readings speak against a model of this kind and do not refute it: that takes the mean of the
logs of the entries, which was not read, or readings closer in time.

Two more things keep this from the network. AdamW divides each weight's gradient by its own number,
and then the gains change with the time and no longer cancel. And the network's table is rewritten
all the time, 10,000 updates later it correlates with itself by 0.67, where here an entry only grows
or shrinks. `SelfFedRest.lean` has other pulls per size, and `SelfFedWall.lean` a road with walls.
-/

@[expose] public section

namespace Transformer.TwoBases

open Finset Set

variable {Pair : Type*} [Fintype Pair]

/-- The mean over the seen pairs of a loss of their margins. -/
noncomputable def seenMean (loss : ℝ → ℝ) (clockGain tableGain clock : ℝ) (table : Pair → ℝ) : ℝ :=
  (∑ pair, loss (clockGain * clock ^ 2 + tableGain * table pair ^ 2)) / Fintype.card Pair

section Descent

variable {loss pull : ℝ → ℝ} (hloss : ∀ margin, HasDerivAt loss (-pull margin) margin)
  (clockGain tableGain clock : ℝ) (table : Pair → ℝ)

include hloss

/-- The clock is pulled by all pairs, -/
theorem hasDerivAt_seenMean_clock :
    HasDerivAt (fun clock => seenMean loss clockGain tableGain clock table)
      (-(2 * clockGain * (∑ pair, pull (clockGain * clock ^ 2 + tableGain * table pair ^ 2) /
        Fintype.card Pair) * clock)) clock := by
  have hpair : ∀ pair, HasDerivAt
      (fun clock => loss (clockGain * clock ^ 2 + tableGain * table pair ^ 2))
      (-pull (clockGain * clock ^ 2 + tableGain * table pair ^ 2) * (clockGain * (2 * clock)))
      clock := fun pair => by
    refine (hloss _).comp clock ?_
    simpa using ((hasDerivAt_pow 2 clock).const_mul clockGain).add_const
      (tableGain * table pair ^ 2)
  refine ((HasDerivAt.fun_sum fun pair _ => hpair pair).div_const _).congr_deriv ?_
  rw [sum_div, mul_sum, sum_mul, ← sum_neg_distrib]
  exact sum_congr rfl fun pair _ => by ring

/-- and an entry of the table by its own pair alone. -/
theorem hasDerivAt_seenMean_table [DecidableEq Pair] (pair : Pair) :
    HasDerivAt (fun entry => seenMean loss clockGain tableGain clock
        (Function.update table pair entry))
      (-(2 * tableGain * (pull (clockGain * clock ^ 2 + tableGain * table pair ^ 2) /
        Fintype.card Pair) * table pair)) (table pair) := by
  have hown : HasDerivAt (fun entry => loss (clockGain * clock ^ 2 + tableGain * entry ^ 2))
      (-pull (clockGain * clock ^ 2 + tableGain * table pair ^ 2) *
        (tableGain * (2 * table pair))) (table pair) := by
    refine (hloss _).comp (table pair) ?_
    simpa using ((hasDerivAt_pow 2 (table pair)).const_mul tableGain).const_add
      (clockGain * clock ^ 2)
  have hsplit : (fun entry => seenMean loss clockGain tableGain clock
      (Function.update table pair entry)) = fun entry =>
        (loss (clockGain * clock ^ 2 + tableGain * entry ^ 2) + ∑ other ∈ univ.erase pair,
          loss (clockGain * clock ^ 2 + tableGain * table other ^ 2)) / Fintype.card Pair := by
    funext entry
    rw [seenMean, ← add_sum_erase _ _ (mem_univ pair), Function.update_self]
    congr 2
    exact sum_congr rfl fun other hother => by
      rw [Function.update_of_ne (ne_of_mem_erase hother)]
  rw [hsplit]
  refine ((hown.add_const _).div_const _).congr_deriv ?_
  ring

end Descent

/-- A clock and a table of the seen pairs, each a product of two equal factors: the pull of a pair
moves the clock and its own entry, and the blur of the steps takes a part of both, at the pace of
the squares of the steps against the weights (`Pace.lean`). -/
def IsBlurred (pull : Pair → ℝ → ℝ) (clockGain tableGain clockBlur tableBlur : ℝ)
    (pace clock : ℝ → ℝ) (table : Pair → ℝ → ℝ) : Prop :=
  (∀ t, 0 ≤ t → HasDerivAt clock
    (pace t * ((2 * clockGain * ∑ pair, pull pair t - clockBlur) * clock t)) t) ∧
  ∀ pair t, 0 ≤ t → HasDerivAt (table pair)
    (pace t * ((2 * tableGain * pull pair t - tableBlur) * table pair t)) t

section Law

variable {pull : Pair → ℝ → ℝ} {clockGain tableGain clockBlur tableBlur : ℝ}
  {pace clock elapsed : ℝ → ℝ} {table : Pair → ℝ → ℝ}
  (h : IsBlurred pull clockGain tableGain clockBlur tableBlur pace clock table)
  (hclock : ∀ t, 0 ≤ t → 0 < clock t) (htable : ∀ pair t, 0 ≤ t → 0 < table pair t)
  (helapsed : ∀ t, 0 ≤ t → HasDerivAt elapsed (pace t) t)

include h hclock htable helapsed

/-- **The even law.** In the clock `elapsed` of the pace the log of the clock, times the table's
gain, less those of the entries, times the clock's gain, goes at the constant rate `clockGain ·
pairs · tableBlur − tableGain · clockBlur`. The pulls cancel, and the loss with them. -/
theorem IsBlurred.even_law {first last : ℝ} (hfirst : 0 ≤ first) (hlast : first ≤ last) :
    tableGain * (Real.log (clock last) - Real.log (clock first)) -
        clockGain * ∑ pair, (Real.log (table pair last) - Real.log (table pair first)) =
      (clockGain * Fintype.card Pair * tableBlur - tableGain * clockBlur) *
        (elapsed last - elapsed first) := by
  set rate := clockGain * Fintype.card Pair * tableBlur - tableGain * clockBlur with hrate
  have hderiv : ∀ t, 0 ≤ t → HasDerivAt (fun t => tableGain * Real.log (clock t) -
      clockGain * ∑ pair, Real.log (table pair t) - rate * elapsed t) 0 t := fun t ht => by
    have hentries := HasDerivAt.fun_sum fun pair (_ : pair ∈ Finset.univ) =>
      (h.2 pair t ht).log (htable pair t ht).ne'
    refine (((((h.1 t ht).log (hclock t ht).ne').const_mul tableGain).sub
      (hentries.const_mul clockGain)).sub ((helapsed t ht).const_mul rate)).congr_deriv ?_
    have hentry : ∀ pair, pace t * ((2 * tableGain * pull pair t - tableBlur) * table pair t) /
        table pair t = pace t * (2 * tableGain) * pull pair t - pace t * tableBlur := fun pair => by
      field_simp [(htable pair t ht).ne']
    rw [sum_congr rfl fun pair _ => hentry pair, sum_sub_distrib, ← mul_sum, sum_const, card_univ,
      nsmul_eq_mul, hrate]
    field_simp [(hclock t ht).ne']
    ring
  have hconstant := constant_of_has_deriv_right_zero
    (fun t ht => (hderiv t (hfirst.trans ht.1)).continuousAt.continuousWithinAt)
    (fun t ht => (hderiv t (hfirst.trans ht.1)).hasDerivWithinAt) last (right_mem_Icc.mpr hlast)
  rw [sum_sub_distrib]
  linarith

/-- **The two do not speed up together.** Let a second leg be as long as the first, in the clock of
the pace. If the log of the clock grows in it by as much or more, the logs of the table's entries
fall by as much or less, whatever the loss, the gains and the blurs. The theorem says nothing of a
model in which a part is a product of more than two factors. -/
theorem IsBlurred.no_speed_up (hclockGain : 0 < clockGain) (htableGain : 0 ≤ tableGain)
    {first last again finish : ℝ} (hfirst : 0 ≤ first) (hlast : first ≤ last) (hagain : 0 ≤ again)
    (hfinish : again ≤ finish)
    (hlegs : elapsed last - elapsed first = elapsed finish - elapsed again)
    (hfaster : Real.log (clock last) - Real.log (clock first) ≤
      Real.log (clock finish) - Real.log (clock again)) :
    ∑ pair, (Real.log (table pair last) - Real.log (table pair first)) ≤
      ∑ pair, (Real.log (table pair finish) - Real.log (table pair again)) := by
  have hone := h.even_law hclock htable helapsed hfirst hlast
  have htwo := h.even_law hclock htable helapsed hagain hfinish
  rw [hlegs, ← htwo] at hone
  have := mul_le_mul_of_nonneg_left hfaster htableGain
  exact le_of_mul_le_mul_left (by linarith) hclockGain

end Law

end Transformer.TwoBases
