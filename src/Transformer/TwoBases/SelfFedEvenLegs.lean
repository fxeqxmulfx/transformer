module

public import Transformer.TwoBases.SelfFedEvenRoot

/-!
# While the clock speeds up, the root mean square of the table falls no faster

Source: `experiments/capri_milli_mixed/README.md`, § *What the loss pushes*, on the model of
`SelfFedEven.lean` with the pulls and the rates of `SelfFedEvenRoot.lean`.

* `IsBlurred.rootRate_turn`: at one moment. The table's root goes at the mean of its entries' rates
  by their squares. Two things bring this mean up: entries that grow faster gain weight, and if the
  clock's rate does not fall, the pulls that rise are those of the larger entries, whose margins
  fall.
* `IsBlurred.logRoot_leg_le`: over two legs of one length.

`SelfFedEvenApart.lean` has the instances, and shows that it is not so for pulls that go any way
with the time.
-/

@[expose] public section

namespace Transformer.TwoBases

open Finset Set

variable {Pair : Type*} [Fintype Pair] [Nonempty Pair] {pull drop : ℝ → ℝ}
  {clockGain tableGain clockBlur tableBlur : ℝ} {pace clock elapsed : ℝ → ℝ} {table : Pair → ℝ → ℝ}
  (h : IsBlurred (fun pair t => pull (clockGain * clock t ^ 2 + tableGain * table pair t ^ 2))
    clockGain tableGain clockBlur tableBlur pace clock table)
  (hpull : ∀ margin, HasDerivAt pull (-drop margin) margin) (hdrop : ∀ margin, 0 ≤ drop margin)
  (hclockGain : 0 < clockGain) (htableGain : 0 ≤ tableGain)

include h hpull hdrop hclockGain htableGain

/-- **While the clock grows no slower, the table's root mean square falls no faster**: at a moment
at which the clock does not shrink and its rate does not fall, the rate of the root does not fall.
-/
theorem IsBlurred.rootRate_turn {time : ℝ} (htime : 0 ≤ time) (hpace : 0 < pace time)
    (htable : ∀ pair, 0 < table pair time)
    (hgrows : 0 ≤ clockRate pull clockGain tableGain clockBlur (clock time) fun pair =>
      table pair time)
    (hspeeds : 0 ≤ deriv (fun t => clockRate pull clockGain tableGain clockBlur (clock t)
      fun pair => table pair t) time) :
    ∃ turn, 0 ≤ turn ∧ HasDerivAt (fun t => rootRate pull clockGain tableGain tableBlur (clock t)
      fun pair => table pair t) turn time := by
  set rate := fun pair =>
    entryRate pull clockGain tableGain tableBlur (clock time) (table pair time) with hrate
  set grows := clockRate pull clockGain tableGain clockBlur (clock time) fun pair => table pair time
  set weight := fun pair => table pair time ^ 2 with hweight
  set turn := fun pair => pace time *
    (-drop (clockGain * clock time ^ 2 + tableGain * weight pair) *
      (2 * clockGain * clock time ^ 2 * grows + 2 * tableGain * (weight pair * rate pair)))
    with hturn
  have hpulls : ∀ pair, HasDerivAt
      (fun t => pull (clockGain * clock t ^ 2 + tableGain * table pair t ^ 2)) (turn pair) time :=
    fun pair => h.hasDerivAt_pull htime hpull pair
  have hweightPos : ∀ pair, 0 < weight pair := fun pair => pow_pos (htable pair) 2
  have hsum : 0 < ∑ pair, weight pair := sum_pos (fun pair _ => hweightPos pair) univ_nonempty
  -- The pulls rise in all, as the clock's rate does.
  have hturns : 0 ≤ ∑ pair, turn pair := by
    have hderiv : HasDerivAt (fun t => clockRate pull clockGain tableGain clockBlur (clock t)
        fun pair => table pair t) (2 * clockGain * ∑ pair, turn pair) time :=
      ((HasDerivAt.fun_sum fun pair _ => hpulls pair).const_mul (2 * clockGain)).sub_const clockBlur
    rw [hderiv.deriv] at hspeeds
    exact nonneg_of_mul_nonneg_right hspeeds (by positivity)
  -- Those that rise are the pulls of the larger entries.
  have hantitone : Antitone pull := antitone_of_hasDerivAt_nonpos hpull fun margin =>
    neg_nonpos.mpr (hdrop margin)
  have hcross : 0 ≤ ∑ pair, weight pair * turn pair := by
    refine sum_mul_nonneg_of_crossing (fun pair => (hweightPos pair).le) hturns
      fun pair other hle hpos => ?_
    have hown : 0 ≤ 2 * clockGain * clock time ^ 2 * grows := by positivity
    have hfalls : 2 * clockGain * clock time ^ 2 * grows +
        2 * tableGain * (weight pair * rate pair) < 0 := by
      by_contra hnot
      refine absurd hpos (not_lt.mpr (mul_nonpos_of_nonneg_of_nonpos hpace.le ?_))
      exact mul_nonpos_of_nonpos_of_nonneg (neg_nonpos.mpr (hdrop _)) (not_lt.mp hnot)
    have hrateLe : rate other ≤ rate pair := by
      simp only [hrate, entryRate]
      gcongr
      exact hantitone (by gcongr)
    have hratePair : rate pair ≤ 0 := by
      by_contra hnot
      have : 0 ≤ 2 * tableGain * (weight pair * rate pair) :=
        mul_nonneg (by positivity) (mul_nonneg (hweightPos pair).le (not_le.mp hnot).le)
      linarith
    have hterm : weight other * rate other ≤ weight pair * rate pair :=
      calc weight other * rate other ≤ weight other * rate pair :=
            mul_le_mul_of_nonneg_left hrateLe (hweightPos other).le
        _ ≤ _ := mul_le_mul_of_nonpos_right hle hratePair
    have hterms := mul_le_mul_of_nonneg_left hterm (show 0 ≤ 2 * tableGain by positivity)
    exact mul_nonneg hpace.le
      (mul_nonneg_of_nonpos_of_nonpos (neg_nonpos.mpr (hdrop _)) (by linarith))
  -- The entries that grow faster gain weight.
  have hspread : (∑ pair, weight pair * rate pair) ^ 2 ≤
      (∑ pair, weight pair) * ∑ pair, weight pair * rate pair ^ 2 :=
    sum_sq_le_sum_mul_sum_of_sq_le_mul _ (fun pair _ => (hweightPos pair).le)
      (fun pair _ => mul_nonneg (hweightPos pair).le (sq_nonneg _)) fun pair _ => by
        rw [mul_pow, ← mul_assoc, ← sq]
  refine ⟨(2 * pace time * ((∑ pair, weight pair) * ∑ pair, weight pair * rate pair ^ 2 -
      (∑ pair, weight pair * rate pair) ^ 2) +
        2 * tableGain * (∑ pair, weight pair) * ∑ pair, weight pair * turn pair) /
          (∑ pair, weight pair) ^ 2, ?_, ?_⟩
  · have := sub_nonneg.mpr hspread
    positivity
  · have hnumerator : HasDerivAt (fun t => ∑ pair, table pair t ^ 2 *
        entryRate pull clockGain tableGain tableBlur (clock t) (table pair t))
        (∑ pair, (pace time * (2 * weight pair * rate pair) * rate pair +
          weight pair * (2 * tableGain * turn pair))) time :=
      HasDerivAt.fun_sum fun pair _ => (h.hasDerivAt_sq htime pair).fun_mul
        (((hpulls pair).const_mul (2 * tableGain)).sub_const tableBlur)
    have hdenominator : HasDerivAt (fun t => ∑ pair, table pair t ^ 2)
        (∑ pair, pace time * (2 * weight pair * rate pair)) time :=
      HasDerivAt.fun_sum fun pair _ => h.hasDerivAt_sq htime pair
    refine (hnumerator.fun_div hdenominator hsum.ne').congr_deriv ?_
    have hone : ∑ pair, (pace time * (2 * weight pair * rate pair) * rate pair +
        weight pair * (2 * tableGain * turn pair)) =
          2 * pace time * ∑ pair, weight pair * rate pair ^ 2 +
            2 * tableGain * ∑ pair, weight pair * turn pair := by
      rw [mul_sum, mul_sum, ← sum_add_distrib]
      exact sum_congr rfl fun pair _ => by ring
    have htwo : ∑ pair, pace time * (2 * weight pair * rate pair) =
        2 * pace time * ∑ pair, weight pair * rate pair := by
      rw [mul_sum]
      exact sum_congr rfl fun pair _ => by ring
    rw [hone, htwo]
    congr 1
    change _ * ∑ pair, weight pair - (∑ pair, weight pair * rate pair) * _ = _
    ring

/-- **Of two legs of one length, the root falls less in the second**, if all along the clock does
not shrink and its rate does not fall. `elapsed` is the clock of the pace. -/
theorem IsBlurred.logRoot_leg_le {first middle last : ℝ} (hfirst : 0 ≤ first)
    (hmiddle : first ≤ middle) (hlast : middle ≤ last) (hpace : ∀ t, 0 ≤ t → 0 < pace t)
    (helapsed : ∀ t, 0 ≤ t → HasDerivAt elapsed (pace t) t)
    (hlegs : elapsed middle - elapsed first = elapsed last - elapsed middle)
    (htable : ∀ pair, ∀ t ∈ Icc first last, 0 < table pair t)
    (hgrows : ∀ t ∈ Icc first last, 0 ≤ clockRate pull clockGain tableGain clockBlur (clock t)
      fun pair => table pair t)
    (hspeeds : ∀ t ∈ Icc first last, 0 ≤ deriv (fun t => clockRate pull clockGain tableGain
      clockBlur (clock t) fun pair => table pair t) t) :
    Real.log √((∑ pair, table pair middle ^ 2) / Fintype.card Pair) -
        Real.log √((∑ pair, table pair first ^ 2) / Fintype.card Pair) ≤
      Real.log √((∑ pair, table pair last ^ 2) / Fintype.card Pair) -
        Real.log √((∑ pair, table pair middle ^ 2) / Fintype.card Pair) := by
  set root := fun t =>
    rootRate pull clockGain tableGain tableBlur (clock t) fun pair => table pair t
  set size := fun t => Real.log √((∑ pair, table pair t ^ 2) / Fintype.card Pair)
  have hstart : ∀ t ∈ Icc first last, 0 ≤ t := fun t ht => hfirst.trans ht.1
  have hturn := fun t (ht : t ∈ Icc first last) => h.rootRate_turn hpull hdrop hclockGain htableGain
    (hstart t ht) (hpace t (hstart t ht)) (fun pair => htable pair t ht) (hgrows t ht)
    (hspeeds t ht)
  choose! turn hturnNonneg hturnDeriv using hturn
  have hmonotone : MonotoneOn root (Icc first last) :=
    monotoneOn_of_hasDerivWithinAt_nonneg (convex_Icc _ _)
      (fun t ht => (hturnDeriv t ht).continuousAt.continuousWithinAt)
      (fun t ht => (hturnDeriv t (interior_subset ht)).hasDerivWithinAt)
      fun t ht => hturnNonneg t (interior_subset ht)
  have hsize : ∀ t ∈ Icc first last, HasDerivAt (fun t => size t - root middle * elapsed t)
      (pace t * (root t - root middle)) t := fun t ht =>
    ((h.hasDerivAt_logRoot (hstart t ht) fun pair => htable pair t ht).sub
      ((helapsed t (hstart t ht)).const_mul (root middle))).congr_deriv (by
        simp only [root]
        ring)
  have hmem : middle ∈ Icc first last := ⟨hmiddle, hlast⟩
  have hbefore : Icc first middle ⊆ Icc first last := Icc_subset_Icc_right hlast
  have hafter : Icc middle last ⊆ Icc first last := Icc_subset_Icc_left hmiddle
  have hdown := antitoneOn_of_hasDerivWithinAt_nonpos (convex_Icc first middle)
    (fun t ht => (hsize t (hbefore ht)).continuousAt.continuousWithinAt)
    (fun t ht => (hsize t (hbefore (interior_subset ht))).hasDerivWithinAt) fun t ht => by
      have ht' := hbefore (interior_subset ht)
      exact mul_nonpos_of_nonneg_of_nonpos (hpace t (hstart t ht')).le
        (sub_nonpos.mpr (hmonotone ht' hmem (interior_subset ht).2))
  have hup := monotoneOn_of_hasDerivWithinAt_nonneg (convex_Icc middle last)
    (fun t ht => (hsize t (hafter ht)).continuousAt.continuousWithinAt)
    (fun t ht => (hsize t (hafter (interior_subset ht))).hasDerivWithinAt) fun t ht => by
      have ht' := hafter (interior_subset ht)
      exact mul_nonneg (hpace t (hstart t ht')).le
        (sub_nonneg.mpr (hmonotone hmem ht' (interior_subset ht).1))
  have hone := hdown (left_mem_Icc.mpr hmiddle) (right_mem_Icc.mpr hmiddle) hmiddle
  have htwo := hup (left_mem_Icc.mpr hlast) (right_mem_Icc.mpr hlast) hlast
  simp only at hone htwo
  have : root middle * (elapsed middle - elapsed first) =
      root middle * (elapsed last - elapsed middle) := by rw [hlegs]
  linarith

end Transformer.TwoBases
