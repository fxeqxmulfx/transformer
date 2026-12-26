module

public import Transformer.TwoBases.SelfFedEvenRun

/-!
# The same of the table's root mean square, which the runs read

Source: `experiments/capri_milli_mixed/README.md`, § *What the loss pushes*. `SelfFedEven.lean`
speaks of the sum of the logs of the table's entries, and the runs were read by the log of the root
of their mean square. For pulls that go any way with the time the two differ
(`exists_both_speed_up`). Here each pair is pulled by the loss of its own margin, by a pull that
does not grow with the margin, as cross-entropy has it.

* `hasDerivAt_logRoot`: the log of that root goes at `rootRate`, the mean of the entries' rates by
  their squares.
* `IsBlurred.hasDerivAt_pull`: how the pull of a pair changes, by the rates of the clock and of its
  own entry.
* `sum_mul_nonneg_of_crossing`: a fact on weighted sums.

From these `SelfFedEvenLegs.lean` has: **at a moment at which the clock does not shrink and its rate
does not fall, the rate of the root does not fall either**, and over two legs of one length on which
this holds all along the root falls less in the second.

**Against seed 4.** Its root mean square falls by 0.024 in the log from update 100,000 to 110,000
and by 0.084 in the next 10,000, while the clock's grows by 0.249 and 0.440. In this model the
clock's rate must then have fallen, or the clock shrunk, at some moment between, though on the whole
it nearly doubles. The readings are 10,000 updates apart and do not rule that out. So they speak
against the model and do not refute it.
-/

@[expose] public section

namespace Transformer.TwoBases

open Finset Set

variable {Pair : Type*} [Fintype Pair]

/-- A sum that is not negative stays so under weights, if from the lightest term above 0 on no
heavier one is below 0. -/
lemma sum_mul_nonneg_of_crossing {weight turn : Pair → ℝ} (hweight : ∀ pair, 0 ≤ weight pair)
    (hsum : 0 ≤ ∑ pair, turn pair)
    (hcross : ∀ pair other, weight pair ≤ weight other → 0 < turn pair → 0 ≤ turn other) :
    0 ≤ ∑ pair, weight pair * turn pair := by
  classical
  rcases (univ.filter fun pair => 0 < turn pair).eq_empty_or_nonempty with hnone | hsome
  · have hle : ∀ pair ∈ Finset.univ, turn pair ≤ 0 := fun pair _ =>
      not_lt.mp fun hpos => by
        have : pair ∈ univ.filter fun pair => 0 < turn pair := mem_filter.mpr ⟨mem_univ pair, hpos⟩
        rw [hnone] at this
        exact notMem_empty pair this
    have hzero := (sum_eq_zero_iff_of_nonpos hle).mp (le_antisymm (sum_nonpos hle) hsum)
    exact (sum_eq_zero fun pair hpair => by rw [hzero pair hpair, mul_zero]).ge
  · obtain ⟨light, hlight, hleast⟩ := exists_min_image _ weight hsome
    have hterm : ∀ pair ∈ Finset.univ,
        weight light * turn pair ≤ weight pair * turn pair := fun pair _ => by
      rcases le_or_gt (weight light) (weight pair) with h | h
      · exact mul_le_mul_of_nonneg_right h (hcross light pair h (mem_filter.mp hlight).2)
      · refine mul_le_mul_of_nonpos_right h.le (not_lt.mp fun hpos => ?_)
        exact absurd (hleast pair (mem_filter.mpr ⟨mem_univ pair, hpos⟩)) (not_le.mpr h)
    calc 0 ≤ weight light * ∑ pair, turn pair := mul_nonneg (hweight light) hsum
      _ = ∑ pair, weight light * turn pair := mul_sum _ _ _
      _ ≤ _ := sum_le_sum hterm

/-- The rate of an entry's log under the pull of its own margin. -/
noncomputable def entryRate (pull : ℝ → ℝ) (clockGain tableGain tableBlur clock entry : ℝ) : ℝ :=
  2 * tableGain * pull (clockGain * clock ^ 2 + tableGain * entry ^ 2) - tableBlur

/-- The rate of the log of the clock. -/
noncomputable def clockRate (pull : ℝ → ℝ) (clockGain tableGain clockBlur clock : ℝ)
    (table : Pair → ℝ) : ℝ :=
  2 * clockGain * ∑ pair, pull (clockGain * clock ^ 2 + tableGain * table pair ^ 2) - clockBlur

/-- The rate of the log of the table's root mean square. -/
noncomputable def rootRate (pull : ℝ → ℝ) (clockGain tableGain tableBlur clock : ℝ)
    (table : Pair → ℝ) : ℝ :=
  (∑ pair, table pair ^ 2 * entryRate pull clockGain tableGain tableBlur clock (table pair)) /
    ∑ pair, table pair ^ 2

section Moment

variable {pull drop : ℝ → ℝ} {clockGain tableGain clockBlur tableBlur : ℝ} {pace clock : ℝ → ℝ}
  {table : Pair → ℝ → ℝ} {time : ℝ}
  (h : IsBlurred (fun pair t => pull (clockGain * clock t ^ 2 + tableGain * table pair t ^ 2))
    clockGain tableGain clockBlur tableBlur pace clock table) (htime : 0 ≤ time)

include h htime

lemma IsBlurred.hasDerivAt_sq (pair : Pair) : HasDerivAt (fun t => table pair t ^ 2)
    (pace time * (2 * table pair time ^ 2 *
      entryRate pull clockGain tableGain tableBlur (clock time) (table pair time))) time :=
  ((h.2 pair time htime).fun_pow 2).congr_deriv (by rw [entryRate]; push_cast; ring)

/-- **The log of the root mean square goes at `rootRate`**, in the clock of the pace. -/
theorem IsBlurred.hasDerivAt_logRoot [Nonempty Pair] (htable : ∀ pair, 0 < table pair time) :
    HasDerivAt (fun t => Real.log √((∑ pair, table pair t ^ 2) / Fintype.card Pair))
      (pace time * rootRate pull clockGain tableGain tableBlur (clock time)
        fun pair => table pair time) time := by
  have hsum : 0 < ∑ pair, table pair time ^ 2 :=
    sum_pos (fun pair _ => pow_pos (htable pair) 2) univ_nonempty
  have hcard : (0 : ℝ) < Fintype.card Pair := by exact_mod_cast Fintype.card_pos
  have hroot : (fun t => Real.log √((∑ pair, table pair t ^ 2) / Fintype.card Pair)) =
      fun t => Real.log ((∑ pair, table pair t ^ 2) / Fintype.card Pair) / 2 := by
    funext t
    exact Real.log_sqrt (by positivity)
  rw [hroot]
  refine ((((HasDerivAt.fun_sum fun pair _ => h.hasDerivAt_sq htime pair).div_const _).log
    (by positivity)).div_const 2).congr_deriv ?_
  rw [← mul_sum, rootRate]
  simp_rw [mul_assoc (2 : ℝ), ← mul_sum]
  field_simp

variable (hpull : ∀ margin, HasDerivAt pull (-drop margin) margin)

include hpull

/-- How the margin of a pair moves its pull. -/
lemma IsBlurred.hasDerivAt_pull (pair : Pair) :
    HasDerivAt (fun t => pull (clockGain * clock t ^ 2 + tableGain * table pair t ^ 2))
      (pace time * (-drop (clockGain * clock time ^ 2 + tableGain * table pair time ^ 2) *
        (2 * clockGain * clock time ^ 2 * clockRate pull clockGain tableGain clockBlur (clock time)
          (fun pair => table pair time) + 2 * tableGain * (table pair time ^ 2 *
            entryRate pull clockGain tableGain tableBlur (clock time) (table pair time)))))
      time := by
  have hclock : HasDerivAt (fun t => clock t ^ 2) (pace time * (2 * clock time ^ 2 *
      clockRate pull clockGain tableGain clockBlur (clock time) fun pair => table pair time))
        time :=
    ((h.1 time htime).fun_pow 2).congr_deriv (by rw [clockRate]; push_cast; ring)
  exact ((hpull _).comp time ((hclock.const_mul clockGain).add
    ((h.hasDerivAt_sq htime pair).const_mul tableGain))).congr_deriv (by
      rw [Pi.add_apply]
      ring)

end Moment

end Transformer.TwoBases
