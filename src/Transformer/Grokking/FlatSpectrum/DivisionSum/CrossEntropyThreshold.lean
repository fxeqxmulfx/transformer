module

public import Transformer.Grokking.FlatSpectrum.Training.UnitBall

/-!
# An explicit weight decay below which a trained fit nearly has the largest margin

Source: the task `(a / b + c) mod 97` of `experiments/capri_milli_v3/README.md`, trained with the
cross-entropy and weight decay; the argument sharpens `review/flat_spectrum.md`, *Training with
cross-entropy*, items XE5 and XE6, whose limits are here replaced by a formula.

Let the probes have norm at most `scale`, let `κ = (number of samples) · (number of classes − 1)`
(`wrongCount`), and let a competitor `X'` of nuclear norm at most one have every gap at least
`gain > 0`. Fix a loss of margin `slack > 0` that is still acceptable.

* A product with `‖X‖_S1 ≤ log (2 κ) / slack` has a gap at most `2 · scale · log (2 κ) / slack`,
  hence the loss at least `lossFloor = log (1 + exp (−2 · scale · log (2 κ) / slack))`.
* The competitor at the size `t = log (2 κ / lossFloor) / gain` has the loss at most
  `κ exp (−t · gain) = lossFloor / 2`, at the price `decay · t`.

So for `decay < lossFloor · gain / (2 log (2 κ / lossFloor))` (`decayThreshold`) every trained fit
is larger than `log (2 κ) / slack` (`div_slack_lt_nuclearNorm_of_isDecayedMin`), and the
constant `log (2 κ)` by which its margin can fall behind the competitor of the same size is below
`slack` per unit of size: its normalized margin is at least `gain − slack`
(`sub_slack_le_margin_of_isDecayedMin`). The width of the factorization does not enter.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum

open Matrix Transformer.Grokking.FlatSpectrum.Training

/-- The number `κ` of pairs of a sample and a wrong class. -/
noncomputable def wrongCount (samples classes : ℕ) : ℝ :=
  (samples : ℝ) * ((classes : ℝ) - 1)

/-- The least loss of a product of nuclear norm at most `log (2 κ) / slack`. -/
noncomputable def lossFloor (count scale slack : ℝ) : ℝ :=
  Real.log (1 + Real.exp (-(2 * scale * (Real.log (2 * count) / slack))))

/-- The weight decay below which a trained fit has the normalized margin `gain − slack`. -/
noncomputable def decayThreshold (count scale gain slack : ℝ) : ℝ :=
  lossFloor count scale slack * gain /
    (2 * Real.log (2 * count / lossFloor count scale slack))

variable {count scale gain slack decay : ℝ}

lemma lossFloor_pos : 0 < lossFloor count scale slack :=
  Real.log_pos (by linarith [Real.exp_pos (-(2 * scale * (Real.log (2 * count) / slack)))])

/-- The floor is at most `log 2 < 1`. -/
lemma lossFloor_lt_one (count_ge : 1 ≤ count) (scale_nonneg : 0 ≤ scale) (slack_pos : 0 < slack) :
    lossFloor count scale slack < 1 := by
  have exponential_le : Real.exp (-(2 * scale * (Real.log (2 * count) / slack))) ≤ 1 :=
    Real.exp_le_one_iff.mpr (neg_nonpos.mpr (mul_nonneg (by positivity)
      (div_nonneg (Real.log_nonneg (by linarith)) slack_pos.le)))
  have logarithm_le : lossFloor count scale slack ≤ Real.log 2 :=
    Real.log_le_log (by positivity) (by linarith)
  linarith [Real.log_two_lt_d9]

/-- The size at which the competitor is taken is positive. -/
lemma log_div_lossFloor_pos (count_ge : 1 ≤ count) (scale_nonneg : 0 ≤ scale)
    (slack_pos : 0 < slack) : 0 < Real.log (2 * count / lossFloor count scale slack) := by
  refine Real.log_pos ((one_lt_div lossFloor_pos).mpr ?_)
  linarith [lossFloor_lt_one count_ge scale_nonneg slack_pos]

lemma decayThreshold_pos (count_ge : 1 ≤ count) (scale_nonneg : 0 ≤ scale) (gain_pos : 0 < gain)
    (slack_pos : 0 < slack) : 0 < decayThreshold count scale gain slack :=
  div_pos (mul_pos lossFloor_pos gain_pos)
    (mul_pos two_pos (log_div_lossFloor_pos count_ge scale_nonneg slack_pos))

variable {m n k S C : Type*} [Fintype m] [Fintype n] [Fintype k] [Fintype S] [Fintype C]
  [Nonempty S] [Nontrivial C]

omit [Fintype m] [Fintype n] [Fintype k] in
variable (S C) in
lemma one_le_wrongCount : 1 ≤ wrongCount (Fintype.card S) (Fintype.card C) := by
  have samples_ge : (1 : ℝ) ≤ Fintype.card S := Nat.one_le_cast.mpr Fintype.card_pos
  have classes_ge : (2 : ℝ) ≤ Fintype.card C := by exact_mod_cast Fintype.one_lt_card
  exact one_le_mul_of_one_le_of_one_le samples_ge (by linarith)

variable [DecidableEq n] {probe : S → C → Matrix m n ℂ} {label : S → C}
  {competitor : Matrix m n ℂ} {U : Matrix m k ℂ} {V : Matrix n k ℂ}

/-- A product of nuclear norm at most `log (2 κ) / slack` has the loss at least `lossFloor`. -/
lemma lossFloor_le_ceLoss (scale_nonneg : 0 ≤ scale)
    (probe_le : ∀ sample candidate, frobeniusSq (probe sample candidate) ≤ scale ^ 2)
    {X : Matrix m n ℂ}
    (small : nuclearNorm X ≤ Real.log (2 * count) / slack) :
    lossFloor count scale slack ≤ ceLoss probe label X := by
  obtain ⟨sample, candidate, wrong, -⟩ := exists_gap_eq_margin probe label X
  have gap_le := (gap_le_mul_nuclearNorm (y := label) scale_nonneg probe_le X sample
    candidate).trans (mul_le_mul_of_nonneg_left small (by positivity))
  refine (Real.log_le_log (by positivity) ?_).trans (log_le_ceLoss probe label X wrong)
  linarith [Real.exp_le_exp.mpr (neg_le_neg gap_le)]

/-- **Below the threshold a trained fit is large**: for `0 < decay < decayThreshold` the product of
a factorization of least weight-decayed cross-entropy has the nuclear norm above
`log (2 κ) / slack`. The competitor at the size `log (2 κ / lossFloor) / gain` costs less than
`lossFloor / 2 + lossFloor / 2`, and a smaller product costs at least `lossFloor`. -/
theorem div_slack_lt_nuclearNorm_of_isDecayedMin (scale_nonneg : 0 ≤ scale)
    (probe_le : ∀ sample candidate, frobeniusSq (probe sample candidate) ≤ scale ^ 2)
    (competitor_le : nuclearNorm competitor ≤ 1) (gain_pos : 0 < gain)
    (gain_le : ∀ sample candidate, candidate ≠ label sample →
      gain ≤ gap probe label competitor sample candidate)
    (slack_pos : 0 < slack) (decay_pos : 0 < decay)
    (decay_lt : decay < decayThreshold (wrongCount (Fintype.card S) (Fintype.card C)) scale gain
      slack) (trained : IsDecayedMin (ceLoss probe label) decay U V) :
    Real.log (2 * wrongCount (Fintype.card S) (Fintype.card C)) / slack <
      nuclearNorm (U * Vᴴ) := by
  have count_ge := one_le_wrongCount S C
  have wrongCount_eq : (Fintype.card S : ℝ) * (Fintype.card C - 1) =
    wrongCount (Fintype.card S) (Fintype.card C) := rfl
  have logarithm_pos := log_div_lossFloor_pos count_ge scale_nonneg slack_pos
  have floor_pos : 0 < lossFloor (wrongCount (Fintype.card S) (Fintype.card C)) scale slack :=
    lossFloor_pos
  by_contra small
  have floor_le := lossFloor_le_ceLoss (label := label) scale_nonneg probe_le (not_lt.mp small)
  rw [decayThreshold, lt_div_iff₀ (by positivity)] at decay_lt
  generalize lossFloor (wrongCount (Fintype.card S) (Fintype.card C)) scale slack = floor
    at logarithm_pos floor_pos floor_le decay_lt
  set size := Real.log (2 * wrongCount (Fintype.card S) (Fintype.card C) / floor) / gain
    with size_eq
  have size_nonneg : 0 ≤ size := (div_pos logarithm_pos gain_pos).le
  have compared := trained.ceLoss_add_le decay_pos.le competitor_le size_nonneg
  have competitor_loss := ceLoss_le_mul_exp (A := probe) (y := label) (X := size • competitor)
    (μ := size * gain) fun sample candidate wrong => by
      rw [gap_smul]
      exact mul_le_mul_of_nonneg_left (gain_le sample candidate wrong) size_nonneg
  have exponential_eq : wrongCount (Fintype.card S) (Fintype.card C) *
      Real.exp (-(size * gain)) = floor / 2 := by
    rw [size_eq, div_mul_cancel₀ _ gain_pos.ne', Real.exp_neg,
      Real.exp_log (div_pos (by linarith) floor_pos)]
    field_simp
  have price_lt : decay * size < floor / 2 := by
    rw [size_eq, ← mul_div_assoc, div_lt_iff₀ gain_pos]
    linarith
  rw [wrongCount_eq, exponential_eq] at competitor_loss
  linarith [mul_nonneg decay_pos.le (nuclearNorm_nonneg (U * Vᴴ))]

/-- **Below the threshold a trained fit has the margin of the competitor up to the slack**: for
`0 < decay < decayThreshold` and `slack ≤ gain`, the normalized product of a factorization of
least weight-decayed cross-entropy has the margin at least `gain − slack`. -/
theorem sub_slack_le_margin_of_isDecayedMin (scale_nonneg : 0 ≤ scale)
    (probe_le : ∀ sample candidate, frobeniusSq (probe sample candidate) ≤ scale ^ 2)
    (competitor_le : nuclearNorm competitor ≤ 1)
    (gain_le : ∀ sample candidate, candidate ≠ label sample →
      gain ≤ gap probe label competitor sample candidate)
    (slack_pos : 0 < slack) (slack_le : slack ≤ gain) (decay_pos : 0 < decay)
    (decay_lt : decay < decayThreshold (wrongCount (Fintype.card S) (Fintype.card C)) scale gain
      slack) (trained : IsDecayedMin (ceLoss probe label) decay U V) :
    0 < nuclearNorm (U * Vᴴ) ∧
      gain - slack ≤ margin probe label ((nuclearNorm (U * Vᴴ))⁻¹ • (U * Vᴴ)) := by
  have large := div_slack_lt_nuclearNorm_of_isDecayedMin scale_nonneg probe_le competitor_le
    (slack_pos.trans_le slack_le) gain_le slack_pos decay_pos decay_lt trained
  have count_ge := one_le_wrongCount S C
  have norm_pos : 0 < nuclearNorm (U * Vᴴ) :=
    (div_nonneg (Real.log_nonneg (by linarith)) slack_pos.le).trans_lt large
  rw [div_lt_iff₀ slack_pos] at large
  have norm_mul_le := mul_le_mul_of_nonneg_left slack_le norm_pos.le
  refine ⟨norm_pos, ?_⟩
  rw [margin_inv_smul, le_div_iff₀ norm_pos]
  have margin_ge := le_margin fun sample candidate wrong =>
    trained.sub_log_le_gap decay_pos.le competitor_le gain_le (large.le.trans norm_mul_le) wrong
  rw [wrongCount] at large
  linarith

/-! The witness: one sample of a `1 × 1` product read with the code `±1`, so `κ = 1`, against the
competitor `1` of margin `2`, with the slack `1` and half of the threshold as the weight decay. -/

example : lossFloor 1 1 1 < 1 := lossFloor_lt_one le_rfl zero_le_one one_pos

example := log_div_lossFloor_pos (le_refl 1) zero_le_one one_pos

lemma half_decayThreshold_signProbe :
    0 < decayThreshold (wrongCount (Fintype.card (Fin 1)) (Fintype.card Bool)) 1 2 1 / 2 ∧
      decayThreshold (wrongCount (Fintype.card (Fin 1)) (Fintype.card Bool)) 1 2 1 / 2 <
        decayThreshold (wrongCount (Fintype.card (Fin 1)) (Fintype.card Bool)) 1 2 1 := by
  have threshold_pos := decayThreshold_pos (one_le_wrongCount (Fin 1) Bool) zero_le_one two_pos
    one_pos
  exact ⟨half_pos threshold_pos, half_lt_self threshold_pos⟩

example := lossFloor_le_ceLoss (count := 1) (slack := 1) (label := fun _ => true) zero_le_one
  frobeniusSq_signProbe_le (X := 0) (by
    rw [nuclearNorm_zero, div_one]
    exact Real.log_nonneg (by norm_num))

example : ∃ U V : Matrix (Fin 1) (Fin 1) ℂ,
    Real.log (2 * wrongCount (Fintype.card (Fin 1)) (Fintype.card Bool)) / 1 <
      nuclearNorm (U * Vᴴ) ∧
    2 - 1 ≤ margin signProbe (fun _ => true) ((nuclearNorm (U * Vᴴ))⁻¹ • (U * Vᴴ)) := by
  obtain ⟨decay_pos, decay_lt⟩ := half_decayThreshold_signProbe
  obtain ⟨U, V, trained⟩ := exists_isDecayedMin_signProbe decay_pos
  exact ⟨U, V, div_slack_lt_nuclearNorm_of_isDecayedMin zero_le_one frobeniusSq_signProbe_le
      nuclearNorm_one_fin_one.le two_pos le_gap_signProbe_one one_pos decay_pos decay_lt trained,
    (sub_slack_le_margin_of_isDecayedMin zero_le_one frobeniusSq_signProbe_le
      nuclearNorm_one_fin_one.le le_gap_signProbe_one one_pos one_le_two decay_pos decay_lt
      trained).2⟩

end Transformer.Grokking.FlatSpectrum.DivisionSum
