module

public import Mathlib.Analysis.SpecialFunctions.Log.Deriv
public import Transformer.Grokking.FlatSpectrum.Kernels

/-!
# Cross-entropy along an additive cosine

Source: `experiments/capri_nano/additive_spectrum.md`, "Does cross-entropy
favor every cosine?" Index one row by the offset from its correct sum.
Adding an answer-centered cosine subtracts its gap from the relative logits.
The result holds pointwise, hence independently of the training split.

Every nonzero frequency gives a strict descent direction in logit space.
For strict classification by one mode we also need nonzero offsets to
remain nonzero after multiplication by the frequency, as for modulus 97.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNanoVersionTwo

variable {size : ℕ} [NeZero size]

/-- The difference between the cosine at zero and at a rival offset. -/
noncomputable def cosineGap (frequency offset : ZMod size) : ℝ :=
  1 - (ZMod.stdAddChar (frequency * offset)).re

/-- "One character already separates the sums" in the additive spectrum note.
Each gap is nonnegative, even for a composite modulus. -/
theorem cosineGapNonnegative (frequency offset : ZMod size) :
    0 ≤ cosineGap frequency offset := by
  have unit : ‖ZMod.stdAddChar (frequency * offset)‖ = 1 := by
    rw [ZMod.stdAddChar_apply, Circle.norm_coe]
  exact sub_nonneg.mpr (le_trans (Complex.re_le_norm _) unit.le)

example := cosineGapNonnegative (1 : ZMod 97) 32

/-- Strict separation from the additive spectrum note whenever the rival
and correct class give distinct phases. -/
theorem cosineGapPositive {frequency offset : ZMod size}
    (distinct : frequency * offset ≠ 0) : 0 < cosineGap frequency offset := by
  apply lt_of_le_of_ne (cosineGapNonnegative frequency offset)
  intro equality
  let value := ZMod.stdAddChar (frequency * offset)
  have realPart : value.re = 1 := (sub_eq_zero.mp equality.symm).symm
  have unit : ‖value‖ = 1 := by
    unfold value
    rw [ZMod.stdAddChar_apply, Circle.norm_coe]
  have imaginaryPart : value.im = 0 := by
    have identity := Complex.normSq_eq_norm_sq value
    rw [Complex.normSq_apply, realPart, unit] at identity
    apply sq_eq_zero_iff.mp
    linarith only [identity]
  have equal : value = 1 := Complex.ext
    (realPart.trans Complex.one_re.symm) (imaginaryPart.trans Complex.one_im.symm)
  exact distinct (ZMod.injective_stdAddChar (equal.trans (AddChar.map_zero_eq_one _).symm))

example : 0 < cosineGap (32 : ZMod 97) 19 :=
  cosineGapPositive (by decide)

/-- Weighted sum of gaps. With softmax weights this is minus the loss
derivative along the answer-centered cosine. -/
noncomputable def cosineForce (weight : ZMod size → ℝ) (frequency : ZMod size) : ℝ :=
  ∑ offset, weight offset * cosineGap frequency offset

/-- "Does cross-entropy favor every cosine?" in the additive spectrum note.
Only the summand at offset one is needed for strict positivity. -/
theorem cosineForcePositive {weight : ZMod size → ℝ} (positive : ∀ offset, 0 < weight offset)
    {frequency : ZMod size} (active : frequency ≠ 0) : 0 < cosineForce weight frequency := by
  apply Finset.sum_pos'
  · exact fun offset _ => mul_nonneg (positive offset).le (cosineGapNonnegative frequency offset)
  · exact ⟨1, Finset.mem_univ _, mul_pos (positive 1)
      (cosineGapPositive (by rw [mul_one]; exact active))⟩

example : 0 < cosineForce (fun _ => 1 / 97) (11 : ZMod 97) :=
  cosineForcePositive (fun _ => by norm_num) (by decide)

/-- Character sum identity from "Does cross-entropy favor every cosine?"
The sum here includes both members of each conjugate pair and frequency
zero, whose force vanishes. -/
theorem cosineForceSum (weight : ZMod size → ℝ) :
    ∑ frequency, cosineForce weight frequency =
      (size : ℝ) * ∑ offset, if offset = 0 then 0 else weight offset := by
  unfold cosineForce
  rw [Finset.sum_comm, Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro offset membership
  rw [← Finset.mul_sum]
  unfold cosineGap
  rw [Finset.sum_sub_distrib, ← Complex.re_sum,
    Transformer.Grokking.FlatSpectrum.sum_stdAddChar_mul,
    Finset.sum_const, Finset.card_univ, ZMod.card, nsmul_eq_mul]
  by_cases correct : offset = 0
  · simp [correct]
  · simp [correct, mul_comm]

example := cosineForceSum (fun offset : ZMod 97 => if offset = 0 then 2 else 1)

/-- Unnormalized probability after subtracting the shifted correct logit.
The correct class has offset zero and weight one. -/
noncomputable def tiltedWeight (score : ZMod size → ℝ) (frequency : ZMod size)
    (amount : ℝ) (offset : ZMod size) : ℝ :=
  Real.exp (score offset - score 0 - amount * cosineGap frequency offset)

/-- One row of cross-entropy after adding the chosen cosine to the logits. -/
noncomputable def tiltedLoss (score : ZMod size → ℝ) (frequency : ZMod size)
    (amount : ℝ) : ℝ :=
  Real.log (∑ offset, tiltedWeight score frequency amount offset)

/-- Derivative calculation in "Does cross-entropy favor every cosine?"
The denominator normalizes the weights in the numerator. -/
theorem tiltedLossDerivative (score : ZMod size → ℝ) (frequency : ZMod size) (amount : ℝ) :
    HasDerivAt (tiltedLoss score frequency)
      (-(cosineForce (tiltedWeight score frequency amount) frequency) /
        ∑ offset, tiltedWeight score frequency amount offset) amount := by
  have positive : 0 < ∑ offset, tiltedWeight score frequency amount offset :=
    Finset.sum_pos (fun _ _ => Real.exp_pos _) Finset.univ_nonempty
  have terms : ∀ offset ∈ Finset.univ, HasDerivAt
      (fun change => tiltedWeight score frequency change offset)
      (-(tiltedWeight score frequency amount offset * cosineGap frequency offset)) amount := by
    intro offset _
    simpa only [tiltedWeight, one_mul, mul_neg] using
      (((hasDerivAt_id' amount).mul_const (cosineGap frequency offset)).const_sub
        (score offset - score 0)).exp
  have derivative := HasDerivAt.fun_sum terms
  rw [Finset.sum_neg_distrib] at derivative
  exact derivative.log positive.ne'

example := tiltedLossDerivative (fun offset : ZMod 97 => if offset = 0 then 2 else 1) 32 0

/-- Strict loss decrease to first order in every nonzero cosine direction,
at every finite amount, as in the additive spectrum note. No assumption
on the logits or their generating weights is needed. -/
theorem tiltedLossSlopeNegative (score : ZMod size → ℝ) {frequency : ZMod size}
    (active : frequency ≠ 0) (amount : ℝ) : deriv (tiltedLoss score frequency) amount < 0 := by
  rw [(tiltedLossDerivative score frequency amount).deriv, neg_div, neg_lt_zero]
  apply div_pos (cosineForcePositive (fun _ => Real.exp_pos _) active)
  exact Finset.sum_pos (fun _ _ => Real.exp_pos _) Finset.univ_nonempty

example : deriv (tiltedLoss (fun _ => 0) (13 : ZMod 97)) 0 < 0 :=
  tiltedLossSlopeNegative _ (by decide) _

end Transformer.Rotate90.CapriNanoVersionTwo
