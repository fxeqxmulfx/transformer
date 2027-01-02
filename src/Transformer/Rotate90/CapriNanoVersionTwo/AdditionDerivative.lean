module

public import Mathlib.Analysis.Calculus.Deriv.Add
public import Mathlib.Analysis.Calculus.Deriv.Comp
public import Mathlib.Analysis.Calculus.Deriv.Inv
public import Mathlib.Analysis.Calculus.Deriv.Mul
public import Mathlib.Analysis.Calculus.Deriv.Pow
public import Mathlib.Analysis.Calculus.Deriv.Prod
public import Transformer.Rotate90.CapriNanoVersionTwo.AdditionObjective

/-!
# Directional derivative of the raw addition loss

Source `experiments/capri_nano/gradient_average.md`, §1. The direction
derivative is computed along an arbitrary real affine line. A comparison
of derivatives then identifies the inner product with the actual
Euclidean gradient of the full mean training loss.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNanoVersionTwo

variable {Channel : Type*} [Fintype Channel]

/-- Gradient average note, (1). This is the velocity of a positively
normalized vector when the raw weight moves with constant velocity. -/
noncomputable def groupVelocity (offset : ℝ) (weight motion : Channel → ℝ)
    (index : Channel) : ℝ :=
  (motion index - groupDirection offset weight index *
    ∑ channel, groupDirection offset weight channel * motion channel) / groupRadius offset weight

/-- Gradient average note, (1). Differentiating the positive square
root accounts for the subtraction of the radial component. -/
theorem groupDirectionDerivative {offset : ℝ} (positive : 0 < offset)
    (weight motion : Channel → ℝ) (index : Channel) :
    HasDerivAt (fun time : ℝ =>
      groupDirection offset (fun channel => weight channel + time * motion channel) index)
      (groupVelocity offset weight motion index) 0 := by
  have coordinate : ∀ channel, HasDerivAt
      (fun time : ℝ => weight channel + time * motion channel) (motion channel) 0 := by
    intro channel
    simpa only [one_mul] using
      ((hasDerivAt_id' (0 : ℝ)).mul_const (motion channel)).const_add (weight channel)
  have square : HasDerivAt
      (fun time : ℝ => offset + ∑ channel, (weight channel + time * motion channel) ^ 2)
      (∑ channel, 2 * weight channel * motion channel) 0 := by
    apply HasDerivAt.const_add
    apply HasDerivAt.fun_sum
    intro channel _
    simpa only [zero_mul, add_zero, Nat.cast_ofNat, show (2 : ℕ) - 1 = 1 by rfl, pow_one] using
      (coordinate channel).fun_pow 2
  have inside : 0 < offset + ∑ channel, weight channel ^ 2 :=
    add_pos_of_pos_of_nonneg positive (Finset.sum_nonneg fun _ _ => sq_nonneg _)
  have radius : 0 < groupRadius offset weight := Real.sqrt_pos.mpr inside
  have root := square.sqrt (by simpa only [zero_mul, add_zero] using inside.ne')
  have quotient := (coordinate index).fun_div root
    (by simpa only [zero_mul, add_zero, groupRadius] using radius.ne')
  simp only [zero_mul, add_zero] at quotient
  have scaled : (∑ channel, 2 * weight channel * motion channel) =
      2 * ∑ channel, weight channel * motion channel := by
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro channel _
    ring
  have projection : (∑ channel, groupDirection offset weight channel * motion channel) =
      (∑ channel, weight channel * motion channel) / groupRadius offset weight := by
    simp only [groupDirection, Finset.sum_div, mul_div_right_comm]
  rw [scaled] at quotient
  unfold groupVelocity
  rw [projection]
  change HasDerivAt _
    ((motion index - weight index / groupRadius offset weight *
      ((∑ channel, weight channel * motion channel) / groupRadius offset weight)) /
      groupRadius offset weight) 0
  unfold groupDirection
  unfold groupRadius at radius ⊢
  convert quotient using 1
  field_simp

example : HasDerivAt
    (fun time : ℝ => groupDirection 1 (fun _ : Fin 2 => 2 + time * 3) 0)
    (groupVelocity 1 (fun _ : Fin 2 => 2) (fun _ => 3) 0) 0 :=
  groupDirectionDerivative zero_lt_one _ _ _

/-- Extract a parameter group in the same order used by the normalized objective. -/
noncomputable def additionGroupRow (weight : AdditionWeights)
    (group : AdditionGroup) (channel : AdditionChannel) : ℝ :=
  weight (group, channel)

/-- Gradient average note, §1. Both group types have a strictly positive offset. -/
theorem additionOffsetPositive (group : AdditionGroup) : 0 < additionOffset group := by
  cases group <;> norm_num [additionOffset]

/-- Gradient average note, §1. Smoothness here concerns the map from
raw Euclidean coordinates into the normalized product. -/
theorem additionNormalizationSmooth :
    ContDiff ℝ 2 (effectiveWeights (Channel := AdditionChannel) additionOffset) := by
  apply contDiff_pi.mpr
  intro group
  have coordinate : ∀ channel, ContDiff ℝ 2
      (fun weight : AdditionWeights => weight (group, channel)) := fun channel =>
    (PiLp.proj 2 (𝕜 := ℝ) (fun _ : AdditionGroup × AdditionChannel => ℝ)
      (group, channel)).contDiff
  let square := fun weight : AdditionWeights =>
    additionOffset group + ∑ index : AdditionChannel, weight (group, index) ^ 2
  have smooth : ContDiff ℝ 2 square := by
    unfold square
    refine contDiff_const.add (ContDiff.sum ?_)
    intro index _
    exact (coordinate index).pow 2
  have positive : ∀ weight, 0 < square weight :=
    fun _ => add_pos_of_pos_of_nonneg (additionOffsetPositive group)
      (Finset.sum_nonneg fun _ _ => sq_nonneg _)
  apply contDiff_pi.mpr
  intro channel
  exact (coordinate channel).fun_div (smooth.sqrt (fun weight => (positive weight).ne'))
    (fun weight => (Real.sqrt_pos.mpr (positive weight)).ne')

/-- Gradient average note, (2). Every occurrence of the tied table in
the network is included in the derivative of the effective mean. -/
theorem additionGradientAction (training : AdditionTraining) (weight motion : AdditionWeights) :
    inner ℝ (gradient (additionLoss training) weight) motion =
      fderiv ℝ (additionMeanLoss training) (effectiveWeights additionOffset weight)
        (fun group => groupVelocity (additionOffset group) (additionGroupRow weight group)
          (additionGroupRow motion group)) := by
  let line := fun time : ℝ => weight + time • motion
  have velocity : HasDerivAt line motion 0 := by
    simpa only [one_smul] using ((hasDerivAt_id' (0 : ℝ)).smul_const motion).const_add weight
  have normalized : HasDerivAt (effectiveWeights additionOffset ∘ line)
      (fun group => groupVelocity (additionOffset group) (additionGroupRow weight group)
        (additionGroupRow motion group)) 0 := by
    apply hasDerivAt_pi.mpr
    intro group
    apply hasDerivAt_pi.mpr
    intro index
    exact groupDirectionDerivative (additionOffsetPositive group)
      (additionGroupRow weight group) (additionGroupRow motion group) index
  have effective := (additionMeanLossSmooth training).differentiable two_ne_zero
  have raw := ((additionMeanLossSmooth training).comp additionNormalizationSmooth).differentiable
    two_ne_zero
  have first := (raw (line 0)).hasGradientAt.hasFDerivAt.comp_hasDerivAt 0 velocity
  have second := (effective ((effectiveWeights additionOffset ∘ line) 0)).hasFDerivAt.comp_hasDerivAt
    0 normalized
  have identity := first.unique second
  simpa only [line, zero_smul, add_zero, Function.comp_apply,
    InnerProductSpace.toDual_apply_apply, additionLoss] using identity

end Transformer.Rotate90.CapriNanoVersionTwo
