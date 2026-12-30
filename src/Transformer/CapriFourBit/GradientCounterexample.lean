module

public import Transformer.MosaicNVFP4.Section4_Gradients
public import Mathlib.Analysis.Calculus.Gradient.Basic
public import Mathlib.Analysis.Calculus.Deriv.Comp
public import Mathlib.Analysis.Calculus.Deriv.Mul
public import Mathlib.Analysis.Calculus.Deriv.Pow
public import Mathlib.Analysis.InnerProductSpace.PiL2

/-!
# Full gradient bias on one Four Over Six projection

Field Notes, *Capri Four-Bit Training*, “Can perfect backward coins recover
the full gradient?” This is a counterexample to extending the local claim.
A single example selects the second of 128 trainable weights. The model has
one scalar output and loss output²/2. The forward cast is the Four Over Six
rule of Quartet II (arXiv:2601.22813v2, §4.2) with Capri's tensor scale.
Neither candidate encounters a midpoint. The backward contraction over the
batch uses one example padded to 128 and two independent ideal coin cubes.
-/

@[expose] public section

namespace Transformer.CapriFourBit

open MeasureTheory MosaicNVFP4 Quartet

/-- One trainable column with eight consecutive groups of sixteen weights. -/
abbrev WeightColumn := EuclideanSpace ℝ (Fin (2^3) × Fin 16)

/-- A family with fixed ratio between the peak and the selected weight. -/
noncomputable def exampleWeights (scale : ℝ) : WeightColumn :=
  WithLp.toLp 2 (Function.uncurry (twoSupport 3 (6 * scale) (9 * scale / 2)))

/-- Forward dot with the second coordinate vector, casting both inputs. -/
noncomputable def decodedOutput (weights : WeightColumn) : ℝ :=
  ∑ group, ∑ lane, fourSix (edenUnitOne 3) group lane *
    fourSix (fun row column => weights (row, column)) group lane

/-- Both candidate scales saturate or land at 448. The second entry rounds
from 4.5 to 4 in units of the resulting decode scale (Quartet II, §4.2). -/
theorem decodedOutput_exampleWeights {scale : ℝ} (positive : 0 < scale) :
    decodedOutput (exampleWeights scale) = 4 * scale := by
  let weights := twoSupport 3 (6 * scale) (9 * scale / 2)
  have upper : absMax weights ≤ 6 * scale := by
    apply Finset.sup'_le
    intro position _
    change |weights position.1 position.2| ≤ _
    unfold weights twoSupport
    split_ifs <;> rw [abs_le] <;> constructor <;> linarith
  have lower : 6 * scale ≤ groupAbsMax weights 0 := by
    simpa [weights, twoSupport, abs_of_pos positive] using abs_le_groupAbsMax weights 0 0
  have groupPeak := le_antisymm ((groupAbsMax_le_absMax weights 0).trans upper) lower
  have tensorPeak := le_antisymm upper (lower.trans (groupAbsMax_le_absMax weights 0))
  have saturation : rtn fp8 672 = 448 := by
    apply rtn_of_forall_le
    · exact ⟨by norm_num, 14, 5, by norm_num⟩
    · intro value member
      exact (le_abs_self value).trans member.1
    · norm_num
  have second : weights 0 1 = 9 * scale / 2 := by simp [weights, twoSupport]
  have cast : fourSix weights 0 1 = 4 * scale := by
    simp only [fourSix, tensorPeak, groupPeak]
    have four : 6 * scale / (4 * (6 * scale / 2688)) = 672 := by field_simp; ring
    have six : 6 * scale / (6 * (6 * scale / 2688)) = 448 := by field_simp; ring
    have decode : 6 * scale / 2688 * 448 = scale := by ring
    have ratio : 9 * scale / 2 / scale = 9 / 2 := by field_simp
    split <;> simp only [candidate, second, four, six, saturation, rtn_fp8_448, decode, ratio,
      rtn_fp4_four (by norm_num : (4 : ℝ) < 9 / 2) (by norm_num)] <;> ring
  rw [decodedOutput, fourSix_binary _ unit_binary]
  change ∑ group, ∑ lane, edenUnitOne 3 group lane * fourSix weights group lane = _
  rw [Finset.sum_eq_single 0 (fun group _ different => by
    simp [edenUnitOne, twoSupport, different]) (by simp),
    Finset.sum_eq_single 1 (fun lane _ different => by
      simp [edenUnitOne, twoSupport, different]) (by simp)]
  simpa [edenUnitOne, twoSupport] using cast

example : decodedOutput (exampleWeights 1) = 4 := by
  simpa using decodedOutput_exampleWeights (by norm_num : (0 : ℝ) < 1)

/-- The real-valued reference loss on the very same input. -/
noncomputable def projectionLoss (weights : WeightColumn) : ℝ := weights (0, 1) ^ 2 / 2

/-- The derivative of the loss at an output, before either backward product. -/
theorem halfSquare_derivative (output : ℝ) :
    HasDerivAt (fun value : ℝ => value ^ 2 / 2) output output := by
  convert ((hasDerivAt_id' output).pow 2).div_const 2 using 1
  ring

/-- All 128 partials of the reference loss, via the Fréchet derivative. -/
theorem projectionLoss_gradient (weights : WeightColumn) :
    gradient projectionLoss weights = EuclideanSpace.single (0, 1) (weights (0, 1)) := by
  apply HasGradientAt.gradient
  rw [hasGradientAt_iff_hasFDerivAt]
  let select : WeightColumn →L[ℝ] ℝ := EuclideanSpace.proj (0, 1)
  have derivative := (halfSquare_derivative (select weights)).comp_hasFDerivAt weights
    select.hasFDerivAt
  have dual : InnerProductSpace.toDual ℝ WeightColumn
      (EuclideanSpace.single (0, 1) (weights (0, 1))) = (select weights) • select := by
    ext direction
    simp [InnerProductSpace.toDual_apply_apply, EuclideanSpace.inner_single_left, select]
  rw [dual]
  exact derivative

/-- One scalar in the first batch slot, with 127 padding zeros. -/
noncomputable def paddedExample (value : ℝ) : Tile :=
  fun group lane => if group = 0 ∧ lane = 0 then value else 0

/-- Coordinatewise expectation of Capri Wgrad. Its two rows are a raw
activation coordinate across the batch and the derivative at the decoded
output across that batch. All shared Hadamard signs may be fixed. -/
noncomputable def meanWeightGradient (weights : WeightColumn)
    (signs : Fin (2^3) → Fin 16 → Bool) : WeightColumn :=
  WithLp.toLp 2 fun position =>
    let activation := paddedExample (edenUnitOne 3 position.1 position.2)
    let incoming := paddedExample (deriv (fun value : ℝ => value ^ 2 / 2) (decodedOutput weights))
    ∫ left in srCoinCube 3, ∫ right in srCoinCube 3,
      ∑ group, ∑ lane, repairedOperand (rht 3 signs activation) left group lane *
        repairedOperand (rht 3 signs incoming) right group lane

/-- On this one-example batch the ideal backward mean selects exactly the
decoded output, for every shared rotation. -/
theorem meanWeightGradient_eq (weights : WeightColumn) (signs : Fin (2^3) → Fin 16 → Bool) :
    meanWeightGradient weights signs = EuclideanSpace.single (0, 1) (decodedOutput weights) := by
  ext ⟨group, lane⟩
  simp only [meanWeightGradient, PiLp.toLp_apply, (halfSquare_derivative _).deriv,
    repaired_dot_mean]
  rw [Finset.sum_eq_single 0 (fun row _ different => by
    simp [paddedExample, different]) (by simp),
    Finset.sum_eq_single 0 (fun column _ different => by
      simp [paddedExample, different]) (by simp)]
  simp [paddedExample, edenUnitOne, twoSupport, EuclideanSpace.single]
  omega

/-- Field Notes, “Can perfect backward coins recover the full gradient?”
The Euclidean bias equals half the scale. Positive scales are unrestricted
in this real-arithmetic model, even with the example and loss fixed. -/
theorem fullGradient_bias {scale : ℝ} (positive : 0 < scale)
    (signs : Fin (2^3) → Fin 16 → Bool) :
    ‖meanWeightGradient (exampleWeights scale) signs -
      gradient projectionLoss (exampleWeights scale)‖ = scale / 2 := by
  have selected : exampleWeights scale (0, 1) = 9 * scale / 2 := by
    simp [exampleWeights, twoSupport]
  rw [meanWeightGradient_eq, decodedOutput_exampleWeights positive, projectionLoss_gradient,
    selected, EuclideanSpace.single, EuclideanSpace.single, ← PiLp.single_sub, PiLp.norm_single,
    Real.norm_eq_abs, abs_of_neg (by linarith)]
  ring

example (signs : Fin (2^3) → Fin 16 → Bool) :
    ‖meanWeightGradient (exampleWeights 1) signs -
      gradient projectionLoss (exampleWeights 1)‖ = 1 / 2 :=
  fullGradient_bias (by norm_num) signs

end Transformer.CapriFourBit
