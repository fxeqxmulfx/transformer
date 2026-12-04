module

public import Transformer.Rotate90.CapriMicro.DivisionNuclearSlope
public import Transformer.Grokking.FlatSpectrum.Training.Scope.CompletionSlopeBounds

/-!
# Spectral slope errors in an approximate weight direction

Source: `review/flat_spectrum.md`, *Finite histories for exact right slopes*.
The entrywise feature error gives a nuclear bound by adding column
lengths. This controls the slopes of the two exact spectral scores.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset Set Grokking.FlatSpectrum Grokking.FlatSpectrum.Training.Scope

/-- The exact spectral right slope at the supplied direction. -/
noncomputable def divisionSpectralSlope (χ : MulChar (ZMod 97) ℂ)
    (observed : Finset (Token × Fin 96)) (k : Fin 2) (w u : Weights 8 16 4) : ℝ :=
  let X := divisionFeature χ w
  let U := Matrix.of (divisionPhaseRightTangent χ w u)
  if k = 0 then observedErrorSlope observed (divisionTargetFeature χ) X U
  else nuclearExcessSlope (↑observed) X U

/-- The allowed increase in a spectral slope under a coordinatewise
error bound on the weight direction. -/
noncomputable def divisionSpectralSlopeError (χ : MulChar (ZMod 97) ℂ)
    (observed : Finset (Token × Fin 96)) (k : Fin 2) (w e : Weights 8 16 4) : ℝ :=
  let X := divisionFeature χ w
  let K := divisionTargetFeature χ
  let r := columnLengthSum (divisionPhaseTangentError χ w e)
  if k = 0 then 2 * r * ∑ cell ∈ observed, ‖(X - K) cell.1 cell.2‖ else 2 * r

/-- The spectral score derivatives are valid on a native curve,
including at rank changes and activation ties. -/
theorem hasDerivWithinAt_divisionSpectralSlope {I : Type*} (χ : MulChar (ZMod 97) ℂ)
    (observed : Finset (Token × Fin 96)) (radius : ℝ) (comparison : I → Weights 8 16 4 → ℝ)
    (k : Fin 2) {path : ℝ → Weights 8 16 4} {u : Weights 8 16 4}
    (hp : ∀ j, HasDerivWithinAt (fun t => path t j) (u j) (Ioi 0) 0) :
    HasDerivWithinAt (fun t => divisionLimitViolation χ observed radius comparison (.inl k.castSucc) (path t))
      (divisionSpectralSlope χ observed k (path 0) u) (Ioi 0) 0 := by
  have ht a b := hasDerivWithinAt_divisionFeature_right χ hp a b
  fin_cases k
  · exact (hasDerivWithinAt_observedSquaredError observed (divisionTargetFeature χ) ht).sub_const 1
  · exact (hasDerivWithinAt_nuclearExcess_with_slope (↑observed) ht).sub_const 1

/-- A coordinatewise direction error gives a one-sided error bound on
each exact spectral slope. -/
theorem divisionSpectralSlope_sub_le (χ : MulChar (ZMod 97) ℂ)
    (observed : Finset (Token × Fin 96)) (k : Fin 2) (w u v e : Weights 8 16 4)
    (h : ∀ i, |u i - v i| ≤ e i) :
    divisionSpectralSlope χ observed k w u - divisionSpectralSlope χ observed k w v ≤
      divisionSpectralSlopeError χ observed k w e := by
  let U := Matrix.of (divisionPhaseRightTangent χ w u)
  let V := Matrix.of (divisionPhaseRightTangent χ w v)
  let X := divisionFeature χ w
  let K := divisionTargetFeature χ
  have hN := nuclearNorm_le_columnLengthSum (U - V) (divisionPhaseTangentError χ w e)
    (fun a b => norm_divisionPhaseRightTangent_sub_le χ w u v e h a b)
  fin_cases k
  · change observedErrorSlope observed K X U - observedErrorSlope observed K X V ≤
      2 * columnLengthSum (divisionPhaseTangentError χ w e) * ∑ cell ∈ observed, ‖(X - K) cell.1 cell.2‖
    exact (observedErrorSlope_sub_le observed K X U V).trans
      (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hN (by norm_num))
        (sum_nonneg fun _ _ => norm_nonneg _))
  · change nuclearExcessSlope (↑observed) X U - nuclearExcessSlope (↑observed) X V ≤
      2 * columnLengthSum (divisionPhaseTangentError χ w e)
    exact (abs_le.mp (abs_nuclearExcessSlope_sub_le (↑observed) X U V)).2.trans
      (mul_le_mul_of_nonneg_left hN (by norm_num))

example (χ : MulChar (ZMod 97) ℂ) (w : Weights 8 16 4) :=
  divisionSpectralSlope_sub_le χ univ 1 w w w (fun _ => 0)
    (fun _ => by simp only [sub_self, abs_zero, le_rfl])

end Transformer.Rotate90.CapriMicro
