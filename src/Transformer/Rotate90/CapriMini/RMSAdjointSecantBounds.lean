module

public import Transformer.Rotate90.CapriMini.ForwardSecantBounds
public import Transformer.Rotate90.CapriMini.RMSAdjointBounds
public import Transformer.Rotate90.CapriMini.RMSAdjointSecant

/-! # Signed outward changes of RMSNorm cotangents -/

@[expose] public section

namespace Transformer.Rotate90.CapriMini.Paired

open Landscape.Neural Matrix

variable {pairs : ℕ+} {bits : ℕ}

def diagonalMinusOuterBounds (D : DyadicBounds bits) (Y U : BoundVector pairs bits) :
    BlockCoefficientColumns pairs bits :=
  BlockCoefficientColumns.ofFn fun i j =>
    (if i = j then D else .exact 0 bits).add ((Y.get i).mul (U.get j)).neg

theorem diagonalMinusOuterBounds_sound {D : DyadicBounds bits} {Y U : BoundVector pairs bits}
    {d : ℝ} {y u : Channel pairs → ℝ} (hD : D.Holds d) (hY : Y.Encloses y) (hU : U.Encloses u) :
    (diagonalMinusOuterBounds D Y U).Encloses (diagonalMinusOuter d y u) := by
  intro i j
  simp only [diagonalMinusOuterBounds, BlockCoefficientColumns.get_ofFn, diagonalMinusOuter, sub_eq_add_neg]
  apply DyadicBounds.add_sound _ (DyadicBounds.neg_sound (DyadicBounds.mul_sound (hY i) (hU j)))
  by_cases hij : i = j
  · simpa only [hij, ite_true] using hD
  · simpa only [hij, ite_false, Int.cast_zero] using DyadicBounds.exact_sound 0 bits

def rmsAdjointProjectionBounds (F : NormFrame pairs bits) : BlockCoefficientColumns pairs bits :=
  let n := Fintype.card (Channel pairs)
  diagonalMinusOuterBounds (.exact 1 bits) F.value
    (BoundVector.ofFn fun j => (F.value.get j).divNat n)

theorem rmsAdjointProjectionBounds_sound {F : NormFrame pairs bits} {x : Channel pairs → ℝ}
    (hF : F.Encloses x) : (rmsAdjointProjectionBounds F).Encloses (rmsAdjointProjection x) := by
  apply diagonalMinusOuterBounds_sound
  · simpa only [Int.cast_one] using DyadicBounds.exact_sound 1 bits
  · exact hF.1
  · intro j
    rw [BoundVector.get_ofFn]
    exact DyadicBounds.divNat_sound (hF.1 j) (by positivity)

def rmsAdjointActivationBounds (F F₀ : NormFrame pairs bits) (U₀ : BoundVector pairs bits) :
    BlockCoefficientColumns pairs bits :=
  let n := Fintype.card (Channel pairs)
  let mean := (DyadicBounds.dotBounds F₀.value.get U₀.get).divNat n
  diagonalMinusOuterBounds mean.neg F.value (BoundVector.ofFn fun j => (U₀.get j).divNat n)

theorem rmsAdjointActivationBounds_sound {F F₀ : NormFrame pairs bits} {U₀ : BoundVector pairs bits}
    {x c u : Channel pairs → ℝ} (hF : F.Encloses x) (hF₀ : F₀.Encloses c) (hU₀ : U₀.Encloses u) :
    (rmsAdjointActivationBounds F F₀ U₀).Encloses
      (diagonalMinusOuter (-((∑ j, rmsNorm epsilon c j * u j) / Fintype.card (Channel pairs)))
        (rmsNorm epsilon x) (fun j => u j / Fintype.card (Channel pairs))) := by
  have hn : 0 < Fintype.card (Channel pairs) := by positivity
  apply diagonalMinusOuterBounds_sound
  · exact DyadicBounds.neg_sound (DyadicBounds.divNat_sound (DyadicBounds.dotBounds_sound hF₀.1 hU₀) hn)
  · exact hF.1
  · intro j
    rw [BoundVector.get_ofFn]
    exact DyadicBounds.divNat_sound (hU₀ j) hn

def subtractOuterBounds (M : BlockCoefficientColumns pairs bits) (U V : BoundVector pairs bits) :
    BlockCoefficientColumns pairs bits :=
  BlockCoefficientColumns.ofFn fun i j => (M.get i j).add ((U.get i).mul (V.get j)).neg

theorem subtractOuterBounds_sound {M : BlockCoefficientColumns pairs bits} {U V : BoundVector pairs bits}
    {m : Matrix (Channel pairs) (Channel pairs) ℝ} {u v : Channel pairs → ℝ}
    (hM : M.Encloses m) (hU : U.Encloses u) (hV : V.Encloses v) :
    (subtractOuterBounds M U V).Encloses (m - Matrix.of fun i j => u i * v j) := by
  intro i j
  simp only [subtractOuterBounds, BlockCoefficientColumns.get_ofFn, Matrix.sub_apply, Matrix.of_apply, sub_eq_add_neg]
  exact DyadicBounds.add_sound (hM i j) (DyadicBounds.neg_sound (DyadicBounds.mul_sound (hU i) (hV j)))

end Transformer.Rotate90.CapriMini.Paired
