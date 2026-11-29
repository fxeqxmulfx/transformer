module

public import Transformer.Rotate90.CapriMini.CertifiedForward
public import Transformer.Rotate90.CapriMini.BlockAdjoint

/-!
# Outward RMSNorm and ReLU cotangents

The mask-92 backward kernel reuses the normalized activations and
the reciprocal RMS from the forward pass. The split RMS tangent
combines the diagonal before rounding. The gate uses the same zero
derivative at the kink as the exact training recurrence.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMini.Paired

open Landscape.Neural

variable {pairs : ℕ+} {bits : ℕ}

/-- Cached values used by a normalization and its backward pass. -/
structure NormFrame (pairs : ℕ+) (bits : ℕ) where
  value : BoundVector pairs bits
  inverse : DyadicBounds bits

def NormFrame.Encloses (F : NormFrame pairs bits) (x : Channel pairs → ℝ) : Prop :=
  (∀ i, (F.value.get i).Holds (rmsNorm epsilon x i)) ∧
    F.inverse.Holds (Real.sqrt (epsilon + meanSquare x))⁻¹

def normFrame (X : BoundVector pairs bits) : Option (NormFrame pairs bits) :=
  let r := (normRadicand X).sqrt
  if 0 < r.lo then
    let inverse := r.recip
    some ⟨BoundVector.ofFn fun i => (X.get i).mul inverse, inverse⟩
  else none

theorem normFrame_sound {X : BoundVector pairs bits} {F : NormFrame pairs bits}
    {x : Channel pairs → ℝ} (hx : ∀ i, (X.get i).Holds (x i)) (h : normFrame X = some F) :
    F.Encloses x := by
  unfold normFrame at h
  by_cases hp : 0 < (normRadicand X).sqrt.lo
  · simp only [ite_eq_left hp, Option.some.injEq] at h
    subst F
    have hr := rmsNorm_radicand_pos (show 0 < epsilon by norm_num [epsilon]) x
    have hi := DyadicBounds.recip_sound
      (DyadicBounds.sqrt_sound (normRadicand_sound hx) hr.le) hp
    refine ⟨fun i => ?_, hi⟩
    simp only [BoundVector.get_ofFn, rmsNorm, div_eq_mul_inv]
    exact DyadicBounds.mul_sound (hx i) hi
  · rw [ite_eq_right hp] at h
    cases h

/-- Evaluate the adjoint with the diagonal and remaining channels
bounded independently. -/
def normFrameAdjoint (F : NormFrame pairs bits) (G : BoundVector pairs bits) :
    BoundVector pairs bits :=
  let count := Fintype.card (Channel pairs)
  let products := BoundVector.ofFn fun i => (F.value.get i).mul (G.get i)
  BoundVector.ofFn fun i =>
    let y := F.value.get i
    let diag := (DyadicBounds.exact 1 bits).add ((y.mul y).divNat count).neg
    let rest := DyadicBounds.sumOn (Finset.univ.erase i) products.get
    let off := (y.divNat count).mul rest
    ((diag.mul (G.get i)).add off.neg).mul F.inverse

theorem normFrameAdjoint_sound {F : NormFrame pairs bits} {G : BoundVector pairs bits}
    {x u : Channel pairs → ℝ} (hx : F.Encloses x) (hu : ∀ i, (G.get i).Holds (u i)) (i : Channel pairs) :
    ((normFrameAdjoint F G).get i).Holds (rmsTangent x u i) := by
  let n := Fintype.card (Channel pairs)
  have hn : 0 < n := by dsimp only [n]; positivity
  let y := rmsNorm epsilon x
  have hOne : (DyadicBounds.exact 1 bits).Holds (1 : ℝ) := by
    simpa only [Int.cast_one] using DyadicBounds.exact_sound 1 bits
  have hh := hx.1 i
  have hDiag := DyadicBounds.add_sound hOne
    (DyadicBounds.neg_sound (DyadicBounds.divNat_sound (DyadicBounds.mul_sound hh hh) hn))
  let products := BoundVector.ofFn fun j => (F.value.get j).mul (G.get j)
  have hRest : (DyadicBounds.sumOn (Finset.univ.erase i) products.get).Holds
      (∑ j ∈ Finset.univ.erase i, y j * u j) :=
    DyadicBounds.sumOn_sound fun j _ => by
      rw [show products.get j = (F.value.get j).mul (G.get j) from BoundVector.get_ofFn _ _]
      exact DyadicBounds.mul_sound (hx.1 j) (hu j)
  have hOff := DyadicBounds.mul_sound (DyadicBounds.divNat_sound hh hn) hRest
  rw [rmsTangent_split x u i, normFrameAdjoint, BoundVector.get_ofFn,
    div_eq_mul_inv, sub_eq_add_neg, sub_eq_add_neg 1, pow_two]
  exact DyadicBounds.mul_sound
    (DyadicBounds.add_sound (DyadicBounds.mul_sound hDiag (hu i)) (DyadicBounds.neg_sound hOff)) hx.2

/-- For an ambiguous gate, take the hull of zero and the incoming
cotangent interval. -/
def reluAdjointBounds (Y G : DyadicBounds bits) : DyadicBounds bits :=
  if 0 < Y.lo then G else if Y.hi ≤ 0 then .exact 0 bits
  else ⟨min G.lo 0, max G.hi 0⟩

theorem reluAdjointBounds_sound {Y G : DyadicBounds bits} {y g : ℝ}
    (hy : Y.Holds y) (hg : G.Holds g) :
    (reluAdjointBounds Y G).Holds (reluTangent y g) := by
  have hs := DyadicBounds.scaleAt_pos bits
  unfold reluAdjointBounds
  by_cases hp : 0 < Y.lo
  · rw [ite_eq_left hp, reluTangent, ite_eq_left]
    · exact hg
    · have H : (0 : ℝ) < (Y.lo : ℝ) := by exact_mod_cast hp
      exact pos_of_mul_pos_right (H.trans_le hy.1) hs.le
  · rw [ite_eq_right hp]
    by_cases hn : Y.hi ≤ 0
    · have H : (Y.hi : ℝ) ≤ 0 := by exact_mod_cast hn
      have hneg : ¬0 < y := fun h => (not_lt_of_ge (hy.2.trans H)) (mul_pos hs h)
      rw [ite_eq_left hn, reluTangent, ite_eq_right hneg]
      simpa only [Int.cast_zero] using DyadicBounds.exact_sound 0 bits
    · rw [ite_eq_right hn, reluTangent]
      have loG : ((min G.lo 0 : ℤ) : ℝ) ≤ G.lo := by exact_mod_cast min_le_left G.lo 0
      have hiG : (G.hi : ℝ) ≤ (max G.hi 0 : ℤ) := by exact_mod_cast le_max_left G.hi 0
      have lo0 : ((min G.lo 0 : ℤ) : ℝ) ≤ 0 := by exact_mod_cast min_le_right G.lo 0
      have hi0 : (0 : ℝ) ≤ (max G.hi 0 : ℤ) := by exact_mod_cast le_max_right G.hi 0
      split
      · exact ⟨loG.trans hg.1, hg.2.trans hiG⟩
      · unfold DyadicBounds.Holds
        simpa only [mul_zero] using And.intro lo0 hi0

example : (reluAdjointBounds (.exact (-1) 40) (.exact 3)).Holds (reluTangent (-1) 3) :=
  reluAdjointBounds_sound (by simpa using DyadicBounds.exact_sound (-1))
    (by simpa using DyadicBounds.exact_sound 3)

end Transformer.Rotate90.CapriMini.Paired
