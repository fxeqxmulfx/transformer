module

public import Transformer.Rotate90.CapriMini.CoefficientMatrixBounds
public import Transformer.Rotate90.CapriMini.ForwardSecant
public import Transformer.Rotate90.CapriMini.SharedNormalizationBounds

/-!
# Outward secant matrices for capri-mini

The RMS and ReLU secants bound finite differences between an actual input
and a reference input over the entire input box.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMini.Paired

open Landscape.Neural Matrix

variable {pairs : ℕ+} {bits : ℕ}

def reluSecantBounds (Y Y₀ : DyadicBounds bits) : DyadicBounds bits :=
  if 0 < Y.lo ∧ 0 < Y₀.lo then .exact 1 bits
  else if Y.hi ≤ 0 ∧ Y₀.hi ≤ 0 then .exact 0 bits
  else ⟨0, DyadicBounds.scaleAt bits⟩

theorem reluSecantBounds_sound {Y Y₀ : DyadicBounds bits} {y y₀ : ℝ}
    (hY : Y.Holds y) (hY₀ : Y₀.Holds y₀) : (reluSecantBounds Y Y₀).Holds (reluSecant y y₀) := by
  have hs := DyadicBounds.scaleAt_pos bits
  have pos {U : DyadicBounds bits} {u : ℝ} (hU : U.Holds u) (h : 0 < U.lo) : 0 < u :=
    pos_of_mul_pos_right ((show (0 : ℝ) < U.lo by exact_mod_cast h).trans_le hU.1) hs.le
  have nonpos {U : DyadicBounds bits} {u : ℝ} (hU : U.Holds u) (h : U.hi ≤ 0) : u ≤ 0 :=
    le_of_not_gt fun hu => (not_lt_of_ge (hU.2.trans (by exact_mod_cast h))) (mul_pos hs hu)
  unfold reluSecantBounds
  split
  · rename_i h
    rw [reluSecant_of_pos (pos hY h.1) (pos hY₀ h.2)]
    simpa only [Int.cast_one] using DyadicBounds.exact_sound 1 bits
  · split
    · rename_i h
      rw [reluSecant_of_nonpos (nonpos hY h.1) (nonpos hY₀ h.2)]
      simpa only [Int.cast_zero] using DyadicBounds.exact_sound 0 bits
    · obtain ⟨hl, hu⟩ := reluSecant_mem y y₀
      exact ⟨by simpa only [Int.cast_zero] using mul_nonneg hs.le hl,
        by simpa only [mul_one] using mul_le_mul_of_nonneg_left hu hs.le⟩

def rmsRootSlopeBounds (X X₀ : BoundVector pairs bits) (F F₀ : NormFrame pairs bits) :
    Option (BoundVector pairs bits) :=
  let roots := F.inverse.recip.add F₀.inverse.recip
  let denominator := (DyadicBounds.exact (Fintype.card (Channel pairs) : ℤ) bits).mul roots
  if 0 < F.inverse.lo ∧ 0 < F₀.inverse.lo ∧ 0 < denominator.lo then
    let reciprocal := denominator.recip
    some (BoundVector.ofFn fun j => ((X.get j).add (X₀.get j)).mul reciprocal)
  else none

theorem rmsRootSlopeBounds_sound {X X₀ : BoundVector pairs bits} {F F₀ : NormFrame pairs bits}
    {G : BoundVector pairs bits} {x x₀ : Channel pairs → ℝ}
    (hX : X.Encloses x) (hX₀ : X₀.Encloses x₀) (hF : F.Encloses x) (hF₀ : F₀.Encloses x₀)
    (h : rmsRootSlopeBounds X X₀ F F₀ = some G) : G.Encloses (rmsRootSlope epsilon x x₀) := by
  let roots := F.inverse.recip.add F₀.inverse.recip
  let n := DyadicBounds.exact (Fintype.card (Channel pairs) : ℤ) bits
  let denominator := n.mul roots
  change (if 0 < F.inverse.lo ∧ 0 < F₀.inverse.lo ∧ 0 < denominator.lo then _ else none) = some G at h
  by_cases hp : 0 < F.inverse.lo ∧ 0 < F₀.inverse.lo ∧ 0 < denominator.lo
  · rw [ite_eq_left hp, Option.some.injEq] at h
    subst G
    have hr := DyadicBounds.recip_sound hF.2 hp.1
    have hr₀ := DyadicBounds.recip_sound hF₀.2 hp.2.1
    have hn : n.Holds (Fintype.card (Channel pairs) : ℝ) := by
      simpa only [Int.cast_natCast] using DyadicBounds.exact_sound (Fintype.card (Channel pairs) : ℤ) bits
    have hRecip := DyadicBounds.recip_sound (DyadicBounds.mul_sound hn (DyadicBounds.add_sound hr hr₀)) hp.2.2
    intro j
    simpa only [rmsRootSlope, BoundVector.get_ofFn, inv_inv, div_eq_mul_inv] using
      DyadicBounds.mul_sound (DyadicBounds.add_sound (hX j) (hX₀ j)) hRecip
  · rw [ite_eq_right hp] at h
    cases h

def rmsSecantMatrixBounds (G : BoundVector pairs bits) (F F₀ : NormFrame pairs bits) :
    BlockCoefficientColumns pairs bits :=
  BlockCoefficientColumns.ofFn fun i j =>
    ((DyadicBounds.exact (if i = j then 1 else 0) bits).add
      ((F₀.value.get i).mul (G.get j)).neg).mul F.inverse

theorem rmsSecantMatrixBounds_sound {G : BoundVector pairs bits} {F F₀ : NormFrame pairs bits}
    {x x₀ : Channel pairs → ℝ} (hG : G.Encloses (rmsRootSlope epsilon x x₀))
    (hF : F.Encloses x) (hF₀ : F₀.Encloses x₀) :
    (rmsSecantMatrixBounds G F F₀).Encloses (rmsSecant epsilon x x₀) := by
  intro i j
  have hDiag : (DyadicBounds.exact (if i = j then 1 else 0) bits).Holds (if i = j then (1 : ℝ) else 0) := by
    by_cases hij : i = j
    · simpa only [hij, ite_true, Int.cast_one] using DyadicBounds.exact_sound 1 bits
    · simpa only [hij, ite_false, Int.cast_zero] using DyadicBounds.exact_sound 0 bits
  simpa only [rmsSecantMatrixBounds, rmsSecant, BlockCoefficientColumns.get_ofFn,
    div_eq_mul_inv, sub_eq_add_neg] using
      DyadicBounds.mul_sound (DyadicBounds.add_sound hDiag
        (DyadicBounds.neg_sound (DyadicBounds.mul_sound (hF₀.1 i) (hG j)))) hF.2

def rmsSecantBounds (X X₀ : BoundVector pairs bits) (F F₀ : NormFrame pairs bits) :
    Option (BlockCoefficientColumns pairs bits) :=
  (rmsRootSlopeBounds X X₀ F F₀).map fun G => rmsSecantMatrixBounds G F F₀

theorem rmsSecantBounds_sound {X X₀ : BoundVector pairs bits} {F F₀ : NormFrame pairs bits}
    {S : BlockCoefficientColumns pairs bits} {x x₀ : Channel pairs → ℝ}
    (hX : X.Encloses x) (hX₀ : X₀.Encloses x₀) (hF : F.Encloses x) (hF₀ : F₀.Encloses x₀)
    (h : rmsSecantBounds X X₀ F F₀ = some S) : S.Encloses (rmsSecant epsilon x x₀) := by
  cases hg : rmsRootSlopeBounds X X₀ F F₀ with
  | none => simp [rmsSecantBounds, hg] at h
  | some G =>
    simp only [rmsSecantBounds, hg, Option.map_some, Option.some.injEq] at h
    subst S
    exact rmsSecantMatrixBounds_sound (rmsRootSlopeBounds_sound hX hX₀ hF hF₀ hg) hF hF₀

def branchSecantBounds (gain : DyadicBounds bits) (F F₀ : NormFrame pairs bits)
    (S : BlockCoefficientColumns pairs bits) : BlockCoefficientColumns pairs bits :=
  let factor := BoundVector.ofFn fun i => gain.mul (reluSecantBounds (F.value.get i) (F₀.value.get i))
  BlockCoefficientColumns.ofFn fun i j => (factor.get i).mul (S.get i j)

theorem branchSecantBounds_sound {gain : DyadicBounds bits} {g : ℝ} {F F₀ : NormFrame pairs bits}
    {x x₀ : Channel pairs → ℝ} {S : BlockCoefficientColumns pairs bits}
    (hg : gain.Holds g) (hF : F.Encloses x) (hF₀ : F₀.Encloses x₀)
    (hS : S.Encloses (rmsSecant epsilon x x₀)) :
    (branchSecantBounds gain F F₀ S).Encloses (branchSecant epsilon g x x₀) := fun i j => by
  simp only [branchSecantBounds, BlockCoefficientColumns.get_ofFn, BoundVector.get_ofFn, branchSecant]
  exact DyadicBounds.mul_sound (DyadicBounds.mul_sound hg (reluSecantBounds_sound (hF.1 i) (hF₀.1 i))) (hS i j)

/-- Keep the map of the weight difference separate so that later blocks can
compose with it before applying it. -/
structure BlockTransportBounds (pairs : ℕ+) (bits : ℕ) where
  transport : BlockCoefficientColumns pairs bits
  forcingMap : BlockCoefficientColumns pairs bits
  forcing : BoundVector pairs bits

/-- A common signed map of the input change, with a separate weight contribution. -/
def BlockTransportBounds.EnclosesDifference (E : BlockTransportBounds pairs bits)
    (dx dy : Channel pairs → ℝ) : Prop :=
  ∃ (T B : Matrix (Channel pairs) (Channel pairs) ℝ) (f : Channel pairs → ℝ),
    E.transport.Encloses T ∧ E.forcingMap.Encloses B ∧ E.forcing.Encloses f ∧ dy = T.mulVec dx + B.mulVec f

def blockSecantBounds (gain : DyadicBounds bits) (A A₀ : BoundMatrix pairs bits)
    (X X₀ : BoundVector pairs bits) (F F₀ : BlockFrame pairs bits) : Option (BlockTransportBounds pairs bits) := do
  let R ← rmsSecantBounds X X₀ F.inputNorm F₀.inputNorm
  let S ← rmsSecantBounds (denseBounds A F.inputNorm.value) (denseBounds A₀ F₀.inputNorm.value) F.preNorm F₀.preNorm
  let B := branchSecantBounds gain F.preNorm F₀.preNorm S
  let At := BlockCoefficientColumns.ofFn fun i j => A j i
  let delta := BlockCoefficientColumns.ofFn fun i j => (A j i).add (A₀ j i).neg
  return ⟨((BlockCoefficientColumns.identity pairs bits).add (B.mul At)).mul R,
    B, delta.applyBounds F₀.inputNorm.value⟩

theorem blockSecantBounds_sound {gain : DyadicBounds bits} {g : ℝ} {A A₀ : BoundMatrix pairs bits}
    {M M₀ : Matrix (Channel pairs) (Channel pairs) ℝ} {X X₀ : BoundVector pairs bits}
    {x x₀ : Channel pairs → ℝ} {F F₀ : BlockFrame pairs bits} {E : BlockTransportBounds pairs bits}
    (hg : gain.Holds g) (hA : A.Encloses M) (hA₀ : A₀.Encloses M₀)
    (hX : X.Encloses x) (hX₀ : X₀.Encloses x₀) (hF : F.Encloses M x) (hF₀ : F₀.Encloses M₀ x₀)
    (h : blockSecantBounds gain A A₀ X X₀ F F₀ = some E) :
    ∃ (T B : Matrix (Channel pairs) (Channel pairs) ℝ) (f : Channel pairs → ℝ),
      E.transport.Encloses T ∧ E.forcingMap.Encloses B ∧ E.forcing.Encloses f ∧
      Scale.block epsilon g M x - Scale.block epsilon g M₀ x₀ = T.mulVec (x - x₀) + B.mulVec f := by
  unfold blockSecantBounds at h
  cases hR : rmsSecantBounds X X₀ F.inputNorm F₀.inputNorm with
  | none => simp [hR] at h
  | some R =>
    cases hS : rmsSecantBounds (denseBounds A F.inputNorm.value) (denseBounds A₀ F₀.inputNorm.value)
        F.preNorm F₀.preNorm with
    | none => simp [hR, hS] at h
    | some S =>
      simp [hR, hS] at h
      subst E
      have hR' := rmsSecantBounds_sound hX hX₀ hF.1 hF₀.1 hR
      have hS' := rmsSecantBounds_sound (denseBounds_sound hA hF.1.1) (denseBounds_sound hA₀ hF₀.1.1) hF.2 hF₀.2 hS
      have hB := branchSecantBounds_sound hg hF.2 hF₀.2 hS'
      have hAt : (BlockCoefficientColumns.ofFn fun i j => A j i).Encloses Mᵀ := fun i j => by
        rw [BlockCoefficientColumns.get_ofFn, Matrix.transpose_apply]
        exact hA j i
      have hDelta : (BlockCoefficientColumns.ofFn fun i j => (A j i).add (A₀ j i).neg).Encloses (Mᵀ - M₀ᵀ) :=
        fun i j => by
          rw [BlockCoefficientColumns.get_ofFn, Matrix.sub_apply, Matrix.transpose_apply,
            Matrix.transpose_apply, sub_eq_add_neg]
          exact DyadicBounds.add_sound (hA j i) (DyadicBounds.neg_sound (hA₀ j i))
      refine ⟨_, _, _, BlockCoefficientColumns.mul_sound ?_ hR', hB,
        BlockCoefficientColumns.applyBounds_sound hDelta hF₀.1.1, block_secant (by norm_num [epsilon]) g M M₀ x x₀⟩
      exact BlockCoefficientColumns.add_sound (BlockCoefficientColumns.identity_sound pairs bits)
        (BlockCoefficientColumns.mul_sound hB hAt)

end Transformer.Rotate90.CapriMini.Paired
