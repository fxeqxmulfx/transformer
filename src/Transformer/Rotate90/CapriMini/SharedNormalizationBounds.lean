module

public import Transformer.Rotate90.CapriMini.RMSCenteredBounds

/-!
# Preserve the shared input RMS in capri-mini's dense branch

The mask-92 block applies an input RMSNorm before its dense map and a
second RMSNorm before ReLU. Factoring the first RMS out of the dense
map gives a second enclosure of both the normalized preactivation and
its inverse RMS, which the backward pass also uses.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMini.Paired

open Landscape.Neural

variable {pairs : ℕ+} {bits : ℕ}

/-- The mask-92 branch from the capri-mini experiment can use the raw
dense product and share the first RMS across both normalizations. -/
theorem branchNormalization_shared (A : Channel pairs → Channel pairs → ℝ)
    (x : Channel pairs → ℝ) :
    let raw := dense A x
    let pre := dense A (rmsNorm epsilon x)
    let r := Real.sqrt (epsilon + meanSquare x)
    let q := Real.sqrt (epsilon * (epsilon + meanSquare x) + meanSquare raw)
    (∀ j, rmsNorm epsilon pre j = raw j / q) ∧
      (Real.sqrt (epsilon + meanSquare pre))⁻¹ = r / q := by
  let raw := dense A x
  let pre := dense A (rmsNorm epsilon x)
  let r := Real.sqrt (epsilon + meanSquare x)
  let d := epsilon * (epsilon + meanSquare x) + meanSquare raw
  let q := Real.sqrt d
  have he : 0 < epsilon := by norm_num [epsilon]
  have hr2 := rmsNorm_radicand_pos he x
  have hr : 0 < r := Real.sqrt_pos.2 hr2
  have hd : 0 < d := add_pos_of_pos_of_nonneg (mul_pos he hr2) (meanSquare_nonneg raw)
  have hq : 0 < q := Real.sqrt_pos.2 hd
  have hpre : pre = fun j => raw j / r := by
    funext j
    simp only [pre, raw, dense, rmsNorm, r, div_mul_eq_mul_div, Finset.sum_div]
  have hMean : meanSquare pre = meanSquare raw / r ^ 2 := by
    rw [hpre]
    simp only [meanSquare, div_pow, ← Finset.sum_div]
    ring
  have hRad : epsilon + meanSquare pre = d / r ^ 2 := by
    rw [hMean, show r ^ 2 = epsilon + meanSquare x from Real.sq_sqrt hr2.le]
    dsimp only [d]
    field_simp [hr2.ne']
  have hRoot : Real.sqrt (epsilon + meanSquare pre) = q / r := by
    rw [hRad, Real.sqrt_div hd.le, Real.sqrt_sq_eq_abs, abs_of_pos hr]
  constructor
  · intro j
    change pre j / Real.sqrt (epsilon + meanSquare pre) = raw j / q
    rw [hRoot, congrFun hpre j]
    field_simp [hr.ne', hq.ne']
  · rw [hRoot, inv_div]

/-- Enclose the normalized branch and its inverse RMS using the raw
dense output and the input norm radicand. -/
def sharedBranchFrame (A : BoundMatrix pairs bits) (X : BoundVector pairs bits) :
    Option (NormFrame pairs bits) :=
  let raw := denseBounds A X
  let r2 := normRadicand X
  let eps := DyadicBounds.rational 1 100000 bits
  let q := ((eps.mul r2).add (meanSquareBounds raw)).sqrt
  if 0 < q.lo then
    let recip := q.recip
    some ⟨BoundVector.ofFn fun j => (raw.get j).mul recip, r2.sqrt.mul recip⟩
  else none

theorem sharedBranchFrame_sound {A : BoundMatrix pairs bits} {X : BoundVector pairs bits}
    {F : NormFrame pairs bits} {M : Channel pairs → Channel pairs → ℝ} {x : Channel pairs → ℝ}
    (hA : A.Encloses M) (hX : X.Encloses x) (h : sharedBranchFrame A X = some F) :
    F.Encloses (dense M (rmsNorm epsilon x)) := by
  let raw := denseBounds A X
  let r2 := normRadicand X
  let eps := DyadicBounds.rational 1 100000 bits
  let q := ((eps.mul r2).add (meanSquareBounds raw)).sqrt
  change (if 0 < q.lo then _ else none) = some F at h
  by_cases hq : 0 < q.lo
  · rw [ite_eq_left hq, Option.some.injEq] at h
    subst F
    have he : eps.Holds epsilon := by
      simpa [eps, epsilon] using DyadicBounds.rational_sound 1 100000 (by decide) bits
    have he0 : 0 < epsilon := by norm_num [epsilon]
    have hRaw := denseBounds_sound hA hX
    have hRad := normRadicand_sound hX
    have hq : q.Holds (Real.sqrt (epsilon * (epsilon + meanSquare x) + meanSquare (dense M x))) :=
      DyadicBounds.sqrt_sound
        (DyadicBounds.add_sound (DyadicBounds.mul_sound he hRad) (meanSquareBounds_sound hRaw))
        (add_nonneg (mul_nonneg he0.le (rmsNorm_radicand_pos he0 x).le) (meanSquare_nonneg _))
    have hi := DyadicBounds.recip_sound hq ‹0 < q.lo›
    have hExact := branchNormalization_shared M x
    refine ⟨fun j => ?_, ?_⟩
    · rw [hExact.1 j, div_eq_mul_inv]
      simpa only [BoundVector.get_ofFn] using DyadicBounds.mul_sound (hRaw j) hi
    · rw [hExact.2, div_eq_mul_inv]
      exact DyadicBounds.mul_sound (DyadicBounds.sqrt_sound hRad (rmsNorm_radicand_pos he0 x).le) hi
  · rw [ite_eq_right hq] at h
    cases h

def NormFrame.intersect (A B : NormFrame pairs bits) : NormFrame pairs bits :=
  ⟨A.value.intersect B.value, ⟨max A.inverse.lo B.inverse.lo, min A.inverse.hi B.inverse.hi⟩⟩

theorem NormFrame.intersect_sound {A B : NormFrame pairs bits} {x : Channel pairs → ℝ}
    (hA : A.Encloses x) (hB : B.Encloses x) : (A.intersect B).Encloses x := by
  refine ⟨BoundVector.intersect_sound hA.1 hB.1, ?_⟩
  simp only [intersect, DyadicBounds.Holds, Int.cast_max, Int.cast_min]
  exact ⟨max_le hA.2.1 hB.2.1, le_min hA.2.2 hB.2.2⟩

structure BlockFrame (pairs : ℕ+) (bits : ℕ) where
  inputNorm : NormFrame pairs bits
  preNorm : NormFrame pairs bits

def BlockFrame.Encloses (F : BlockFrame pairs bits) (A : Channel pairs → Channel pairs → ℝ)
    (x : Channel pairs → ℝ) : Prop :=
  F.inputNorm.Encloses x ∧ F.preNorm.Encloses (dense A (rmsNorm epsilon x))

def blockFrame (A : BoundMatrix pairs bits) (X : BoundVector pairs bits) :
    Option (BlockFrame pairs bits) :=
  (refinedNormFrame X).bind fun n =>
    (refinedNormFrame (denseBounds A n.value)).map fun pre =>
      let refined := (sharedBranchFrame A X).map (pre.intersect ·)
      ⟨n, refined.getD pre⟩

theorem blockFrame_sound {A : BoundMatrix pairs bits} {X : BoundVector pairs bits}
    {F : BlockFrame pairs bits} {M : Channel pairs → Channel pairs → ℝ} {x : Channel pairs → ℝ}
    (hA : A.Encloses M) (hX : X.Encloses x) (h : blockFrame A X = some F) :
    F.Encloses M x := by
  cases hn : refinedNormFrame X with
  | none => simp [blockFrame, hn] at h
  | some n =>
    cases hp : refinedNormFrame (denseBounds A n.value) with
    | none => simp [blockFrame, hn, hp] at h
    | some pre =>
      have hN := refinedNormFrame_sound hX hn
      have hPre := refinedNormFrame_sound (denseBounds_sound hA hN.1) hp
      cases hr : sharedBranchFrame A X with
      | none =>
        simp [blockFrame, hn, hp, hr] at h
        subst F
        exact ⟨hN, hPre⟩
      | some refined =>
        simp [blockFrame, hn, hp, hr] at h
        subst F
        exact ⟨hN, NormFrame.intersect_sound hPre (sharedBranchFrame_sound hA hX hr)⟩

def blockFrameOutput (gain : DyadicBounds bits) (F : BlockFrame pairs bits) :
    BoundVector pairs bits :=
  BoundVector.ofFn fun i => (F.inputNorm.value.get i).add (gain.mul (F.preNorm.value.get i).relu)

theorem blockFrameOutput_sound {gain : DyadicBounds bits} {F : BlockFrame pairs bits}
    {A : Channel pairs → Channel pairs → ℝ} {α : ℝ} {x : Channel pairs → ℝ}
    (hα : gain.Holds α) (hF : F.Encloses A x) :
    (blockFrameOutput gain F).Encloses (Scale.block epsilon α A x) := fun i => by
  rw [blockFrameOutput, BoundVector.get_ofFn]
  exact DyadicBounds.add_sound (hF.1.1 i)
    (DyadicBounds.mul_sound hα (DyadicBounds.relu_sound (hF.2.1 i)))

set_option maxRecDepth 4096 in
example :
    let A : BoundMatrix 1 40 := fun _ _ => .exact 1 40
    let X : BoundVector 1 40 := BoundVector.ofFn fun _ => .exact 1 40
    ∃ F, sharedBranchFrame A X = some F ∧
      F.Encloses (dense (fun _ _ => 1) (rmsNorm epsilon (fun _ : Channel 1 => 1))) := by
  let A : BoundMatrix 1 40 := fun _ _ => .exact 1 40
  let X : BoundVector 1 40 := BoundVector.ofFn fun _ => .exact 1 40
  have hSome : (sharedBranchFrame A X).isSome = true := by decide +kernel
  cases h : sharedBranchFrame A X with
  | none => simp [h] at hSome
  | some F =>
    have hOne : (DyadicBounds.exact 1 40).Holds (1 : ℝ) := by
      simpa only [Int.cast_one] using DyadicBounds.exact_sound 1 40
    exact ⟨F, h, sharedBranchFrame_sound (fun _ _ => hOne) (fun i => by
      simpa only [X, BoundVector.get_ofFn] using hOne) h⟩

end Transformer.Rotate90.CapriMini.Paired
