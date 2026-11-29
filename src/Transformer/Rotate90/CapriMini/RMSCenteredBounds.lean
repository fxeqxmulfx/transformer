module

public import Transformer.Rotate90.CapriMini.NormalizationBounds
public import Transformer.Rotate90.CapriMini.RMSBounds

/-!
# Centered RMSNorm enclosures for capri-mini

Use the midpoint of each coordinate and the centered RMS identity.
The perturbation of a normalized coordinate and its contribution to
the common RMS share one signed coefficient.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMini.Paired

open Landscape.Neural

variable {pairs : ℕ+} {bits : ℕ}

def midpointVector (X : BoundVector pairs bits) : BoundVector pairs bits :=
  BoundVector.ofFn fun j =>
    let x := X.get j
    DyadicBounds.point ((x.lo + x.hi) / 2) bits

/-- Refine the normalized channels using the reciprocal already held
by the direct frame. -/
def centeredNormBounds (X : BoundVector pairs bits) (inverse : DyadicBounds bits) :
    Option (BoundVector pairs bits) :=
  let mid := midpointVector X
  let root₀ := (normRadicand mid).sqrt
  let n := DyadicBounds.exact (Fintype.card (Channel pairs) : ℤ) bits
  let denominator := n.mul (inverse.recip.add root₀)
  if 0 < inverse.lo ∧ 0 < root₀.lo ∧ 0 < denominator.lo then
    let reciprocal := denominator.recip
    let inv₀ := root₀.recip
    let gains := BoundVector.ofFn fun j => ((X.get j).add (mid.get j)).mul reciprocal
    let offsets := BoundVector.ofFn fun j => (X.get j).add (mid.get j).neg
    let products := BoundVector.ofFn fun j => (gains.get j).mul (offsets.get j)
    let one := DyadicBounds.exact 1 bits
    some <| BoundVector.ofFn fun i =>
      let center := (mid.get i).mul inv₀
      let diag := one.add (center.mul (gains.get i)).neg
      let rest := DyadicBounds.sumOn (Finset.univ.erase i) products.get
      center.add (((diag.mul (offsets.get i)).add (center.mul rest).neg).mul inverse)
  else none

theorem centeredNormBounds_sound {X Y : BoundVector pairs bits} {inverse : DyadicBounds bits}
    {x : Channel pairs → ℝ} (hX : X.Encloses x)
    (hInverse : inverse.Holds (Real.sqrt (epsilon + meanSquare x))⁻¹)
    (h : centeredNormBounds X inverse = some Y) : Y.Encloses (rmsNorm epsilon x) := by
  let mid := midpointVector X
  let centerInput := fun j => ((((X.get j).lo + (X.get j).hi) / 2 : ℤ) : ℝ) /
    (DyadicBounds.scaleAt bits : ℝ)
  let r := Real.sqrt (epsilon + meanSquare x)
  let r₀ := Real.sqrt (epsilon + meanSquare centerInput)
  let root₀ := (normRadicand mid).sqrt
  let n := DyadicBounds.exact (Fintype.card (Channel pairs) : ℤ) bits
  let denominator := n.mul (inverse.recip.add root₀)
  have hm : mid.Encloses centerInput := fun j => by
    simp only [mid, midpointVector, BoundVector.get_ofFn]
    exact DyadicBounds.point_sound _
  have he : 0 < epsilon := by norm_num [epsilon]
  have hr₀ : root₀.Holds r₀ := DyadicBounds.sqrt_sound
    (normRadicand_sound hm) (rmsNorm_radicand_pos he _).le
  change (if 0 < inverse.lo ∧ 0 < root₀.lo ∧ 0 < denominator.lo then _ else none) = some Y at h
  by_cases hp : 0 < inverse.lo ∧ 0 < root₀.lo ∧ 0 < denominator.lo
  · rw [ite_eq_left hp, Option.some.injEq] at h
    subst Y
    have hr : inverse.recip.Holds r := by
      simpa only [inv_inv] using DyadicBounds.recip_sound hInverse hp.1
    have hN : n.Holds (Fintype.card (Channel pairs) : ℝ) := by
      simpa only [Int.cast_natCast] using
        DyadicBounds.exact_sound (Fintype.card (Channel pairs) : ℤ) bits
    have hRecip := DyadicBounds.recip_sound
      (DyadicBounds.mul_sound hN (DyadicBounds.add_sound hr hr₀)) hp.2.2
    have hc (i : Channel pairs) : ((mid.get i).mul root₀.recip).Holds (rmsNorm epsilon centerInput i) := by
      rw [rmsNorm, div_eq_mul_inv]
      exact DyadicBounds.mul_sound (hm i) (DyadicBounds.recip_sound hr₀ hp.2.1)
    let gs := BoundVector.ofFn fun j => ((X.get j).add (mid.get j)).mul denominator.recip
    let ds := BoundVector.ofFn fun j => (X.get j).add (mid.get j).neg
    let gain := fun j => (x j + centerInput j) / ((Fintype.card (Channel pairs) : ℝ) * (r + r₀))
    have hg (j : Channel pairs) : (gs.get j).Holds (gain j) := by
      simp only [gs, BoundVector.get_ofFn, gain, div_eq_mul_inv]
      exact DyadicBounds.mul_sound (DyadicBounds.add_sound (hX j) (hm j)) hRecip
    have hd (j : Channel pairs) : (ds.get j).Holds (x j - centerInput j) := by
      simp only [ds, BoundVector.get_ofFn, sub_eq_add_neg]
      exact DyadicBounds.add_sound (hX j) (DyadicBounds.neg_sound (hm j))
    have hOne : (DyadicBounds.exact 1 bits).Holds (1 : ℝ) := by
      simpa only [Int.cast_one] using DyadicBounds.exact_sound 1 bits
    intro i
    let products := BoundVector.ofFn fun j => (gs.get j).mul (ds.get j)
    have hRest : (DyadicBounds.sumOn (Finset.univ.erase i) products.get).Holds
        (∑ j ∈ Finset.univ.erase i, gain j * (x j - centerInput j)) := by
      apply DyadicBounds.sumOn_sound
      intro j _
      simp only [products, BoundVector.get_ofFn]
      exact DyadicBounds.mul_sound (hg j) (hd j)
    have hDiag := DyadicBounds.add_sound hOne (DyadicBounds.neg_sound (DyadicBounds.mul_sound (hc i) (hg i)))
    have hOff := DyadicBounds.neg_sound (DyadicBounds.mul_sound (hc i) hRest)
    have hResult := DyadicBounds.add_sound (hc i) (DyadicBounds.mul_sound
      (DyadicBounds.add_sound (DyadicBounds.mul_sound hDiag (hd i)) hOff) hInverse)
    rw [BoundVector.get_ofFn, rmsNorm_centered he x centerInput i]
    simpa only [sub_eq_add_neg, div_eq_mul_inv, gain, r, r₀] using hResult
  · rw [ite_eq_right hp] at h
    cases h

def refinedNormFrame (X : BoundVector pairs bits) : Option (NormFrame pairs bits) :=
  (normFrame X).map fun F =>
    let value := (centeredNormBounds X F.inverse).map (F.value.intersect ·)
    { F with value := value.getD F.value }

theorem refinedNormFrame_sound {X : BoundVector pairs bits} {F : NormFrame pairs bits}
    {x : Channel pairs → ℝ} (hx : X.Encloses x) (h : refinedNormFrame X = some F) :
    F.Encloses x := by
  cases hF : normFrame X with
  | none => simp [refinedNormFrame, hF] at h
  | some direct =>
    have hDirect := normFrame_sound hx hF
    cases hR : centeredNormBounds X direct.inverse with
    | none =>
      simp [refinedNormFrame, hF, hR] at h
      subst F
      exact hDirect
    | some refined =>
      simp [refinedNormFrame, hF, hR] at h
      subst F
      exact ⟨BoundVector.intersect_sound hDirect.1 (centeredNormBounds_sound hx hDirect.2 hR), hDirect.2⟩

set_option maxRecDepth 4096 in
example :
    let X : BoundVector 1 40 := BoundVector.ofFn fun _ => .exact 1 40
    ∃ F, refinedNormFrame X = some F ∧ F.Encloses (fun _ => 1) := by
  let X : BoundVector 1 40 := BoundVector.ofFn fun _ => .exact 1 40
  have hSome : (refinedNormFrame X).isSome = true := by decide +kernel
  cases h : refinedNormFrame X with
  | none => simp [h] at hSome
  | some F =>
    exact ⟨F, h, refinedNormFrame_sound (fun i => by
      simpa only [X, BoundVector.get_ofFn, Int.cast_one] using DyadicBounds.exact_sound 1 40) h⟩

end Transformer.Rotate90.CapriMini.Paired
