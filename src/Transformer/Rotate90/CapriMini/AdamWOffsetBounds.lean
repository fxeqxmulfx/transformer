module

public import Transformer.Rotate90.CapriMini.AdamWOffset
public import Transformer.Rotate90.CapriMini.AdamWStateBounds

/-!
# Dyadic coefficients for a signed AdamW offset

Use the already enclosed next moments to bound the two scales in the
parameter secant. The phase clock and WSD rate are shared by both states.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMini

open Transformer.Grokking.AdamW Matrix

variable {bits : ℕ}

private theorem positiveOfPositiveLower {B : DyadicBounds bits} {x : ℝ} (h : B.Holds x)
    (hl : 0 < B.lo) : 0 < x := by
  have hpos : (0 : ℝ) < B.lo := by exact_mod_cast hl
  exact pos_of_mul_pos_right (hpos.trans_le h.1) (DyadicBounds.scaleAt_pos bits).le

/-- Reciprocals in the difference of two normalized AdamW directions. -/
def offsetScales (C : AdamWStepCoefficients bits) (U U₀ : ScalarStateBounds bits) :
    Option (DyadicBounds bits × DyadicBounds bits) :=
  if 0 < C.correction1.lo ∧ 0 < C.correction2.lo ∧ 0 < C.epsilon.lo then
    let d1 := C.correction1.recip
    let d2 := C.correction2.recip
    let r := (U.variance.mul d2).sqrt
    let r₀ := (U₀.variance.mul d2).sqrt
    let roots := r.add r₀
    let norm := r.add C.epsilon
    let norm₀ := r₀.add C.epsilon
    if 0 < roots.lo ∧ 0 < norm.lo ∧ 0 < norm₀.lo then
      let reference := (U₀.moment.mul d1).mul norm₀.recip
      some (d1.mul norm.recip, (((reference.mul d2).mul roots.recip).mul norm.recip))
    else none
  else none

theorem offsetScales_sound {C : AdamWStepCoefficients bits} {U U₀ : ScalarStateBounds bits}
    {M V : DyadicBounds bits} {a c : ScalarState} {b1 b2 eps decay rate : ℝ} {clock : ℕ}
    (hC : C.Encloses b1 b2 eps decay rate clock) (ha : U.Encloses a) (hc : U₀.Encloses c)
    (ha₀ : 0 ≤ a.variance / (1 - b2 ^ (clock + 1)))
    (hc₀ : 0 ≤ c.variance / (1 - b2 ^ (clock + 1)))
    (h : offsetScales C U U₀ = some (M, V)) :
    let d1 := 1 - b1 ^ (clock + 1)
    let d2 := 1 - b2 ^ (clock + 1)
    let r := Real.sqrt (a.variance / d2)
    let r₀ := Real.sqrt (c.variance / d2)
    let f₀ := (c.moment / d1) / (r₀ + eps)
    0 < eps ∧ 0 < r + r₀ ∧ M.Holds (1 / (d1 * (r + eps))) ∧
      V.Holds (f₀ / (d2 * (r + r₀) * (r + eps))) := by
  let d1 := C.correction1.recip
  let d2 := C.correction2.recip
  let R := (U.variance.mul d2).sqrt
  let R₀ := (U₀.variance.mul d2).sqrt
  let r := Real.sqrt (a.variance / (1 - b2 ^ (clock + 1)))
  let r₀ := Real.sqrt (c.variance / (1 - b2 ^ (clock + 1)))
  let roots := R.add R₀
  let norm := R.add C.epsilon
  let norm₀ := R₀.add C.epsilon
  unfold offsetScales at h
  split at h
  · rename_i hGuard
    change (if 0 < roots.lo ∧ 0 < norm.lo ∧ 0 < norm₀.lo then some _ else none) = some (M, V) at h
    split at h
    · rename_i hNorm
      obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj h)
      rcases hC with ⟨_, _, he, _, _, hd1, hd2⟩
      have hInv1 := DyadicBounds.recip_sound hd1 hGuard.1
      have hInv2 := DyadicBounds.recip_sound hd2 hGuard.2.1
      have hR : R.Holds r := by
        simpa only [r, div_eq_mul_inv] using
          DyadicBounds.sqrt_sound (DyadicBounds.mul_sound ha.2.2 hInv2)
            (by simpa only [div_eq_mul_inv] using ha₀)
      have hR₀ : R₀.Holds r₀ := by
        simpa only [r₀, div_eq_mul_inv] using
          DyadicBounds.sqrt_sound (DyadicBounds.mul_sound hc.2.2 hInv2)
            (by simpa only [div_eq_mul_inv] using hc₀)
      have hs := DyadicBounds.add_sound hR hR₀
      have hInvNorm := DyadicBounds.recip_sound (DyadicBounds.add_sound hR he) hNorm.2.1
      have hInvNorm₀ := DyadicBounds.recip_sound (DyadicBounds.add_sound hR₀ he) hNorm.2.2
      refine ⟨positiveOfPositiveLower he hGuard.2.2, positiveOfPositiveLower hs hNorm.1, ?_, ?_⟩
      · simpa only [one_div, _root_.mul_inv_rev, mul_comm] using
          DyadicBounds.mul_sound hInv1 hInvNorm
      · let f₀ := (c.moment / (1 - b1 ^ (clock + 1))) / (r₀ + eps)
        have hRef : ((U₀.moment.mul d1).mul norm₀.recip).Holds f₀ := by
          simpa only [f₀, div_eq_mul_inv] using
            DyadicBounds.mul_sound (DyadicBounds.mul_sound hc.2.1 hInv1) hInvNorm₀
        have hRoots := DyadicBounds.recip_sound hs hNorm.1
        have hMul := DyadicBounds.mul_sound
          (DyadicBounds.mul_sound (DyadicBounds.mul_sound hRef hInv2) hRoots) hInvNorm
        change DyadicBounds.Holds _ (f₀ / ((1 - b2 ^ (clock + 1)) * (r + r₀) * (r + eps)))
        convert hMul using 1
        simp only [div_eq_mul_inv, _root_.mul_inv_rev]
        ac_rfl
    · cases h
  · cases h

structure AdamWOffsetBounds (bits : ℕ) where
  transport : Matrix (Fin 3) (Fin 3) (DyadicBounds bits)
  gradient : Fin 3 → DyadicBounds bits

/-- Bound the signed contributions of the preceding state and the shared
gradient offset. The argument states enclose the two updated states. -/
def adamwOffsetBounds (C : AdamWStepCoefficients bits) (U U₀ : ScalarStateBounds bits)
    (G G₀ : DyadicBounds bits) : Option (AdamWOffsetBounds bits) :=
  (offsetScales C U U₀).map fun (M, V) =>
    let one := DyadicBounds.exact 1 bits
    let zero := DyadicBounds.exact 0 bits
    let shrink := one.add (C.rate.mul C.decay).neg
    let mix1 := one.add C.beta1.neg
    let mix2 := (one.add C.beta2.neg).mul (G.add G₀)
    let m := C.rate.mul M
    let v := C.rate.mul V
    ⟨!![shrink, (m.mul C.beta1).neg, v.mul C.beta2;
        zero, C.beta1, zero;
        zero, zero, C.beta2],
      ![(v.mul mix2).add (m.mul mix1).neg, mix1, mix2]⟩

theorem adamwOffsetBounds_sound {C : AdamWStepCoefficients bits} {U U₀ : ScalarStateBounds bits}
    {G G₀ : DyadicBounds bits} {B : AdamWOffsetBounds bits} {s s₀ : ScalarState}
    {b1 b2 eps decay rate g g₀ : ℝ}
    (hC : C.Encloses b1 b2 eps decay rate s.clock) (hClock : s.clock = s₀.clock)
    (hg : G.Holds g) (hg₀ : G₀.Holds g₀)
    (ha : U.Encloses (scalarNativeStep b1 b2 eps decay rate s g))
    (hc : U₀.Encloses (scalarNativeStep b1 b2 eps decay rate s₀ g₀))
    (ha₀ : 0 ≤ (b2 * s.variance + (1 - b2) * g ^ 2) / (1 - b2 ^ (s.clock + 1)))
    (hc₀ : 0 ≤ (b2 * s₀.variance + (1 - b2) * g₀ ^ 2) / (1 - b2 ^ (s.clock + 1)))
    (h : adamwOffsetBounds C U U₀ G G₀ = some B) :
    ∃ (T : Matrix (Fin 3) (Fin 3) ℝ) (f : Fin 3 → ℝ),
      (∀ i j, (B.transport i j).Holds (T i j)) ∧ (∀ i, (B.gradient i).Holds (f i)) ∧
      adamwOffsets (scalarNativeStep b1 b2 eps decay rate s g)
        (scalarNativeStep b1 b2 eps decay rate s₀ g₀) =
        T.mulVec (adamwOffsets s s₀) + (g - g₀) • f := by
  cases hs : offsetScales C U U₀ with
  | none => simp [adamwOffsetBounds, hs] at h
  | some scales =>
    obtain ⟨M, V⟩ := scales
    simp only [adamwOffsetBounds, hs, Option.map_some, Option.some.injEq] at h
    subst B
    obtain ⟨he, hRoots, hM, hV⟩ := offsetScales_sound hC ha hc ha₀ hc₀ hs
    have hEq := scalar_step_offset_eq s s₀ b1 b2 eps decay rate g g₀ hClock he ha₀ hc₀ hRoots
    rcases hC with ⟨hb1, hb2, _, hd, hr, _, _⟩
    have hOne : (DyadicBounds.exact 1 bits).Holds (1 : ℝ) := by
      simpa only [Int.cast_one] using DyadicBounds.exact_sound 1 bits
    have hZero : (DyadicBounds.exact 0 bits).Holds (0 : ℝ) := by
      simpa only [Int.cast_zero] using DyadicBounds.exact_sound 0 bits
    have hShrink := DyadicBounds.add_sound hOne (DyadicBounds.neg_sound (DyadicBounds.mul_sound hr hd))
    have hMix1 : ((DyadicBounds.exact 1 bits).add C.beta1.neg).Holds (1 - b1) := by
      rw [sub_eq_add_neg]
      exact DyadicBounds.add_sound hOne (DyadicBounds.neg_sound hb1)
    have hBeta2 : ((DyadicBounds.exact 1 bits).add C.beta2.neg).Holds (1 - b2) := by
      rw [sub_eq_add_neg]
      exact DyadicBounds.add_sound hOne (DyadicBounds.neg_sound hb2)
    have hMix2 := DyadicBounds.mul_sound hBeta2
      (DyadicBounds.add_sound hg hg₀)
    have hRM := DyadicBounds.mul_sound hr hM
    have hRV := DyadicBounds.mul_sound hr hV
    have hTM := DyadicBounds.neg_sound (DyadicBounds.mul_sound hRM hb1)
    have hTV := DyadicBounds.mul_sound hRV hb2
    have hFG := DyadicBounds.add_sound (DyadicBounds.mul_sound hRV hMix2)
      (DyadicBounds.neg_sound (DyadicBounds.mul_sound hRM hMix1))
    refine ⟨_, _, ?_, ?_, hEq⟩
    · intro i j
      fin_cases i <;> fin_cases j <;>
        first | exact hZero | exact hb1 | exact hb2 | exact hTM | exact hTV | exact hShrink
    · intro i
      fin_cases i
      · exact hFG
      · exact hMix1
      · exact hMix2

end Transformer.Rotate90.CapriMini
