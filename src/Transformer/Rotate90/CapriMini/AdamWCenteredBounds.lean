module

public import Transformer.Rotate90.CapriMini.AdamWStateBounds

/-!
# Centered AdamW direction enclosures for capri-mini

The scalar identity in `AdamWBounds` factors the current gradient out
of the difference between two directions. Here both directions share
their previous moments and the second uses a fixed dyadic gradient.
Intersect its result with the direct enclosure of the parameter.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMini

open Transformer.Grokking.AdamW

variable {bits : ℕ}

def gradientRoot (C D G : DyadicBounds bits) : DyadicBounds bits :=
  (C.add (D.mul (squareBounds G))).sqrt

private theorem gradientRoot_sound {C D G : DyadicBounds bits} {c d g : ℝ}
    (hC : C.Holds c) (hD : D.Holds d) (hG : G.Holds g) (hc : 0 ≤ c) (hd : 0 ≤ d) :
    (gradientRoot C D G).Holds (Real.sqrt (c + d * g ^ 2)) :=
  DyadicBounds.sqrt_sound
    (DyadicBounds.add_sound hC (DyadicBounds.mul_sound hD (squareBounds_sound hG))) (by positivity)

/-- Enclose the scalar direction around the midpoint of the gradient box.
The two evaluations share the preceding moments and bias corrections. -/
def centeredGradientDirectionBounds (A B C D E G : DyadicBounds bits) :
    Option (DyadicBounds bits) :=
  let center := DyadicBounds.point ((G.lo + G.hi) / 2) bits
  let r := gradientRoot C D G
  let r₀ := gradientRoot C D center
  let normalizer := r.add E
  let normalizer₀ := r₀.add E
  let roots := r.add r₀
  if 0 < E.lo ∧ 0 < normalizer.lo ∧ 0 < normalizer₀.lo ∧ 0 < roots.lo then
    let f₀ := (A.add (B.mul center)).mul normalizer₀.recip
    let k := f₀.mul roots.recip
    let slope := B.add ((k.mul D).mul (G.add center)).neg
    some (f₀.add ((slope.mul (G.add center.neg)).mul normalizer.recip))
  else none

theorem centeredGradientDirectionBounds_sound {A B C D E G result : DyadicBounds bits}
    {a b c d e g : ℝ} (hA : A.Holds a) (hB : B.Holds b) (hC : C.Holds c) (hD : D.Holds d)
    (hE : E.Holds e) (hG : G.Holds g) (hc : 0 ≤ c) (hd : 0 ≤ d)
    (h : centeredGradientDirectionBounds A B C D E G = some result) :
    result.Holds ((a + b * g) / (Real.sqrt (c + d * g ^ 2) + e)) := by
  let k₀ := (G.lo + G.hi) / 2
  let center := DyadicBounds.point k₀ bits
  let g₀ := (k₀ : ℝ) / (DyadicBounds.scaleAt bits : ℝ)
  let R := gradientRoot C D G
  let R₀ := gradientRoot C D center
  let r := Real.sqrt (c + d * g ^ 2)
  let r₀ := Real.sqrt (c + d * g₀ ^ 2)
  have hCenter : center.Holds g₀ := DyadicBounds.point_sound k₀
  have hR : R.Holds r := gradientRoot_sound hC hD hG hc hd
  have hR₀ : R₀.Holds r₀ := gradientRoot_sound hC hD hCenter hc hd
  change (if 0 < E.lo ∧ 0 < (R.add E).lo ∧ 0 < (R₀.add E).lo ∧ 0 < (R.add R₀).lo
      then _ else none) = some result at h
  by_cases hpos : 0 < E.lo ∧ 0 < (R.add E).lo ∧ 0 < (R₀.add E).lo ∧ 0 < (R.add R₀).lo
  · rw [ite_eq_left hpos, Option.some.injEq] at h
    subst result
    have positive {I : DyadicBounds bits} {x : ℝ} (hi : I.Holds x) (hl : 0 < I.lo) : 0 < x := by
      have hlo : (0 : ℝ) < I.lo := by exact_mod_cast hl
      exact pos_of_mul_pos_right (hlo.trans_le hi.1) (DyadicBounds.scaleAt_pos bits).le
    have hRoots := DyadicBounds.add_sound hR hR₀
    have he := positive hE hpos.1
    have hr := positive hRoots hpos.2.2.2
    have hEq : (a + b * g) / (r + e) =
        let f₀ := (a + b * g₀) / (r₀ + e)
        let k := f₀ / (r + r₀)
        f₀ + (b - k * d * (g + g₀)) * (g - g₀) / (r + e) := by
      simpa only [sub_self, mul_zero, zero_sub, neg_zero, zero_add] using
        scalar_direction_centered a a b c c d e g g₀ (by positivity) (by positivity) he hr
    rw [hEq]
    simp only [div_eq_mul_inv, sub_eq_add_neg]
    have hf₀ := DyadicBounds.mul_sound (DyadicBounds.add_sound hA (DyadicBounds.mul_sound hB hCenter))
      (DyadicBounds.recip_sound (DyadicBounds.add_sound hR₀ hE) hpos.2.2.1)
    have hk := DyadicBounds.mul_sound hf₀ (DyadicBounds.recip_sound hRoots hpos.2.2.2)
    have hslope := DyadicBounds.add_sound hB (DyadicBounds.neg_sound
      (DyadicBounds.mul_sound (DyadicBounds.mul_sound hk hD) (DyadicBounds.add_sound hG hCenter)))
    exact DyadicBounds.add_sound hf₀ (DyadicBounds.mul_sound
      (DyadicBounds.mul_sound hslope (DyadicBounds.add_sound hG (DyadicBounds.neg_sound hCenter)))
      (DyadicBounds.recip_sound (DyadicBounds.add_sound hR hE) hpos.2.1))
  · rw [ite_eq_right hpos] at h
    cases h

/-- Fast path with one shared gradient in the corrected moment and root.
The direct replay step also retains the uncorrected moment buffers. -/
def centeredParameterBounds (C : AdamWStepCoefficients bits) (B : ScalarStateBounds bits)
    (G : DyadicBounds bits) : Option (DyadicBounds bits) := do
  if ¬(0 < C.correction1.lo ∧ 0 < C.correction2.lo) then none else
    let one := DyadicBounds.exact 1 bits
    let inv1 := C.correction1.recip
    let inv2 := C.correction2.recip
    let a := (C.beta1.mul B.moment).mul inv1
    let b := (one.add C.beta1.neg).mul inv1
    let c := (C.beta2.mul B.variance).mul inv2
    let d := (one.add C.beta2.neg).mul inv2
    let direction ← centeredGradientDirectionBounds a b c d C.epsilon G
    let shrink := one.add (C.rate.mul C.decay).neg
    return (shrink.mul B.parameter).add (C.rate.mul direction).neg

theorem centeredParameterBounds_sound {C : AdamWStepCoefficients bits}
    {B : ScalarStateBounds bits} {G result : DyadicBounds bits}
    {b1 b2 eps decay rate g : ℝ} {s : ScalarState}
    (hC : C.Encloses b1 b2 eps decay rate s.clock) (hB : B.Encloses s) (hG : G.Holds g)
    (hb2 : 0 ≤ b2) (hb2' : b2 < 1) (hv : 0 ≤ s.variance)
    (h : centeredParameterBounds C B G = some result) :
    result.Holds (scalarNativeStep b1 b2 eps decay rate s g).parameter := by
  rcases hC with ⟨hb, hb', he, hd, hr, hc, hc'⟩
  unfold centeredParameterBounds at h
  by_cases hp : 0 < C.correction1.lo ∧ 0 < C.correction2.lo
  · rw [ite_eq_right (not_not_intro hp)] at h
    let one := DyadicBounds.exact 1 bits
    let a := (C.beta1.mul B.moment).mul C.correction1.recip
    let b := (one.add C.beta1.neg).mul C.correction1.recip
    let c := (C.beta2.mul B.variance).mul C.correction2.recip
    let d := (one.add C.beta2.neg).mul C.correction2.recip
    cases hDir : centeredGradientDirectionBounds a b c d C.epsilon G with
    | none => simp [a, b, c, d, one, hDir] at h
    | some direction =>
      change (centeredGradientDirectionBounds a b c d C.epsilon G).bind _ = some result at h
      simp only [hDir, Option.bind_some, Option.pure_def, Option.some.injEq] at h
      subst result
      have hOne : one.Holds (1 : ℝ) := by simpa using DyadicBounds.exact_sound 1 bits
      have hInv1 := DyadicBounds.recip_sound hc hp.1
      have hInv2 := DyadicBounds.recip_sound hc' hp.2
      have ha := DyadicBounds.mul_sound (DyadicBounds.mul_sound hb hB.2.1) hInv1
      have hbMix := DyadicBounds.mul_sound (DyadicBounds.add_sound hOne (DyadicBounds.neg_sound hb)) hInv1
      have hc0 := DyadicBounds.mul_sound (DyadicBounds.mul_sound hb' hB.2.2) hInv2
      have hdMix := DyadicBounds.mul_sound (DyadicBounds.add_sound hOne (DyadicBounds.neg_sound hb')) hInv2
      have hBias := bias_correction_positive b2 (s.clock + 1) hb2 hb2' (by omega)
      have hSound := centeredGradientDirectionBounds_sound ha hbMix hc0 hdMix he hG
        (mul_nonneg (mul_nonneg hb2 hv) (inv_nonneg.mpr hBias.le))
        (mul_nonneg (sub_nonneg.mpr hb2'.le) (inv_nonneg.mpr hBias.le)) hDir
      have hDirection : direction.Holds (nextBufferDirection b1 b2 eps s.moment s.variance g s.clock) := by
        rw [scalar_direction_affine b1 b2 eps s g]
        simpa only [div_eq_mul_inv, sub_eq_add_neg] using hSound
      change DyadicBounds.Holds _ ((1 - rate * decay) * s.parameter -
        rate * nextBufferDirection b1 b2 eps s.moment s.variance g s.clock)
      rw [sub_eq_add_neg, sub_eq_add_neg 1]
      exact DyadicBounds.add_sound (DyadicBounds.mul_sound
        (DyadicBounds.add_sound hOne (DyadicBounds.neg_sound (DyadicBounds.mul_sound hr hd))) hB.1)
        (DyadicBounds.neg_sound (DyadicBounds.mul_sound hr hDirection))
  · simp [hp] at h

/-- Retain the direct buffer bounds and intersect the two parameter bounds
when the centered evaluation succeeds. -/
def replayScalarStateBounds (C : AdamWStepCoefficients bits) (B : ScalarStateBounds bits)
    (G : DyadicBounds bits) : Option (ScalarStateBounds bits) :=
  (scalarStateStepBounds C B G).map fun direct =>
    match centeredParameterBounds C B G with
    | none => direct
    | some P => { direct with parameter := ⟨max direct.parameter.lo P.lo,
        min direct.parameter.hi P.hi⟩ }

theorem replayScalarStateBounds_sound {C : AdamWStepCoefficients bits}
    {B R : ScalarStateBounds bits} {G : DyadicBounds bits}
    {b1 b2 eps decay rate g : ℝ} {s : ScalarState}
    (hC : C.Encloses b1 b2 eps decay rate s.clock) (hB : B.Encloses s) (hG : G.Holds g)
    (hb2 : 0 ≤ b2) (hb2' : b2 < 1) (hv : 0 ≤ s.variance)
    (h : replayScalarStateBounds C B G = some R) :
    R.Encloses (scalarNativeStep b1 b2 eps decay rate s g) := by
  cases hDirect : scalarStateStepBounds C B G with
  | none => simp [replayScalarStateBounds, hDirect] at h
  | some direct =>
    have hD := scalarStateStepBounds_sound hC hB hG hb2 hb2' hv hDirect
    cases hCentered : centeredParameterBounds C B G with
    | none =>
      simp only [replayScalarStateBounds, hDirect, hCentered, Option.map_some,
        Option.some.injEq] at h
      subst R
      exact hD
    | some P =>
      simp only [replayScalarStateBounds, hDirect, hCentered, Option.map_some,
        Option.some.injEq] at h
      subst R
      have hP := centeredParameterBounds_sound hC hB hG hb2 hb2' hv hCentered
      refine ⟨?_, hD.2⟩
      change ((max direct.parameter.lo P.lo : ℤ) : ℝ) ≤ _ ∧
        _ ≤ ((min direct.parameter.hi P.hi : ℤ) : ℝ)
      push_cast
      exact ⟨max_le hD.1.1 hP.1, le_min hD.1.2 hP.2⟩

example :
    let point := fun x => DyadicBounds.exact x 1
    ((centeredGradientDirectionBounds (point 0) (point 1) (point 0) (point 1) (point 1)
      (point 1)).map fun b => (b.lo, b.hi)) = some (0, 1) := by decide +kernel

example :
    let point := fun x => DyadicBounds.exact x 1
    let C : AdamWStepCoefficients 1 :=
      ⟨point 0, point 0, point 1, point 0, point 1, point 1, point 1⟩
    let B : ScalarStateBounds 1 := ⟨point 1, point 0, point 0⟩
    ((replayScalarStateBounds C B (point 1)).map fun s =>
      (s.parameter.lo, s.parameter.hi)) = some (1, 2) := by decide +kernel

end Transformer.Rotate90.CapriMini
