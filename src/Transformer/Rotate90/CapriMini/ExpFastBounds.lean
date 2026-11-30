module

public import Transformer.Rotate90.CapriMini.ExpBounds

/-!
# Range reduction for high-precision capri-mini exponentials

Bound the Taylor remainder using the reduced argument's magnitude. The
checker can trade additional squarings for fewer Taylor terms. It evaluates
on a finer dyadic grid so the squarings amplify only guard-bit rounding.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMini.DyadicBounds

variable {bits : ℕ}

def expSmallRadiusBounds (X : DyadicBounds bits) (terms order : ℕ) : DyadicBounds bits :=
  let polynomial := expNearBounds X terms (exact 0 bits)
  polynomial.widen (rational 2 (terms.factorial * (2 : ℤ) ^ (order * terms)) bits)

private theorem expSmallPower_sound {X : DyadicBounds bits} {x : ℝ} {terms order : ℕ}
    (hx : X.Holds x) (hsmall : |x| ≤ 1 / (2 : ℝ) ^ order) (hterms : 0 < terms) :
    (expSmallRadiusBounds X terms order).Holds (Real.exp x) := by
  let p := Real.expNear terms x 0
  have hz : (exact 0 bits).Holds (0 : ℝ) := by simpa using exact_sound 0 bits
  have hp := expNearBounds_sound hx hz terms
  have hunit : 1 / (2 : ℝ) ^ order ≤ 1 := (div_le_iff₀ (by positivity)).2 (by
    simp only [one_mul]
    exact one_le_pow₀ (by norm_num))
  have herr : |Real.exp x - p| ≤ 2 / ((terms.factorial : ℝ) * (2 : ℝ) ^ (order * terms)) := by
    calc
      |Real.exp x - p| ≤ |x| ^ terms * (2 / (terms.factorial : ℝ)) :=
        expNear_remainder_le (hsmall.trans hunit) hterms
      _ ≤ (1 / (2 : ℝ) ^ order) ^ terms * (2 / (terms.factorial : ℝ)) :=
        mul_le_mul_of_nonneg_right (pow_le_pow_left₀ (abs_nonneg x) hsmall _) (by positivity)
      _ = _ := by rw [div_pow, one_pow, ← pow_mul]; ring
  have herrBound := rational_sound 2 ((terms.factorial : ℤ) * (2 : ℤ) ^ (order * terms))
    (by positivity) bits
  simp only [Int.cast_ofNat, Int.cast_mul, Int.cast_natCast, Int.cast_pow] at herrBound
  exact widen_sound hp herrBound herr

def expBoundsWithRadius (X : DyadicBounds bits) (terms halvings order : ℕ) : Option (DyadicBounds bits) :=
  let small := X.divPow2 halvings
  let radius := scaleAt (bits - order)
  if order ≤ bits ∧ 0 < terms ∧ -radius ≤ small.lo ∧ small.hi ≤ radius then
    some (expSquares halvings (expSmallRadiusBounds small terms order))
  else none

private theorem expWithPower_sound {X Y : DyadicBounds bits} {x : ℝ} {terms halvings order : ℕ}
    (hx : X.Holds x) (h : expBoundsWithRadius X terms halvings order = some Y) :
    Y.Holds (Real.exp x) := by
  let small := X.divPow2 halvings
  let radius := scaleAt (bits - order)
  change (if order ≤ bits ∧ 0 < terms ∧ -radius ≤ small.lo ∧ small.hi ≤ radius then
    some _ else none) = some Y at h
  split at h
  · rename_i hr
    obtain rfl := Option.some.inj h
    have hscale : (radius : ℝ) = (scaleAt bits : ℝ) * (1 / (2 : ℝ) ^ order) := by
      have hs : scaleAt bits = radius * (2 : ℤ)^order := by
        show scaleAt bits = scaleAt (bits - order) * (2 : ℤ)^order
        rw [scaleAt, scaleAt, ← pow_add, Nat.sub_add_cancel hr.1]
      rw [hs, Int.cast_mul, Int.cast_pow, Int.cast_ofNat]
      field_simp
    have hdiv : small.Holds (x / (2 : ℝ)^halvings) := by
      simpa [small, divPow2_eq_divNat] using divNat_sound hx (show 0 < (2 : ℕ)^halvings by positivity)
    have hlo : -(radius : ℝ) ≤ (small.lo : ℝ) := by exact_mod_cast hr.2.2.1
    have hhi : (small.hi : ℝ) ≤ (radius : ℝ) := by exact_mod_cast hr.2.2.2
    have hsmall : |x / (2 : ℝ)^halvings| ≤ 1 / (2 : ℝ)^order := by
      apply abs_le.2
      constructor
      · apply le_of_mul_le_mul_left _ (scaleAt_pos bits)
        rw [mul_neg, ← hscale]
        exact hlo.trans hdiv.1
      · apply le_of_mul_le_mul_left _ (scaleAt_pos bits)
        rw [← hscale]
        exact hdiv.2.trans hhi
    have hout := expSquares_sound (expSmallPower_sound hdiv hsmall hr.2.1) halvings
    rwa [show (2 : ℝ)^halvings * (x / (2 : ℝ)^halvings) = x by field_simp] at hout
  · cases h

def padPrecision (X : DyadicBounds bits) (more : ℕ) : DyadicBounds (bits + more) :=
  ⟨X.lo * (2 : ℤ)^more, X.hi * (2 : ℤ)^more⟩

theorem padPrecision_sound {X : DyadicBounds bits} {x : ℝ} (hx : X.Holds x) (more : ℕ) :
    (X.padPrecision more).Holds x := by
  unfold Holds padPrecision at *
  have hg : 0 ≤ (2 : ℝ)^more := by positivity
  rw [show scaleAt (bits + more) = scaleAt bits * (2 : ℤ)^more by simp [scaleAt, pow_add]]
  push_cast
  rw [mul_right_comm ((scaleAt bits : ℤ) : ℝ)]
  exact ⟨mul_le_mul_of_nonneg_right hx.1 hg, mul_le_mul_of_nonneg_right hx.2 hg⟩

def trimPrecision {more : ℕ} (X : DyadicBounds (bits + more)) : DyadicBounds bits :=
  let q := X.divPow2 more
  ⟨q.lo, q.hi⟩

theorem trimPrecision_sound {more : ℕ} {X : DyadicBounds (bits + more)} {x : ℝ} (hx : X.Holds x) :
    (X.trimPrecision : DyadicBounds bits).Holds x := by
  have h : (X.divPow2 more).Holds (x / (2 : ℝ)^more) := by
    simpa [divPow2_eq_divNat] using divNat_sound hx (show 0 < (2 : ℕ)^more by positivity)
  unfold Holds at h ⊢
  have heq : (scaleAt (bits + more) : ℝ) * (x / (2 : ℝ)^more) = (scaleAt bits : ℝ) * x := by
    rw [show scaleAt (bits + more) = scaleAt bits * (2 : ℤ)^more by simp [scaleAt, pow_add]]
    push_cast
    field_simp
  rw [heq] at h
  exact h

def expHighPrecisionBounds (X : DyadicBounds bits) (terms minHalvings : ℕ) : Option (DyadicBounds bits) :=
  let order := bits.sqrt + 1
  let guard := order + 8
  let halves := adaptiveHalvings X minHalvings + order
  (expBoundsWithRadius (X.padPrecision guard) (min terms order) halves order).map (trimPrecision (bits := bits))

private theorem expFast_sound {X Y : DyadicBounds bits} {x : ℝ} {terms halves : ℕ}
    (hx : X.Holds x) (h : expHighPrecisionBounds X terms halves = some Y) :
    Y.Holds (Real.exp x) := by
  let order := bits.sqrt + 1
  let engine := expBoundsWithRadius (X.padPrecision (order + 8)) (min terms order) (adaptiveHalvings X halves + order) order
  change engine.map (trimPrecision (bits := bits)) = some Y at h
  cases he : engine with
  | none => simp [he] at h
  | some E =>
    simp only [he, Option.map_some, Option.some.injEq] at h
    subst Y
    exact trimPrecision_sound (expWithPower_sound (padPrecision_sound hx _) he)

/-- Use the finer grid for high-precision softmax evaluations. If the
range check fails, the adaptive exponential still gives an enclosure. -/
def expReplayBounds (X : DyadicBounds bits) (terms halvings : ℕ) : Option (DyadicBounds bits) :=
  if 1024 ≤ bits then
    match expHighPrecisionBounds X terms halvings with
    | some Y => some Y
    | none => expAdaptiveBounds X terms halvings
  else expAdaptiveBounds X terms halvings

theorem expReplayBounds_sound {X Y : DyadicBounds bits} {x : ℝ} {terms halvings : ℕ}
    (hx : X.Holds x) (h : expReplayBounds X terms halvings = some Y) :
    Y.Holds (Real.exp x) := by
  unfold expReplayBounds at h
  split at h
  · cases he : expHighPrecisionBounds X terms halvings with
    | none => exact expAdaptiveBounds_sound hx (by simpa only [he] using h)
    | some Z =>
      simp only [he, Option.some.injEq] at h
      subst Y
      exact expFast_sound hx he
  · exact expAdaptiveBounds_sound hx h

/-- Reuse a reference exponential when the whole logit difference fits a
range whose linear Taylor remainder is at most one grid unit. -/
def expAroundBounds (X X₀ E₀ : DyadicBounds bits) (terms halvings : ℕ) : Option (DyadicBounds bits) :=
  let delta := X.add X₀.neg
  match expBoundsWithRadius delta 2 0 ((bits + 1) / 2) with
  | some correction => some (E₀.mul correction)
  | none => expReplayBounds X terms halvings

theorem expAroundBounds_sound {X X₀ E₀ E : DyadicBounds bits} {x x₀ : ℝ}
    {terms halvings : ℕ}
    (hX : X.Holds x) (hX₀ : X₀.Holds x₀) (hE₀ : E₀.Holds (Real.exp x₀))
    (h : expAroundBounds X X₀ E₀ terms halvings = some E) :
    E.Holds (Real.exp x) := by
  let delta := X.add X₀.neg
  cases hd : expBoundsWithRadius delta 2 0 ((bits + 1) / 2) with
  | none =>
    have h' : expReplayBounds X terms halvings = some E := by
      simpa only [expAroundBounds, ← show delta = X.add X₀.neg from rfl, hd] using h
    exact expReplayBounds_sound hX h'
  | some correction =>
    simp only [expAroundBounds, ← show delta = X.add X₀.neg from rfl, hd, Option.some.injEq] at h
    subst E
    have hδ : delta.Holds (x - x₀) := by
      rw [sub_eq_add_neg]
      exact add_sound hX (neg_sound hX₀)
    have hCorr := expWithPower_sound hδ hd
    have hExp := mul_sound hE₀ hCorr
    rwa [← Real.exp_add, add_comm x₀, sub_add_cancel] at hExp

set_option maxRecDepth 8192 in
example : ((exact (-350) 4096).expReplayBounds 537 5).isSome = true := by decide +kernel

set_option maxRecDepth 8192 in
example : ((exact 0 4096).expReplayBounds 537 5).any
    (fun bound => decide (bound.hi - bound.lo ≤ 2)) = true := by decide +kernel

end Transformer.Rotate90.CapriMini.DyadicBounds
