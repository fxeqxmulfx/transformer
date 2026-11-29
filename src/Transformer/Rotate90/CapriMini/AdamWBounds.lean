module

public import Transformer.Rotate90.CapriMini.Bounds
public import Transformer.Grokking.AdamW.ScalarRecurrence

/-!
# Preserving AdamW's shared gradient in interval calculations

The capri-mini WSD run in `experiments/rotate90_analytic/README.md` uses
ordinary AdamW. The first update admits an interval calculation using
the monotonicity of the bias-corrected scalar direction. For subsequent
updates an exact centered identity factors the two occurrences of the
same current gradient and retains the previous buffers and clock.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMini

open Transformer.Grokking.AdamW

private theorem initial_direction_mono {eps : ℝ} (he : 0 < eps) :
    Monotone (fun g : ℝ => g / (|g| + eps)) := by
  intro x y hxy
  have hx : 0 < |x| + eps := add_pos_of_nonneg_of_pos (abs_nonneg _) he
  have hy : 0 < |y| + eps := add_pos_of_nonneg_of_pos (abs_nonneg _) he
  by_cases h0 : 0 ≤ x
  · rw [div_le_div_iff₀ hx hy, abs_of_nonneg h0, abs_of_nonneg (h0.trans hxy)]
    nlinarith [mul_nonneg (sub_nonneg.mpr hxy) he.le]
  · have hx0 : x ≤ 0 := le_of_not_ge h0
    by_cases hy0 : y ≤ 0
    · rw [div_le_div_iff₀ hx hy, abs_of_nonpos hx0, abs_of_nonpos hy0]
      nlinarith [mul_nonneg (sub_nonneg.mpr hxy) he.le]
    · exact (div_nonpos_of_nonpos_of_nonneg hx0 hx.le).trans
        (div_nonneg (le_of_not_ge hy0) hy.le)

/-- An integer-grid point, before scaling back to real units. -/
def DyadicBounds.point (k : ℤ) (bits : ℕ := 40) : DyadicBounds bits := ⟨k, k⟩

theorem DyadicBounds.point_sound {bits : ℕ} (k : ℤ) :
    (point k bits).Holds ((k : ℝ) / (scaleAt bits : ℝ)) := by
  have e : (scaleAt bits : ℝ) * ((k : ℝ) / (scaleAt bits : ℝ)) = k := by
    field_simp [(DyadicBounds.scaleAt_pos bits).ne']
  simp [Holds, point, e]

/-- Evaluate the normalized initial gradient at one exact grid point. -/
def initialDirectionAt {bits : ℕ} (eps : DyadicBounds bits) (k : ℤ) : Option (DyadicBounds bits) :=
  let denom := (DyadicBounds.point |k| bits).add eps
  if 0 < denom.lo then some ((DyadicBounds.point k bits).mul denom.recip) else none

private theorem initialDirectionAt_sound {bits : ℕ} {eps : DyadicBounds bits} {e : ℝ} {k : ℤ}
    {result : DyadicBounds bits} (he : eps.Holds e) (h : initialDirectionAt eps k = some result) :
    result.Holds (((k : ℝ) / (DyadicBounds.scaleAt bits : ℝ)) /
      (|(k : ℝ) / (DyadicBounds.scaleAt bits : ℝ)| + e)) := by
  let denom := (DyadicBounds.point |k| bits).add eps
  have hden : denom.Holds (|(k : ℝ) / (DyadicBounds.scaleAt bits : ℝ)| + e) := by
    apply DyadicBounds.add_sound _ he
    simpa only [abs_div, abs_of_pos (DyadicBounds.scaleAt_pos bits), Int.cast_abs] using
      DyadicBounds.point_sound |k|
  change (if 0 < denom.lo then some ((DyadicBounds.point k bits).mul denom.recip) else none) =
    some result at h
  by_cases hlo : 0 < denom.lo
  · simp only [ite_eq_left hlo, Option.some.injEq] at h
    subst result
    rw [div_eq_mul_inv]
    exact DyadicBounds.mul_sound (DyadicBounds.point_sound k) (DyadicBounds.recip_sound hden hlo)
  · simp [hlo] at h

/-- Enclose the first direction by evaluating only the endpoints of the
gradient enclosure, using the same gradient in both moments. -/
def initialDirectionBounds {bits : ℕ} (eps g : DyadicBounds bits) : Option (DyadicBounds bits) := do
  let l ← initialDirectionAt eps g.lo
  let u ← initialDirectionAt eps g.hi
  return ⟨l.lo, u.hi⟩

theorem initialDirectionBounds_sound {bits : ℕ} {eps g result : DyadicBounds bits} {e x : ℝ}
    (he : eps.Holds e) (he0 : 0 < e) (hg : g.Holds x)
    (h : initialDirectionBounds eps g = some result) :
    result.Holds (x / (|x| + e)) := by
  unfold initialDirectionBounds at h
  cases hl : initialDirectionAt eps g.lo with
  | none => simp [hl] at h
  | some l =>
    cases hu : initialDirectionAt eps g.hi with
    | none => simp [hl, hu] at h
    | some u =>
      simp [hl, hu] at h
      subst result
      have lower : (g.lo : ℝ) / (DyadicBounds.scaleAt bits : ℝ) ≤ x :=
        (div_le_iff₀ (DyadicBounds.scaleAt_pos bits)).mpr (by simpa [mul_comm] using hg.1)
      have upper : x ≤ (g.hi : ℝ) / (DyadicBounds.scaleAt bits : ℝ) :=
        (le_div_iff₀ (DyadicBounds.scaleAt_pos bits)).mpr (by simpa [mul_comm] using hg.2)
      have hp := initial_direction_mono he0
      exact ⟨(initialDirectionAt_sound he hl).1.trans
          (mul_le_mul_of_nonneg_left (hp lower) (DyadicBounds.scaleAt_pos bits).le),
        (mul_le_mul_of_nonneg_left (hp upper) (DyadicBounds.scaleAt_pos bits).le).trans
          (initialDirectionAt_sound he hu).2⟩

example : (initialDirectionBounds (.exact 1 40) (.exact 3)).isSome = true := by decide

/-- The actual initial parameter enclosure, with decoupled weight decay. -/
def initialParameterBounds {bits : ℕ} (eps decay rate p g : DyadicBounds bits) : Option (DyadicBounds bits) := do
  let d ← initialDirectionBounds eps g
  let shrink := (DyadicBounds.exact 1 bits).add (rate.mul decay).neg
  return (shrink.mul p).add (rate.mul d).neg

/-- A first update of the exact real capri-mini AdamW recurrence is
inside the calculated parameter interval. -/
theorem initialParameterBounds_sound {bits : ℕ} {b1 b2 eps decay rate p g : ℝ}
    {E D R P G result : DyadicBounds bits} (hb1 : b1 ≠ 1) (hb2 : b2 ≠ 1)
    (he0 : 0 < eps) (he : E.Holds eps) (hd : D.Holds decay) (hr : R.Holds rate)
    (hp : P.Holds p) (hg : G.Holds g)
    (h : initialParameterBounds E D R P G = some result) :
    result.Holds (scalarNativeStep b1 b2 eps decay rate (seededScalarState p) g).parameter := by
  unfold initialParameterBounds at h
  cases hc : initialDirectionBounds E G with
  | none => simp [hc] at h
  | some c =>
    simp [hc] at h
    subst result
    rw [scalar_native_first_parameter, firstUpdate, firstDirection_eq _ _ _ _ hb1 hb2]
    have hOne : (DyadicBounds.exact 1 bits).Holds (1 : ℝ) := by
      simpa using DyadicBounds.exact_sound 1 bits
    rw [sub_eq_add_neg (1 : ℝ), sub_eq_add_neg]
    exact DyadicBounds.add_sound
      (DyadicBounds.mul_sound (DyadicBounds.add_sound hOne
        (DyadicBounds.neg_sound (DyadicBounds.mul_sound hr hd))) hp)
      (DyadicBounds.neg_sound (DyadicBounds.mul_sound hr (initialDirectionBounds_sound he he0 hg hc)))

example : (initialParameterBounds (.exact 1 40) (.exact 0) (.exact 1) (.exact 2) (.exact 3)).isSome =
    true := by decide

/-- The direction with the bias corrections distributed through the two
moments. The coefficients of the shared current gradient are explicit. -/
theorem scalar_direction_affine (b1 b2 eps : ℝ) (s : ScalarState) (g : ℝ) :
    nextBufferDirection b1 b2 eps s.moment s.variance g s.clock =
      (b1 * s.moment / (1 - b1 ^ (s.clock + 1)) +
        ((1 - b1) / (1 - b1 ^ (s.clock + 1))) * g) /
      (Real.sqrt (b2 * s.variance / (1 - b2 ^ (s.clock + 1)) +
        ((1 - b2) / (1 - b2 ^ (s.clock + 1))) * g ^ 2) + eps) := by
  unfold nextBufferDirection
  simp only [add_div, div_mul_eq_mul_div]

/-- The centered identity for one AdamW coordinate. The same change in
gradient is factored outside the difference of the normalized directions. -/
theorem scalar_direction_centered (a a₀ b c c₀ d eps g g₀ : ℝ)
    (hc : 0 ≤ c + d * g ^ 2) (hc₀ : 0 ≤ c₀ + d * g₀ ^ 2) (he : 0 < eps)
    (hs : 0 < Real.sqrt (c + d * g ^ 2) + Real.sqrt (c₀ + d * g₀ ^ 2)) :
    let r := Real.sqrt (c + d * g ^ 2)
    let r₀ := Real.sqrt (c₀ + d * g₀ ^ 2)
    let f₀ := (a₀ + b * g₀) / (r₀ + eps)
    let k := f₀ / (r + r₀)
    (a + b * g) / (r + eps) =
      f₀ + (a - a₀ - k * (c - c₀) + (b - k * d * (g + g₀)) * (g - g₀)) / (r + eps) := by
  dsimp only
  let r := Real.sqrt (c + d * g ^ 2)
  let r₀ := Real.sqrt (c₀ + d * g₀ ^ 2)
  let f₀ := (a₀ + b * g₀) / (r₀ + eps)
  let k := f₀ / (r + r₀)
  change (a + b * g) / (r + eps) =
    f₀ + (a - a₀ - k * (c - c₀) + (b - k * d * (g + g₀)) * (g - g₀)) / (r + eps)
  have hp : 0 < r + eps := add_pos_of_nonneg_of_pos (Real.sqrt_nonneg _) he
  have hp₀ : 0 < r₀ + eps := add_pos_of_nonneg_of_pos (Real.sqrt_nonneg _) he
  have hf : f₀ * (r₀ + eps) = a₀ + b * g₀ := div_mul_cancel₀ _ hp₀.ne'
  have hk : k * (r + r₀) = f₀ := div_mul_cancel₀ _ hs.ne'
  have diff : (r - r₀) * (r + r₀) = c - c₀ + d * (g + g₀) * (g - g₀) := by
    nlinarith [Real.sq_sqrt hc, Real.sq_sqrt hc₀]
  have hterm : k * (c - c₀ + d * (g + g₀) * (g - g₀)) = f₀ * (r - r₀) := by
    rw [← diff, mul_comm (r - r₀), ← mul_assoc, hk]
  apply mul_right_cancel₀ hp.ne'
  rw [div_mul_cancel₀ _ hp.ne', add_mul, div_mul_cancel₀ _ hp.ne']
  nlinarith only [hf, hterm]

example : (3 : ℝ) / 2 = 1 / 2 + (3 - 1) / 2 := by
  have h := scalar_direction_centered 3 1 0 1 1 0 1 0 0
    (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  simpa only [zero_mul, add_zero, Real.sqrt_one, one_add_one_eq_two,
    sub_self, mul_zero, sub_zero, zero_sub, neg_zero] using h

end Transformer.Rotate90.CapriMini
