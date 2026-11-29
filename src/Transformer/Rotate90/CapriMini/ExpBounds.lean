module

public import Transformer.Rotate90.CapriMini.Bounds
public import Mathlib.Analysis.Complex.Exponential

/-!
# Outward enclosures for the exponential at arbitrary dyadic precision

The full-vocabulary loss in `CapriMini.Gradient` uses real exponentials.
Evaluate their Taylor polynomials by the Horner recurrence
`Real.expNear_succ`. At arguments of magnitude at most one the remainder
is bounded by twice the reciprocal factorial. Range reduction divides the
argument by a power of two and the result is recovered by repeated squaring.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMini.DyadicBounds

variable {bits : ℕ}

/-- A dyadic interval for the finite Taylor recurrence with a supplied tail. -/
def expNearBounds (x : DyadicBounds bits) : ℕ → DyadicBounds bits → DyadicBounds bits
  | 0, tail => tail
  | n + 1, tail => expNearBounds x n
      ((exact 1 bits).add ((x.divNat (n + 1)).mul tail))

theorem expNearBounds_sound {X T : DyadicBounds bits} {x tail : ℝ}
    (hx : X.Holds x) (ht : T.Holds tail) (n : ℕ) :
    (expNearBounds X n T).Holds (Real.expNear n x tail) := by
  induction n generalizing T tail with
  | zero => simpa only [expNearBounds, Real.expNear_zero] using ht
  | succ n ih =>
    rw [expNearBounds, Real.expNear_succ]
    apply ih
    have hone : (exact 1 bits).Holds (1 : ℝ) := by simpa using exact_sound 1 bits
    exact add_sound hone (mul_sound (by simpa using divNat_sound hx (Nat.succ_pos n)) ht)

/-- Outward Taylor evaluation on the small interval. The last term
is a symmetric bound on the omitted series. -/
def expSmallBounds (x : DyadicBounds bits) (terms : ℕ) : DyadicBounds bits :=
  let polynomial := expNearBounds x terms (exact 0 bits)
  polynomial.widen (rational 2 terms.factorial bits)

theorem expSmallBounds_sound {X : DyadicBounds bits} {x : ℝ}
    (hx : X.Holds x) (hsmall : |x| ≤ 1) {terms : ℕ} (hterms : 0 < terms) :
    (expSmallBounds X terms).Holds (Real.exp x) := by
  let p := Real.expNear terms x 0
  have hz : (exact 0 bits).Holds (0 : ℝ) := by simpa using exact_sound 0 bits
  have hpoly := expNearBounds_sound hx hz terms
  have hfact : 0 < (terms.factorial : ℝ) := by exact_mod_cast Nat.factorial_pos terms
  have hn : 0 < (terms : ℝ) := by exact_mod_cast hterms
  have hn₁ : (1 : ℝ) ≤ terms := by exact_mod_cast hterms
  have hb : (terms.succ : ℝ) / ((terms.factorial : ℝ) * terms) ≤
      2 / (terms.factorial : ℝ) := by
    rw [div_le_div_iff₀ (mul_pos hfact hn) hfact, Nat.cast_succ]
    nlinarith [mul_nonneg (sub_nonneg.mpr hn₁) hfact.le]
  have hb0 : 0 ≤ (terms.succ : ℝ) / ((terms.factorial : ℝ) * terms) := by positivity
  have harr := pow_le_one₀ (abs_nonneg x) hsmall (n := terms)
  have herror : |Real.exp x - p| ≤ 2 / (terms.factorial : ℝ) := by
    have h : |Real.exp x - p| ≤
        |x| ^ terms * ((terms.succ : ℝ) / ((terms.factorial : ℝ) * terms)) := by
      simpa [p, Real.expNear] using Real.exp_bound hsmall hterms
    have hunit : |x| ^ terms * ((terms.succ : ℝ) / ((terms.factorial : ℝ) * terms)) ≤
        (terms.succ : ℝ) / ((terms.factorial : ℝ) * terms) := by
      simpa using mul_le_mul_of_nonneg_right harr hb0
    exact h.trans (hunit.trans hb)
  have h2 : (rational 2 terms.factorial bits).Holds (2 / (terms.factorial : ℝ)) := by
    simpa using rational_sound 2 terms.factorial (by exact_mod_cast Nat.factorial_pos terms) bits
  exact widen_sound hpoly h2 herror

/-- Reconstruct the exponential after halving its argument. -/
def expSquares : ℕ → DyadicBounds bits → DyadicBounds bits
  | 0, z => z
  | n + 1, z => expSquares n (z.mul z)

theorem expSquares_sound {z : DyadicBounds bits} {x : ℝ}
    (hz : z.Holds (Real.exp x)) (n : ℕ) :
    (expSquares n z).Holds (Real.exp ((2 : ℝ)^n * x)) := by
  induction n generalizing z x with
  | zero => simpa [expSquares] using hz
  | succ n ih =>
    have h : (z.mul z).Holds (Real.exp (x + x)) := by
      rw [Real.exp_add]
      exact mul_sound hz hz
    have e : (2 : ℝ)^(n+1) * x = (2 : ℝ)^n * (x + x) := by rw [pow_succ]; ring
    rw [expSquares, e]
    exact ih h

/-- An explicit range-reduction check keeps the Taylor argument in
[-1,1]. Successful output encloses the real exponential on any dyadic grid. -/
def expBounds (x : DyadicBounds bits) (terms halvings : ℕ) : Option (DyadicBounds bits) :=
  let small := x.divNat (2 ^ halvings)
  let scale := scaleAt bits
  if 0 < terms ∧ -scale ≤ small.lo ∧ small.hi ≤ scale then
    some (expSquares halvings (expSmallBounds small terms))
  else none

theorem expBounds_sound {X Y : DyadicBounds bits} {x : ℝ} {terms halvings : ℕ}
    (hx : X.Holds x) (h : expBounds X terms halvings = some Y) :
    Y.Holds (Real.exp x) := by
  let small := X.divNat (2 ^ halvings)
  have hdiv : small.Holds (x / (2 : ℝ)^halvings) := by
    simpa using divNat_sound hx (show 0 < (2 : ℕ)^halvings by positivity)
  have hs : 0 < ((scaleAt bits : ℤ) : ℝ) := scaleAt_pos bits
  unfold expBounds at h
  by_cases hb : 0 < terms ∧ -(scaleAt bits) ≤ small.lo ∧ small.hi ≤ scaleAt bits
  · rw [ite_eq_left hb] at h
    injection h with h
    subst Y
    have hl : -(scaleAt bits : ℝ) ≤ (small.lo : ℝ) := by exact_mod_cast hb.2.1
    have hu : (small.hi : ℝ) ≤ (scaleAt bits : ℝ) := by exact_mod_cast hb.2.2
    have hsmall : |x / (2 : ℝ)^halvings| ≤ 1 := by
      apply abs_le.2
      constructor
      · apply le_of_mul_le_mul_left _ hs
        simpa using hl.trans hdiv.1
      · apply le_of_mul_le_mul_left _ hs
        simpa using hdiv.2.trans hu
    have hout := expSquares_sound (expSmallBounds_sound hdiv hsmall hb.1) halvings
    rwa [show (2 : ℝ)^halvings * (x / (2 : ℝ)^halvings) = x by
      field_simp] at hout
  · simp [small, hb] at h

def adaptiveHalvings (x : DyadicBounds bits) (minimum : ℕ) : ℕ :=
  let magnitude := max x.lo.natAbs x.hi.natAbs
  if magnitude ≤ 2 ^ (bits + minimum) then minimum else magnitude.log2 + 1 - bits

private theorem adaptiveHalvings_large_enough (x : DyadicBounds bits) (minimum : ℕ) :
    max x.lo.natAbs x.hi.natAbs ≤ 2 ^ (bits + adaptiveHalvings x minimum) := by
  let r := max x.lo.natAbs x.hi.natAbs
  change r ≤ 2 ^ (bits + if r ≤ 2 ^ (bits + minimum) then minimum else r.log2 + 1 - bits)
  split
  · assumption
  · rename_i h
    have hr : r ≠ 0 := by intro he; simp [he] at h
    have hPow : r < 2 ^ (r.log2 + 1) := (Nat.log2_lt hr).mp (Nat.lt_succ_self _)
    exact hPow.le.trans (Nat.pow_le_pow_right (by decide) (by omega))

/-- Use the requested range reduction whenever it already bounds both endpoints. -/
def expAdaptiveBounds (x : DyadicBounds bits) (terms halvings : ℕ) : Option (DyadicBounds bits) :=
  expBounds x terms (adaptiveHalvings x halvings)

theorem expAdaptiveBounds_sound {X Y : DyadicBounds bits} {x : ℝ} {terms halvings : ℕ}
    (hx : X.Holds x) (h : expAdaptiveBounds X terms halvings = some Y) : Y.Holds (Real.exp x) :=
  expBounds_sound hx h

theorem expAdaptiveBounds_isSome (X : DyadicBounds bits) (terms halvings : ℕ) (hTerm : 0 < terms) :
    (expAdaptiveBounds X terms halvings).isSome = true := by
  let n := adaptiveHalvings X halvings
  let d : ℕ := 2 ^ n
  have hd : (0 : ℤ) < d := by dsimp only [d]; positivity
  have hLimit (z : ℤ) (hz : z.natAbs ≤ max X.lo.natAbs X.hi.natAbs) :
      (z.natAbs : ℤ) ≤ scaleAt bits * d := by
    have h := hz.trans (adaptiveHalvings_large_enough X halvings)
    rw [pow_add] at h
    have hCast := Int.ofNat_le.mpr h
    simpa [scaleAt, d, n] using hCast
  have hlo : -(scaleAt bits) ≤ X.lo / (d : ℤ) := by
    apply (Int.le_ediv_iff_mul_le hd).2
    rw [neg_mul]
    have h := hLimit X.lo (le_max_left _ _)
    have hn : -X.lo ≤ (X.lo.natAbs : ℤ) := by simpa only [Int.natAbs_neg] using (Int.le_natAbs (a := -X.lo))
    linarith only [h, hn]
  have hhi : ceilDiv X.hi (d : ℤ) ≤ scaleAt bits := by
    unfold ceilDiv
    rw [neg_le]
    apply (Int.le_ediv_iff_mul_le hd).2
    rw [neg_mul]
    linarith only [hLimit X.hi (le_max_right _ _), Int.le_natAbs (a := X.hi)]
  change ((if 0 < terms ∧ -(scaleAt bits) ≤ X.lo / (d : ℤ) ∧
    ceilDiv X.hi (d : ℤ) ≤ scaleAt bits then some _ else none).isSome = true)
  rw [ite_eq_left ⟨hTerm, hlo, hhi⟩]
  rfl

example : (expAdaptiveBounds (exact (-350) 96) 30 5).isSome = true := by
  exact expAdaptiveBounds_isSome _ _ _ (by decide)

example : (expBounds (exact (-8) 128) 48 4).isSome = true := by decide

end Transformer.Rotate90.CapriMini.DyadicBounds
