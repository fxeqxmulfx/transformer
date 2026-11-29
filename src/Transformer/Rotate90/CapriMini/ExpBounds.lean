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

example : (expBounds (exact (-8) 128) 48 4).isSome = true := by decide

end Transformer.Rotate90.CapriMini.DyadicBounds
