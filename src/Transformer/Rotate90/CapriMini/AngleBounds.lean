module

public import Transformer.Rotate90.CapriMini.Bounds
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic

/-!
# Trigonometric enclosures at dyadic fractions of π

The second uniform in the seeded Box–Muller stream is a 24-bit dyadic
fraction. Halving angles from π and applying the addition formulas
evaluates its cosine and sine with directed integer arithmetic.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMini

open DyadicBounds

variable {bits : ℕ}

abbrev Rotation (bits : ℕ) := DyadicBounds bits × DyadicBounds bits

def Encloses (r : Rotation bits) (x : ℝ) : Prop :=
  r.1.Holds (Real.cos x) ∧ r.2.Holds (Real.sin x)

/-- Enclose the rotation at half the angle from its cosine.
The soundness statement uses angles in the first half of the circle. -/
def halveRotation (c : DyadicBounds bits) : Rotation bits :=
  let one := exact 1 bits
  (((one.add c).divNat 2).sqrt, ((one.add c.neg).divNat 2).sqrt)

private theorem halveRotation_sound {c : DyadicBounds bits} {x : ℝ}
    (hc : c.Holds (Real.cos x)) (hl : 0 ≤ x) (hr : x ≤ Real.pi) :
    Encloses (halveRotation c) (x / 2) := by
  have hOne : (exact 1 bits).Holds (1 : ℝ) := by simpa using exact_sound 1 bits
  have hPos : (0 : ℝ) ≤ Real.pi := Real.pi_pos.le
  constructor
  · rw [Real.cos_half (by linarith) hr]
    apply sqrt_sound
    · exact divNat_sound (add_sound hOne hc) (by decide : 0 < 2)
    · have hc1 := Real.neg_one_le_cos (x := x)
      linarith
  · rw [Real.sin_half_eq_sqrt hl (by linarith)]
    apply sqrt_sound
    · simpa only [sub_eq_add_neg, Nat.cast_ofNat] using
        (divNat_sound (add_sound hOne (neg_sound hc)) (by decide : 0 < 2))
    · have hc1 := Real.cos_le_one (x := x)
      linarith

def addRotations (r s : Rotation bits) : Rotation bits :=
  ((r.1.mul s.1).add (r.2.mul s.2).neg, (r.2.mul s.1).add (r.1.mul s.2))

private theorem addRotations_sound {r s : Rotation bits} {x y : ℝ}
    (hr : Encloses r x) (hs : Encloses s y) :
    Encloses (addRotations r s) (x + y) := by
  constructor
  · rw [Real.cos_add, sub_eq_add_neg]
    exact add_sound (mul_sound hr.1 hs.1) (neg_sound (mul_sound hr.2 hs.2))
  · rw [Real.sin_add]
    exact add_sound (mul_sound hr.2 hs.1) (mul_sound hr.1 hs.2)

def baseRotation (bits k : ℕ) : Rotation bits :=
  (exact ((-1 : ℤ)^(k % 2)) bits, exact 0 bits)

private theorem baseRotation_sound (bits k : ℕ) :
    Encloses (baseRotation bits k) ((k : ℝ) * Real.pi) := by
  constructor
  · rw [Real.cos_nat_mul_pi, neg_one_pow_eq_pow_mod_two]
    simpa only [baseRotation, Int.cast_pow, Int.cast_neg, Int.cast_one] using
      exact_sound ((-1 : ℤ)^(k % 2)) bits
  · rw [Real.sin_nat_mul_pi]
    simpa only [baseRotation, Int.cast_zero] using exact_sound 0 bits

/-- Compute the unit angle and the requested multiple in one recursion.
Removing the least significant bit of the numerator advances one level
towards the rotation at π. -/
def dyadicRotations (bits : ℕ) : ℕ → ℕ → Rotation bits × Rotation bits
  | 0, k => (baseRotation bits 1, baseRotation bits k)
  | n + 1, k =>
    let (unit, angle) := dyadicRotations bits n (k / 2)
    let half := halveRotation unit.1
    (half, if k % 2 = 0 then angle else addRotations angle half)

theorem dyadicRotations_sound (bits n k : ℕ) :
    Encloses (dyadicRotations bits n k).1 (Real.pi / 2^n) ∧
      Encloses (dyadicRotations bits n k).2 ((k : ℝ) * (Real.pi / 2^n)) := by
  induction n generalizing k with
  | zero =>
    constructor
    · simpa only [dyadicRotations, Nat.cast_one, one_mul, pow_zero, div_one] using
        baseRotation_sound bits 1
    · simpa only [dyadicRotations, pow_zero, div_one] using baseRotation_sound bits k
  | succ n ih =>
    let x := Real.pi / (2 : ℝ)^n
    have hx0 : 0 ≤ x := div_nonneg Real.pi_pos.le (by positivity)
    have hxπ : x ≤ Real.pi := by
      dsimp only [x]
      exact div_le_self Real.pi_pos.le (one_le_pow₀ (by norm_num))
    have half : x / 2 = Real.pi / (2 : ℝ)^(n+1) := by
      unfold x
      rw [pow_succ, div_div]
    have h := ih (k / 2)
    have hu := halveRotation_sound h.1.1 hx0 hxπ
    dsimp only [dyadicRotations]
    constructor
    · exact half ▸ hu
    · rw [← half]
      have hk : (k : ℝ) = 2 * ((k / 2 : ℕ) : ℝ) + (k % 2 : ℕ) := by
        exact_mod_cast (show k = 2 * (k / 2) + k % 2 by omega)
      by_cases he : k % 2 = 0
      · rw [ite_eq_left he, hk, he, Nat.cast_zero, add_zero]
        convert h.2 using 1; ring
      · have ho : k % 2 = 1 := by omega
        rw [ite_eq_right he, hk, ho, Nat.cast_one]
        convert addRotations_sound h.2 hu using 1; ring

/-- Cache the unit rotations from the smallest requested angle up to π/2. -/
def dyadicUnitRotations (bits : ℕ) : ℕ → Rotation bits × List (Rotation bits)
  | 0 => (baseRotation bits 1, [])
  | n + 1 =>
    let (unit, earlier) := dyadicUnitRotations bits n
    let half := halveRotation unit.1
    (half, half :: earlier)

def dyadicRotationFromUnits (bits : ℕ) : List (Rotation bits) → ℕ → Rotation bits
  | [], k => baseRotation bits k
  | unit :: earlier, k =>
    let angle := dyadicRotationFromUnits bits earlier (k / 2)
    if k % 2 = 0 then angle else addRotations angle unit

theorem dyadicRotations_eq_fromUnits (bits n k : ℕ) :
    let cached := dyadicUnitRotations bits n
    dyadicRotations bits n k = (cached.1, dyadicRotationFromUnits bits cached.2 k) := by
  induction n generalizing k with
  | zero => rfl
  | succ n ih =>
    simp only [dyadicRotations, ih, dyadicUnitRotations, dyadicRotationFromUnits]

/-- Directed cosine and sine of the angle used by the seeded RNG. -/
def uniformAngleBounds (bits k : ℕ) : DyadicBounds bits × DyadicBounds bits :=
  dyadicRotationFromUnits bits (dyadicUnitRotations bits 23).2 k

theorem uniformAngleBounds_sound (bits k : ℕ) :
    (uniformAngleBounds bits k).1.Holds (Real.cos (2 * Real.pi * ((k : ℝ) / 2^24))) ∧
      (uniformAngleBounds bits k).2.Holds (Real.sin (2 * Real.pi * ((k : ℝ) / 2^24))) := by
  have h : 2 * Real.pi * ((k : ℝ) / 2^24) = (k : ℝ) * (Real.pi / 2^23) := by ring
  rw [h]
  rw [show uniformAngleBounds bits k = (dyadicRotations bits 23 k).2 by
    rw [dyadicRotations_eq_fromUnits]; rfl]
  exact (dyadicRotations_sound bits 23 k).2

example :
    (uniformAngleBounds 128 4194304).2.Holds (Real.sin (2 * Real.pi * ((4194304 : ℝ) / 2^24))) :=
  (uniformAngleBounds_sound 128 4194304).2

end Transformer.Rotate90.CapriMini
