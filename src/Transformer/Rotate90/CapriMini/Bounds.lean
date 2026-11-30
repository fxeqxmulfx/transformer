module

public import Mathlib.Analysis.Real.Sqrt
public import Mathlib.Algebra.Order.BigOperators.Group.Finset
public import Mathlib.Tactic
public import Transformer.Rotate90.CapriMini.DyadicProductEndpoints
public import Transformer.Rotate90.CapriMini.IntegerSqrtBounds

/-!
# Dyadic bounds for the capri-mini certificate

The integers in an enclosure represent multiples of 2⁻ᵖ at precision p. Arithmetic
rounds its lower and upper endpoints outwards. The square-root
enclosure uses the integer square root, so the forward certificate
does not depend on the machine's floating-point rounding.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMini

open scoped BigOperators

structure DyadicBounds (bits : ℕ := 40) where
  lo : ℤ
  hi : ℤ
  deriving Inhabited

namespace DyadicBounds


def scaleAt (bits : ℕ) : ℤ := 2 ^ bits

abbrev scale : ℤ := scaleAt 40

theorem scaleAt_pos_int (bits : ℕ) : (0 : ℤ) < scaleAt bits := by
  unfold scaleAt
  positivity

theorem scaleAt_pos (bits : ℕ) : (0 : ℝ) < (scaleAt bits : ℝ) := by
  exact_mod_cast scaleAt_pos_int bits

variable {bits : ℕ}

local notation "S" => scaleAt bits

def Holds (b : DyadicBounds bits) (x : ℝ) : Prop :=
  (b.lo : ℝ) ≤ (S : ℝ) * x ∧ (S : ℝ) * x ≤ (b.hi : ℝ)

def exact (x : ℤ) (bits : ℕ := 40) : DyadicBounds bits :=
  ⟨x * scaleAt bits, x * scaleAt bits⟩

theorem exact_sound (x : ℤ) (bits : ℕ := 40) : (exact x bits).Holds (x : ℝ) := by
  simp [Holds, exact, mul_comm]

/-- An integer-grid point, before scaling back to real units. -/
def point (k : ℤ) (bits : ℕ := 40) : DyadicBounds bits := ⟨k, k⟩

theorem point_sound {bits : ℕ} (k : ℤ) :
    (point k bits).Holds ((k : ℝ) / (scaleAt bits : ℝ)) := by
  have e : (scaleAt bits : ℝ) * ((k : ℝ) / (scaleAt bits : ℝ)) = k := by
    field_simp [(scaleAt_pos bits).ne']
  simp [Holds, point, e]

def ceilDiv (n d : ℤ) : ℤ := -((-n) / d)

private theorem div_bounds (n d : ℤ) (hd : 0 < d) :
    ((n / d : ℤ) : ℝ) ≤ (n : ℝ) / (d : ℝ) ∧
      (n : ℝ) / (d : ℝ) ≤ (ceilDiv n d : ℝ) := by
  have hd' : (0 : ℝ) < (d : ℝ) := by exact_mod_cast hd
  have lower := Int.ediv_mul_le n hd.ne'
  have upper := Int.ediv_mul_le (-n) hd.ne'
  constructor
  · rw [le_div_iff₀ hd']
    exact_mod_cast lower
  · rw [div_le_iff₀ hd']
    have h : n ≤ ceilDiv n d * d := by
      unfold ceilDiv
      rw [Int.neg_mul]
      omega
    exact_mod_cast h

def rational (n d : ℤ) (bits : ℕ := 40) : DyadicBounds bits :=
  ⟨n * scaleAt bits / d, ceilDiv (n * scaleAt bits) d⟩

theorem rational_sound (n d : ℤ) (hd : 0 < d) (bits : ℕ := 40) :
    (rational n d bits).Holds ((n : ℝ) / (d : ℝ)) := by
  simpa only [Holds, rational, Int.cast_mul, mul_div_assoc, mul_comm (n : ℝ)] using
    div_bounds (n * scaleAt bits) d hd

/-- Divide endpoints directly, rounding outwards on the same grid. -/
def divNat (a : DyadicBounds bits) (n : ℕ) : DyadicBounds bits :=
  ⟨a.lo / n, ceilDiv a.hi n⟩

theorem divNat_sound {a : DyadicBounds bits} {x : ℝ} (hx : a.Holds x)
    {n : ℕ} (hn : 0 < n) : (a.divNat n).Holds (x / n) := by
  have hn' : 0 < (n : ℤ) := by exact_mod_cast hn
  have hr : 0 ≤ (n : ℝ) := by positivity
  unfold divNat Holds
  rw [← mul_div_assoc]
  exact ⟨(div_bounds a.lo n hn').1.trans
      (by simpa only [Int.cast_natCast] using div_le_div_of_nonneg_right hx.1 hr),
    (by simpa only [Int.cast_natCast] using
      (div_le_div_of_nonneg_right hx.2 hr).trans (div_bounds a.hi n hn').2)⟩

/-- Divide by a power of two with an arithmetic shift in each rounding direction. -/
def divPow2 (a : DyadicBounds bits) (n : ℕ) : DyadicBounds bits :=
  ⟨a.lo >>> n, -((-a.hi) >>> n)⟩

theorem divPow2_eq_divNat (a : DyadicBounds bits) (n : ℕ) :
    a.divPow2 n = a.divNat (2 ^ n) := by
  simp only [divPow2, divNat, ceilDiv, Int.shiftRight_eq_div_pow]

def add (a b : DyadicBounds bits) : DyadicBounds bits :=
  ⟨a.lo + b.lo, a.hi + b.hi⟩

theorem add_sound {a b : DyadicBounds bits} {x y : ℝ} (hx : a.Holds x) (hy : b.Holds y) :
    (add a b).Holds (x + y) := by
  simpa [Holds, add, mul_add] using ⟨add_le_add hx.1 hy.1, add_le_add hx.2 hy.2⟩

/-- Increase an enclosure by the upper endpoint of a symmetric error. -/
def widen (a error : DyadicBounds bits) : DyadicBounds bits :=
  ⟨a.lo - error.hi, a.hi + error.hi⟩

theorem widen_sound {a e : DyadicBounds bits} {x y error : ℝ}
    (hx : a.Holds x) (he : e.Holds error) (hy : |y - x| ≤ error) :
    (a.widen e).Holds y := by
  have hd := abs_le.1 hy
  have hlo := mul_le_mul_of_nonneg_left hd.1 (scaleAt_pos bits).le
  have hhi := mul_le_mul_of_nonneg_left hd.2 (scaleAt_pos bits).le
  rw [mul_neg, mul_sub] at hlo
  rw [mul_sub] at hhi
  unfold widen Holds
  push_cast
  exact ⟨by linarith [hx.1, he.2, hlo], by linarith [hx.2, he.2, hhi]⟩

def neg (a : DyadicBounds bits) : DyadicBounds bits :=
  ⟨-a.hi, -a.lo⟩

theorem neg_sound {a : DyadicBounds bits} {x : ℝ} (hx : a.Holds x) : (neg a).Holds (-x) := by
  unfold Holds neg
  push_cast
  rw [mul_neg]
  exact ⟨neg_le_neg hx.2, neg_le_neg hx.1⟩

def sumOn {ι : Type*} (s : Finset ι) (v : ι → DyadicBounds bits) : DyadicBounds bits :=
  ⟨∑ i ∈ s, (v i).lo, ∑ i ∈ s, (v i).hi⟩

theorem sumOn_sound {ι : Type*} {s : Finset ι} {v : ι → DyadicBounds bits} {x : ι → ℝ}
    (h : ∀ i ∈ s, (v i).Holds (x i)) : (sumOn s v).Holds (∑ i ∈ s, x i) := by
  simp only [sumOn, Holds, Int.cast_sum, Finset.mul_sum]
  exact ⟨Finset.sum_le_sum fun i hi => (h i hi).1, Finset.sum_le_sum fun i hi => (h i hi).2⟩

def sum {ι : Type*} [Fintype ι] (v : ι → DyadicBounds bits) : DyadicBounds bits :=
  sumOn Finset.univ v

theorem sum_sound {ι : Type*} [Fintype ι] {v : ι → DyadicBounds bits} {x : ι → ℝ}
    (h : ∀ i, (v i).Holds (x i)) : (sum v).Holds (∑ i, x i) := by
  exact sumOn_sound fun i _ => h i

def lowerProduct (a b : DyadicBounds bits) : ℤ :=
  min (min (a.lo * b.lo) (a.lo * b.hi)) (min (a.hi * b.lo) (a.hi * b.hi))

def upperProduct (a b : DyadicBounds bits) : ℤ :=
  max (max (a.lo * b.lo) (a.lo * b.hi)) (max (a.hi * b.lo) (a.hi * b.hi))

/-- Compute the lower and upper product endpoints on the squared grid. -/
def unroundedProduct (a b : DyadicBounds bits) : ℤ × ℤ :=
  signedProductEndpointsUsing (decide (16384 ≤ bits)) a.lo a.hi b.lo b.hi

theorem unroundedProduct_eq_endpoints (a b : DyadicBounds bits) :
    unroundedProduct a b = (lowerProduct a b, upperProduct a b) :=
  signedProductEndpointsUsing_eq _ _ _ _ _

private theorem mul_between {a b c d x y : ℝ} (hx : a ≤ x ∧ x ≤ b) (hy : c ≤ y ∧ y ≤ d) :
    min (min (a * c) (a * d)) (min (b * c) (b * d)) ≤ x * y ∧
      x * y ≤ max (max (a * c) (a * d)) (max (b * c) (b * d)) := by
  constructor
  · by_cases hy0 : 0 ≤ y
    · apply (min_le_left _ _).trans
      apply le_trans _ (mul_le_mul_of_nonneg_right hx.1 hy0)
      by_cases ha : 0 ≤ a
      · exact (min_le_left _ _).trans (mul_le_mul_of_nonneg_left hy.1 ha)
      · exact (min_le_right _ _).trans (mul_le_mul_of_nonpos_left hy.2 (le_of_not_ge ha))
    · apply (min_le_right _ _).trans
      apply le_trans _ (mul_le_mul_of_nonpos_right hx.2 (le_of_not_ge hy0))
      by_cases hb : 0 ≤ b
      · exact (min_le_left _ _).trans (mul_le_mul_of_nonneg_left hy.1 hb)
      · exact (min_le_right _ _).trans (mul_le_mul_of_nonpos_left hy.2 (le_of_not_ge hb))
  · by_cases hy0 : 0 ≤ y
    · apply le_trans (mul_le_mul_of_nonneg_right hx.2 hy0)
      apply le_trans _ (le_max_right _ _)
      by_cases hb : 0 ≤ b
      · exact (mul_le_mul_of_nonneg_left hy.2 hb).trans (le_max_right _ _)
      · exact (mul_le_mul_of_nonpos_left hy.1 (le_of_not_ge hb)).trans (le_max_left _ _)
    · apply le_trans (mul_le_mul_of_nonpos_right hx.1 (le_of_not_ge hy0))
      apply le_trans _ (le_max_left _ _)
      by_cases ha : 0 ≤ a
      · exact (mul_le_mul_of_nonneg_left hy.2 ha).trans (le_max_right _ _)
      · exact (mul_le_mul_of_nonpos_left hy.1 (le_of_not_ge ha)).trans (le_max_left _ _)

theorem productEndpoints_sound {a b : DyadicBounds bits} {x y : ℝ} (hx : a.Holds x) (hy : b.Holds y) :
    (lowerProduct a b : ℝ) ≤ (S : ℝ) * x * ((S : ℝ) * y) ∧
      (S : ℝ) * x * ((S : ℝ) * y) ≤ (upperProduct a b : ℝ) := by
  simpa only [lowerProduct, upperProduct, Int.cast_min, Int.cast_max, Int.cast_mul] using mul_between hx hy

def mul (a b : DyadicBounds bits) : DyadicBounds bits :=
  let (lo, hi) := unroundedProduct a b
  (⟨lo, hi⟩ : DyadicBounds bits).divPow2 bits

theorem mul_eq_div_scale (a b : DyadicBounds bits) :
    a.mul b = ⟨lowerProduct a b / S, ceilDiv (upperProduct a b) S⟩ := by
  simp [mul, unroundedProduct_eq_endpoints, divPow2_eq_divNat, divNat, scaleAt]

theorem mul_sound {a b : DyadicBounds bits} {x y : ℝ} (hx : a.Holds x) (hy : b.Holds y) :
    (mul a b).Holds (x * y) := by
  have hscale : 0 < S := scaleAt_pos_int bits
  have ⟨hlo, hhi⟩ := productEndpoints_sound hx hy
  have e : ((S : ℝ) * x * ((S : ℝ) * y)) / (S : ℝ) = (S : ℝ) * (x * y) := by
    field_simp [(scaleAt_pos bits).ne']
  rw [mul_eq_div_scale]
  unfold Holds
  rw [← e]
  exact ⟨(div_bounds _ _ hscale).1.trans (div_le_div_of_nonneg_right hlo (scaleAt_pos bits).le),
    (div_le_div_of_nonneg_right hhi (scaleAt_pos bits).le).trans (div_bounds _ _ hscale).2⟩

def relu (a : DyadicBounds bits) : DyadicBounds bits := ⟨max 0 a.lo, max 0 a.hi⟩

theorem relu_sound {a : DyadicBounds bits} {x : ℝ} (hx : a.Holds x) :
    a.relu.Holds (max 0 x) := by
  have hmax : (S : ℝ) * max 0 x = max 0 ((S : ℝ) * x) := by
    rcases le_total 0 x with h | h
    · rw [max_eq_right h, max_eq_right (mul_nonneg (scaleAt_pos bits).le h)]
    · rw [max_eq_left h, mul_zero, max_eq_left (mul_nonpos_of_nonneg_of_nonpos (scaleAt_pos bits).le h)]
  unfold Holds relu
  rw [Int.cast_max, Int.cast_max, Int.cast_zero, hmax]
  exact ⟨max_le_max le_rfl hx.1, max_le_max le_rfl hx.2⟩

def sqrt (a : DyadicBounds bits) : DyadicBounds bits :=
  let lower := (S * a.lo).toNat
  let upper := (S * a.hi).toNat
  let (lo, hi) := if 4096 ≤ bits then integerSqrtPair lower upper else (lower.sqrt, upper.sqrt)
  ⟨lo, hi + 1⟩

theorem sqrt_eq_endpoints (a : DyadicBounds bits) :
    a.sqrt = ⟨(S * a.lo).toNat.sqrt, (S * a.hi).toNat.sqrt + 1⟩ := by
  unfold sqrt
  dsimp only
  split
  · rw [integerSqrtPair_eq]
  · rfl

theorem sqrt_sound {a : DyadicBounds bits} {x : ℝ} (hx : a.Holds x) (hx0 : 0 ≤ x) :
    a.sqrt.Holds (Real.sqrt x) := by
  have hscaled := mul_nonneg (scaleAt_pos bits).le (mul_nonneg (scaleAt_pos bits).le hx0)
  have hlo : (((S * a.lo).toNat : ℕ) : ℝ) ≤ (S : ℝ) * ((S : ℝ) * x) := by
    by_cases h : 0 ≤ S * a.lo
    · rw [show (((S * a.lo).toNat : ℕ) : ℝ) = ((S * a.lo : ℤ) : ℝ) by
          exact_mod_cast Int.toNat_of_nonneg h, Int.cast_mul]
      exact mul_le_mul_of_nonneg_left hx.1 (scaleAt_pos bits).le
    · have hz : (S * a.lo).toNat = 0 := by omega
      simpa [hz] using hscaled
  have hhi0 : 0 ≤ S * a.hi := by
    have ha : (0 : ℝ) ≤ (a.hi : ℝ) := (mul_nonneg (scaleAt_pos bits).le hx0).trans hx.2
    exact mul_nonneg (scaleAt_pos_int bits).le (by exact_mod_cast ha)
  have hhi : (S : ℝ) * ((S : ℝ) * x) ≤ (((S * a.hi).toNat : ℕ) : ℝ) := by
    rw [show (((S * a.hi).toNat : ℕ) : ℝ) = ((S * a.hi : ℤ) : ℝ) by
          exact_mod_cast Int.toNat_of_nonneg hhi0, Int.cast_mul]
    exact mul_le_mul_of_nonneg_left hx.2 (scaleAt_pos bits).le
  have hr : Real.sqrt ((S : ℝ) * ((S : ℝ) * x)) = (S : ℝ) * Real.sqrt x := by
    rw [← mul_assoc, Real.sqrt_mul (mul_nonneg (scaleAt_pos bits).le (scaleAt_pos bits).le),
      ← pow_two, Real.sqrt_sq (scaleAt_pos bits).le]
  constructor
  · simpa [sqrt_eq_endpoints, hr] using Real.nat_sqrt_le_real_sqrt.trans (Real.sqrt_le_sqrt hlo)
  · simpa [sqrt_eq_endpoints, hr] using (Real.sqrt_le_sqrt hhi).trans Real.real_sqrt_le_nat_sqrt_succ

def recip (a : DyadicBounds bits) : DyadicBounds bits :=
  ⟨S * S / a.hi, ceilDiv (S * S) a.lo⟩

theorem recip_sound {a : DyadicBounds bits} {x : ℝ} (hx : a.Holds x) (hl : 0 < a.lo) :
    a.recip.Holds x⁻¹ := by
  have hlo : (0 : ℝ) < (a.lo : ℝ) := by exact_mod_cast hl
  have hhi : (0 : ℝ) < (a.hi : ℝ) := (hlo.trans_le hx.1).trans_le hx.2
  have hxp : (0 : ℝ) < x := by
    by_contra! h
    exact (not_le_of_gt (hlo.trans_le hx.1)) (mul_nonpos_of_nonneg_of_nonpos (scaleAt_pos bits).le h)
  have e : ((S : ℝ) * (S : ℝ)) / ((S : ℝ) * x) = (S : ℝ) * x⁻¹ := by
    field_simp [(scaleAt_pos bits).ne', hxp.ne']
  have lower := div_le_div_of_nonneg_left (mul_nonneg (scaleAt_pos bits).le (scaleAt_pos bits).le)
    (mul_pos (scaleAt_pos bits) hxp) hx.2
  have upper := div_le_div_of_nonneg_left (mul_nonneg (scaleAt_pos bits).le (scaleAt_pos bits).le) hlo hx.1
  rw [e] at lower upper
  unfold Holds recip
  exact ⟨(div_bounds (S * S) a.hi (by exact_mod_cast hhi)).1.trans (by simpa using lower),
    upper.trans (by simpa using (div_bounds (S * S) a.lo hl).2)⟩

end DyadicBounds
end Transformer.Rotate90.CapriMini
