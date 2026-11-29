module

public import Mathlib.Analysis.Real.Sqrt
public import Mathlib.Algebra.Order.BigOperators.Group.Finset
public import Mathlib.Tactic

/-!
# Dyadic bounds for the capri-mini certificate

The integers in an enclosure represent multiples of 2⁻⁴⁰. Arithmetic
rounds its lower and upper endpoints outwards. The square-root
enclosure uses the integer square root, so the forward certificate
does not depend on the machine's floating-point rounding.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMini

open scoped BigOperators

structure DyadicBounds where
  lo : ℤ
  hi : ℤ
  deriving Inhabited

namespace DyadicBounds

def scale : ℤ := 2 ^ 40

private theorem scale_pos : (0 : ℝ) < (scale : ℝ) := by norm_num [scale]

def Holds (b : DyadicBounds) (x : ℝ) : Prop :=
  (b.lo : ℝ) ≤ (scale : ℝ) * x ∧ (scale : ℝ) * x ≤ (b.hi : ℝ)

def exact (x : ℤ) : DyadicBounds := ⟨x * scale, x * scale⟩

theorem exact_sound (x : ℤ) : (exact x).Holds (x : ℝ) := by
  simp [Holds, exact, mul_comm]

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

def rational (n d : ℤ) : DyadicBounds :=
  ⟨n * scale / d, ceilDiv (n * scale) d⟩

theorem rational_sound (n d : ℤ) (hd : 0 < d) :
    (rational n d).Holds ((n : ℝ) / (d : ℝ)) := by
  simpa only [Holds, rational, Int.cast_mul, mul_div_assoc, mul_comm (n : ℝ)] using
    div_bounds (n * scale) d hd

def add (a b : DyadicBounds) : DyadicBounds :=
  ⟨a.lo + b.lo, a.hi + b.hi⟩

theorem add_sound {a b : DyadicBounds} {x y : ℝ} (hx : a.Holds x) (hy : b.Holds y) :
    (add a b).Holds (x + y) := by
  simpa [Holds, add, mul_add] using ⟨add_le_add hx.1 hy.1, add_le_add hx.2 hy.2⟩

def neg (a : DyadicBounds) : DyadicBounds :=
  ⟨-a.hi, -a.lo⟩

theorem neg_sound {a : DyadicBounds} {x : ℝ} (hx : a.Holds x) : (neg a).Holds (-x) := by
  unfold Holds neg
  push_cast
  rw [mul_neg]
  exact ⟨neg_le_neg hx.2, neg_le_neg hx.1⟩

def sum {ι : Type*} [Fintype ι] (v : ι → DyadicBounds) : DyadicBounds :=
  ⟨∑ i, (v i).lo, ∑ i, (v i).hi⟩

theorem sum_sound {ι : Type*} [Fintype ι] {v : ι → DyadicBounds} {x : ι → ℝ}
    (h : ∀ i, (v i).Holds (x i)) : (sum v).Holds (∑ i, x i) := by
  simp only [sum, Holds, Int.cast_sum, Finset.mul_sum]
  exact ⟨Finset.sum_le_sum fun i _ => (h i).1, Finset.sum_le_sum fun i _ => (h i).2⟩

def lowerProduct (a b : DyadicBounds) : ℤ :=
  min (min (a.lo * b.lo) (a.lo * b.hi)) (min (a.hi * b.lo) (a.hi * b.hi))

def upperProduct (a b : DyadicBounds) : ℤ :=
  max (max (a.lo * b.lo) (a.lo * b.hi)) (max (a.hi * b.lo) (a.hi * b.hi))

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

def mul (a b : DyadicBounds) : DyadicBounds :=
  ⟨lowerProduct a b / scale, ceilDiv (upperProduct a b) scale⟩

theorem mul_sound {a b : DyadicBounds} {x y : ℝ} (hx : a.Holds x) (hy : b.Holds y) :
    (mul a b).Holds (x * y) := by
  have hscale : 0 < scale := by decide
  have h := mul_between hx hy
  have e : ((scale : ℝ) * x * ((scale : ℝ) * y)) / (scale : ℝ) = (scale : ℝ) * (x * y) := by
    field_simp
  have hlo : (lowerProduct a b : ℝ) ≤ (scale : ℝ) * x * ((scale : ℝ) * y) := by
    simpa only [lowerProduct, Int.cast_min, Int.cast_mul] using h.1
  have hhi : (scale : ℝ) * x * ((scale : ℝ) * y) ≤ (upperProduct a b : ℝ) := by
    simpa only [upperProduct, Int.cast_max, Int.cast_mul] using h.2
  unfold Holds mul
  rw [← e]
  exact ⟨(div_bounds _ _ hscale).1.trans (div_le_div_of_nonneg_right hlo scale_pos.le),
    (div_le_div_of_nonneg_right hhi scale_pos.le).trans (div_bounds _ _ hscale).2⟩

def relu (a : DyadicBounds) : DyadicBounds := ⟨max 0 a.lo, max 0 a.hi⟩

theorem relu_sound {a : DyadicBounds} {x : ℝ} (hx : a.Holds x) :
    a.relu.Holds (max 0 x) := by
  have hmax : (scale : ℝ) * max 0 x = max 0 ((scale : ℝ) * x) := by
    rcases le_total 0 x with h | h
    · rw [max_eq_right h, max_eq_right (mul_nonneg scale_pos.le h)]
    · rw [max_eq_left h, mul_zero, max_eq_left (mul_nonpos_of_nonneg_of_nonpos scale_pos.le h)]
  unfold Holds relu
  rw [Int.cast_max, Int.cast_max, Int.cast_zero, hmax]
  exact ⟨max_le_max le_rfl hx.1, max_le_max le_rfl hx.2⟩

def sqrt (a : DyadicBounds) : DyadicBounds :=
  ⟨(scale * a.lo).toNat.sqrt, (scale * a.hi).toNat.sqrt + 1⟩

theorem sqrt_sound {a : DyadicBounds} {x : ℝ} (hx : a.Holds x) (hx0 : 0 ≤ x) :
    a.sqrt.Holds (Real.sqrt x) := by
  have hscaled := mul_nonneg scale_pos.le (mul_nonneg scale_pos.le hx0)
  have hlo : (((scale * a.lo).toNat : ℕ) : ℝ) ≤ (scale : ℝ) * ((scale : ℝ) * x) := by
    by_cases h : 0 ≤ scale * a.lo
    · rw [show (((scale * a.lo).toNat : ℕ) : ℝ) = ((scale * a.lo : ℤ) : ℝ) by
          exact_mod_cast Int.toNat_of_nonneg h, Int.cast_mul]
      exact mul_le_mul_of_nonneg_left hx.1 scale_pos.le
    · have hz : (scale * a.lo).toNat = 0 := by omega
      simpa [hz] using hscaled
  have hhi0 : 0 ≤ scale * a.hi := by
    have ha : (0 : ℝ) ≤ (a.hi : ℝ) := (mul_nonneg scale_pos.le hx0).trans hx.2
    exact mul_nonneg (by decide) (by exact_mod_cast ha)
  have hhi : (scale : ℝ) * ((scale : ℝ) * x) ≤ (((scale * a.hi).toNat : ℕ) : ℝ) := by
    rw [show (((scale * a.hi).toNat : ℕ) : ℝ) = ((scale * a.hi : ℤ) : ℝ) by
          exact_mod_cast Int.toNat_of_nonneg hhi0, Int.cast_mul]
    exact mul_le_mul_of_nonneg_left hx.2 scale_pos.le
  have hr : Real.sqrt ((scale : ℝ) * ((scale : ℝ) * x)) = (scale : ℝ) * Real.sqrt x := by
    rw [← mul_assoc, Real.sqrt_mul (mul_nonneg scale_pos.le scale_pos.le),
      ← pow_two, Real.sqrt_sq scale_pos.le]
  constructor
  · simpa [sqrt, hr] using Real.nat_sqrt_le_real_sqrt.trans (Real.sqrt_le_sqrt hlo)
  · simpa [sqrt, hr] using (Real.sqrt_le_sqrt hhi).trans Real.real_sqrt_le_nat_sqrt_succ

def recip (a : DyadicBounds) : DyadicBounds :=
  ⟨scale * scale / a.hi, ceilDiv (scale * scale) a.lo⟩

theorem recip_sound {a : DyadicBounds} {x : ℝ} (hx : a.Holds x) (hl : 0 < a.lo) :
    a.recip.Holds x⁻¹ := by
  have hlo : (0 : ℝ) < (a.lo : ℝ) := by exact_mod_cast hl
  have hhi : (0 : ℝ) < (a.hi : ℝ) := (hlo.trans_le hx.1).trans_le hx.2
  have hxp : (0 : ℝ) < x := by
    by_contra! h
    exact (not_le_of_gt (hlo.trans_le hx.1)) (mul_nonpos_of_nonneg_of_nonpos scale_pos.le h)
  have e : ((scale : ℝ) * (scale : ℝ)) / ((scale : ℝ) * x) = (scale : ℝ) * x⁻¹ := by
    field_simp
  have lower := div_le_div_of_nonneg_left (mul_nonneg scale_pos.le scale_pos.le)
    (mul_pos scale_pos hxp) hx.2
  have upper := div_le_div_of_nonneg_left (mul_nonneg scale_pos.le scale_pos.le) hlo hx.1
  rw [e] at lower upper
  unfold Holds recip
  exact ⟨(div_bounds (scale * scale) a.hi (by exact_mod_cast hhi)).1.trans (by simpa using lower),
    upper.trans (by simpa using (div_bounds (scale * scale) a.lo hl).2)⟩

end DyadicBounds
end Transformer.Rotate90.CapriMini
