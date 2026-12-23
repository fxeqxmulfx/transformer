module

public import Transformer.TwoBases.SelfFound.SizeCharacters
public import Transformer.Grokking.FlatSpectrum.Basic

/-!
# One unit against the table of the sum

Source: the claim T8b of the question whether product units find their bases by themselves. A unit
is a product `left x · right y · out z`. Here one unit is paired with the table of the labels, which
is `1` where `z = x + y`.

* `norm_unitPairing_le`: the pairing of a unit with the table is at most `√|G|` times the product
  of its three sizes. The proof is Cauchy–Schwarz twice, once for `out` and once for the `|G|` pairs
  with a given sum; no character is used.
* `mul_eq_of_unitPairing_eq`: when the bound is attained, `left x · right y` is constant on the
  pairs with a given sum.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open Transformer.Grokking.FlatSpectrum (norm_sum_star_mul_le)

section Mean

variable {ι : Type*} [Fintype ι]

/-- The gap in `‖∑ f‖² ≤ |ι| ∑ ‖f‖²` is `|ι|` times the squared distance of `f` from its mean. -/
lemma card_mul_sum_sub_norm_sum_sq [Nonempty ι] (function : ι → ℂ) :
    Fintype.card ι * ∑ i, ‖function i‖ ^ 2 - ‖∑ i, function i‖ ^ 2 =
      Fintype.card ι * ∑ i, ‖function i - (∑ j, function j) / Fintype.card ι‖ ^ 2 := by
  set mean : ℂ := (∑ j, function j) / Fintype.card ι with hmean
  have hcard : (Fintype.card ι : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  have hsum : ∑ j, function j = Fintype.card ι * mean := by
    rw [hmean, mul_div_cancel₀]
    exact_mod_cast Fintype.card_ne_zero
  have hterm : ∀ i, ‖function i - mean‖ ^ 2 =
      ‖function i‖ ^ 2 - 2 * (function i * star mean).re + ‖mean‖ ^ 2 := fun i => by
    rw [← Complex.normSq_eq_norm_sq, ← Complex.normSq_eq_norm_sq, ← Complex.normSq_eq_norm_sq,
      Complex.normSq_sub]
    simp only [Complex.star_def]
    ring
  have hcross : ∑ i, (function i * star mean).re = Fintype.card ι * ‖mean‖ ^ 2 := by
    rw [← Complex.re_sum, ← Finset.sum_mul, hsum, mul_assoc, Complex.star_def, Complex.mul_conj']
    norm_cast
  simp only [hterm, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, hcross,
    Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  rw [hsum, norm_mul, Complex.norm_natCast]
  ring

end Mean

section Size

variable {G : Type*} [Fintype G]

lemma zero_le_size (function : G → ℂ) : 0 ≤ size function := Real.sqrt_nonneg _

lemma size_sq_eq_sum (function : G → ℂ) : size function ^ 2 = ∑ x, ‖function x‖ ^ 2 :=
  Real.sq_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _)

lemma size_ne_zero {function : G → ℂ} : size function ≠ 0 ↔ function ≠ 0 := by
  rw [not_iff_not, ← sq_eq_zero_iff, size_sq_eq_sum, Finset.sum_eq_zero_iff_of_nonneg
    fun _ _ => sq_nonneg _, funext_iff]
  simp

end Size

variable {G : Type*} [AddCommGroup G] [Fintype G]

/-- The size does not change when the inputs change sign. -/
lemma size_neg (function : G → ℂ) : size (fun x => function (-x)) = size function :=
  congrArg Real.sqrt (Equiv.sum_comp (Equiv.neg G) fun x => ‖function x‖ ^ 2)

/-- A unit paired with the table of the labels: the sum over the right cells `z = x + y`. -/
def unitPairing (left right out : G → ℂ) : ℂ := ∑ x, ∑ y, left x * right y * out (x + y)

/-- The products of a unit that meet at the answer `z`. -/
def meeting (left right : G → ℂ) (answer : G) : ℂ := ∑ x, left x * right (answer - x)

lemma unitPairing_eq (left right out : G → ℂ) :
    unitPairing left right out = ∑ z, meeting left right z * out z := by
  simp only [unitPairing, meeting, Finset.sum_mul]
  rw [Finset.sum_comm (s := (univ : Finset G)) (t := (univ : Finset G))
    (f := fun z x => left x * right (z - x) * out z)]
  refine Finset.sum_congr rfl fun x _ => ?_
  rw [← Equiv.sum_comp (Equiv.addLeft x) fun z => left x * right (z - x) * out z]
  simp

/-- The pairing treats its three functions alike: `right` and `out` trade places under a change of
sign. -/
lemma unitPairing_swap (left right out : G → ℂ) :
    unitPairing left (fun x => out (-x)) (fun x => right (-x)) = unitPairing left right out := by
  refine Finset.sum_congr rfl fun x _ => ?_
  rw [← Equiv.sum_comp ((Equiv.addLeft x).trans (Equiv.neg G))]
  refine Finset.sum_congr rfl fun y _ => ?_
  simp only [Equiv.trans_apply, Equiv.coe_addLeft, Equiv.neg_apply, neg_neg]
  rw [show -(x + -(x + y)) = y by abel]
  ring

/-- The squares of all products of a unit, sorted by the answer. -/
lemma sum_meeting_squares (left right : G → ℂ) :
    ∑ z, ∑ x, ‖left x * right (z - x)‖ ^ 2 = size left ^ 2 * size right ^ 2 := by
  rw [Finset.sum_comm, size_sq_eq_sum, size_sq_eq_sum, Finset.sum_mul]
  refine Finset.sum_congr rfl fun x _ => ?_
  simp only [norm_mul, mul_pow, ← Finset.mul_sum]
  rw [← Equiv.sum_comp (Equiv.subRight x) fun z => ‖right z‖ ^ 2]
  rfl

/-- The gap of the pairing: what the products of a unit lack to be constant on each answer. -/
lemma card_mul_sub_sum_meeting (left right : G → ℂ) :
    Fintype.card G * (size left ^ 2 * size right ^ 2) - ∑ z, ‖meeting left right z‖ ^ 2 =
      ∑ z, Fintype.card G *
        ∑ x, ‖left x * right (z - x) - meeting left right z / Fintype.card G‖ ^ 2 := by
  rw [← sum_meeting_squares, Finset.mul_sum, ← Finset.sum_sub_distrib]
  exact Finset.sum_congr rfl fun z _ => card_mul_sum_sub_norm_sum_sq _

/-- Cauchy–Schwarz for `out`. -/
lemma norm_unitPairing_le_meeting (left right out : G → ℂ) :
    ‖unitPairing left right out‖ ≤ √(∑ z, ‖meeting left right z‖ ^ 2) * size out := by
  have h := norm_sum_star_mul_le univ (fun z => star (meeting left right z)) out
  simpa only [star_star, norm_star, ← unitPairing_eq, size] using h

/-- **One unit meets the table with at most `√|G|` times the product of its sizes.** -/
theorem norm_unitPairing_le (left right out : G → ℂ) :
    ‖unitPairing left right out‖ ≤
      √(Fintype.card G) * (size left * size right * size out) := by
  refine (norm_unitPairing_le_meeting left right out).trans ?_
  have hgap := card_mul_sub_sum_meeting left right
  have hnonneg : 0 ≤ ∑ z, (Fintype.card G : ℝ) *
      ∑ x, ‖left x * right (z - x) - meeting left right z / Fintype.card G‖ ^ 2 := by positivity
  have hle : √(∑ z, ‖meeting left right z‖ ^ 2) ≤
      √(Fintype.card G) * (size left * size right) := by
    rw [Real.sqrt_le_left (by have := zero_le_size left; have := zero_le_size right; positivity),
      mul_pow, Real.sq_sqrt (by positivity), mul_pow]
    linarith
  calc _ ≤ √(Fintype.card G) * (size left * size right) * size out :=
        mul_le_mul_of_nonneg_right hle (zero_le_size out)
    _ = _ := by ring

/-- **A unit that attains the bound depends on the sum alone.** -/
theorem mul_eq_of_unitPairing_eq {left right out : G → ℂ} (out_ne : out ≠ 0)
    (attained : √(Fintype.card G) * (size left * size right * size out) ≤
      ‖unitPairing left right out‖) (x y : G) :
    left x * right y = meeting left right (x + y) / Fintype.card G := by
  have hout : 0 < size out := (zero_le_size out).lt_of_ne (size_ne_zero.mpr out_ne).symm
  have hle : √(Fintype.card G) * (size left * size right) ≤
      √(∑ z, ‖meeting left right z‖ ^ 2) := by
    refine le_of_mul_le_mul_right ?_ hout
    calc _ = √(Fintype.card G) * (size left * size right * size out) := by ring
      _ ≤ _ := attained.trans (norm_unitPairing_le_meeting left right out)
  have hsq : Fintype.card G * (size left ^ 2 * size right ^ 2) ≤
      ∑ z, ‖meeting left right z‖ ^ 2 := by
    have h := pow_le_pow_left₀ (mul_nonneg (Real.sqrt_nonneg _)
      (mul_nonneg (zero_le_size left) (zero_le_size right))) hle 2
    rwa [mul_pow, Real.sq_sqrt (by positivity), Real.sq_sqrt (by positivity), mul_pow] at h
  have hgap := card_mul_sub_sum_meeting left right
  have hcard : (0 : ℝ) < Fintype.card G := by exact_mod_cast Fintype.card_pos
  have hzero : ∑ z, (Fintype.card G : ℝ) *
      ∑ x, ‖left x * right (z - x) - meeting left right z / Fintype.card G‖ ^ 2 = 0 :=
    le_antisymm (by linarith) (by positivity)
  rw [Finset.sum_eq_zero_iff_of_nonneg fun _ _ => by positivity] at hzero
  have h := (mul_eq_zero.mp (hzero (x + y) (mem_univ _))).resolve_left hcard.ne'
  rw [Finset.sum_eq_zero_iff_of_nonneg fun _ _ => by positivity] at h
  have hx := h x (mem_univ _)
  rwa [sq_eq_zero_iff, norm_eq_zero, add_sub_cancel_left, sub_eq_zero] at hx

/-- On a group of one element the bound is attained by three constants. -/
example (x y : ZMod 1) := mul_eq_of_unitPairing_eq (G := ZMod 1) (left := 1) (right := 1) (out := 1)
  one_ne_zero (by simp [size, unitPairing]) x y

end Transformer.TwoBases.SelfFound
