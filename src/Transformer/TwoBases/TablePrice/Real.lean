module

public import Transformer.TwoBases.TablePrice.Transform
public import Transformer.TwoBases.TablePrice.Turn

/-!
# What a clock costs with real weights

Source: `experiments/capri_milli_convergence/task.md`, hypothesis E. The networks of the experiment
have real weights. On a group of odd order no character but the trivial one is real, and a real
function shares its size between a character and its conjugate.

* `norm_weighedPairing_one_real_le`: so a real unit gets at most `√(|G| / 2)` times its sizes out of
  all pairs, where a complex one gets `√|G|`.
* `Layer.Leads.real_price_ge`: a layer with real weights that leads by `1` at every pair costs at
  least `(|G| - 1) √(2 |G|)`. `RealClock.lean` has a clock with real weights of that price.
-/

@[expose] public section

namespace Transformer.TwoBases.TablePrice

open Finset
open scoped ComplexConjugate
open Transformer.TwoBases.SelfFound

variable {G : Type*} [AddCommGroup G]

/-- On a group of odd order only the trivial character is its own opposite. -/
lemma neg_ne_of_odd [Fintype G] (odd : Odd (Fintype.card G)) {character : AddChar G ℂ}
    (nontrivial : character ≠ 0) : -character ≠ character := fun same => by
  refine nontrivial (AddChar.eq_zero_iff.mpr fun x => ?_)
  obtain ⟨half, half_eq⟩ := odd
  have square : character x ^ 2 = 1 := by
    have h := DFunLike.congr_fun same x
    rw [AddChar.neg_apply, AddChar.map_neg_eq_conj] at h
    rw [sq]
    nth_rewrite 1 [← h]
    rw [Complex.conj_mul', AddChar.norm_apply, Complex.ofReal_one, one_pow]
  have power : character x ^ Fintype.card G = 1 := by
    rw [← AddChar.map_nsmul_eq_pow, card_nsmul_eq_zero, AddChar.map_zero_eq_one]
  rwa [half_eq, pow_succ, pow_mul, square, one_pow, one_mul] at power

variable [Fintype G]

/-- The transform of a real function at the opposite character is the conjugate. -/
lemma transform_neg_of_real {function : G → ℂ} (real : ∀ x, (function x).im = 0)
    (character : AddChar G ℂ) :
    transform function (-character) = conj (transform function character) := by
  rw [transform, transform, map_sum]
  refine sum_congr rfl fun x _ => ?_
  rw [AddChar.neg_apply, AddChar.map_neg_eq_conj, map_mul, Complex.conj_eq_iff_im.mpr (real x)]

/-- **A real function has at most half of its square at one character** that is not trivial. -/
lemma two_mul_norm_sq_transform_le (odd : Odd (Fintype.card G)) {function : G → ℂ}
    (real : ∀ x, (function x).im = 0) {character : AddChar G ℂ} (nontrivial : character ≠ 0) :
    2 * ‖transform function character‖ ^ 2 ≤ Fintype.card G * size function ^ 2 := by
  classical
  rw [← sum_norm_sq_transform]
  calc _ = ∑ other ∈ {-character, character}, ‖transform function other‖ ^ 2 := by
        rw [sum_pair (neg_ne_of_odd odd nontrivial), transform_neg_of_real real, RCLike.norm_conj]
        ring
    _ ≤ _ := sum_le_univ_sum_of_nonneg fun _ => sq_nonneg _

/-- **A real unit gets at most `√(|G| / 2)` times its sizes out of all pairs**, if what it writes
has mean zero. -/
theorem norm_weighedPairing_one_real_le (odd : Odd (Fintype.card G)) {left right out : G → ℂ}
    (real : ∀ x, (left x).im = 0) (mean : transform out 0 = 0) :
    ‖weighedPairing (fun _ => 1) left right out‖ ≤
      √(Fintype.card G / 2 : ℝ) * (size left * size right * size out) := by
  have card_pos : (0 : ℝ) < Fintype.card G := by exact_mod_cast Fintype.card_pos
  have most : ∀ character : AddChar G ℂ, character ≠ 0 →
      ‖transform left character‖ ≤ √(Fintype.card G / 2 : ℝ) * size left := by
    intro character other
    refine le_of_sq_le_sq ?_ (mul_nonneg (Real.sqrt_nonneg _) (zero_le_size left))
    rw [mul_pow, Real.sq_sqrt (by positivity)]
    linarith [two_mul_norm_sq_transform_le odd real other]
  have h := congrArg norm (card_mul_weighedPairing_one left right out)
  rw [norm_mul, Complex.norm_natCast] at h
  refine le_of_mul_le_mul_left ?_ card_pos
  calc _ = _ := h
    _ ≤ ∑ character : AddChar G ℂ, √(Fintype.card G / 2 : ℝ) * size left *
        (‖transform right character‖ * ‖transform out (-character)‖) := by
        refine (norm_sum_le _ _).trans (sum_le_sum fun character _ => ?_)
        rw [norm_mul, norm_mul, mul_assoc]
        by_cases trivial : character = 0
        · rw [trivial, neg_zero, mean]
          simp
        · exact mul_le_mul_of_nonneg_right (most character trivial) (by positivity)
    _ ≤ √(Fintype.card G / 2 : ℝ) * size left * (Fintype.card G * (size right * size out)) := by
        rw [← mul_sum]
        exact mul_le_mul_of_nonneg_left (sum_norm_mul_transform_neg_le right out)
          (mul_nonneg (Real.sqrt_nonneg _) (zero_le_size left))
    _ = _ := by ring

/-- **What any layer with real weights pays** that leads by `1` at every pair: at least
`(|G| - 1) √(2 |G|)`, which is `√2` times what complex weights pay. -/
theorem Layer.Leads.real_price_ge {layer : Layer G} (leads : layer.Leads univ) (real : layer.IsReal)
    (odd : Odd (Fintype.card G)) :
    (Fintype.card G - 1) * √(2 * Fintype.card G : ℝ) ≤ layer.price := by
  have card_pos : (0 : ℝ) < Fintype.card G := by exact_mod_cast Fintype.card_pos
  have h := leads.weight_le_price (weight := fun _ => 1) (fun _ => zero_le_one)
    (fun pair outside => (outside (mem_univ pair)).elim) (bound := √(Fintype.card G / 2 : ℝ))
    fun j => re_centered_le (Real.sqrt_nonneg _) (norm_weighedPairing_one_real_le odd
      (fun x => (real j x).1) (transform_centered_zero _))
  have root_pos : 0 < √(Fintype.card G / 2 : ℝ) := Real.sqrt_pos.mpr (by positivity)
  refine le_of_mul_le_mul_left (le_trans (le_of_eq ?_) h) root_pos
  have double : √(2 * Fintype.card G : ℝ) = 2 * √(Fintype.card G / 2 : ℝ) := by
    rw [show (2 * Fintype.card G : ℝ) = 2 ^ 2 * (Fintype.card G / 2) by ring,
      Real.sqrt_mul (by norm_num), Real.sqrt_sq (by norm_num)]
  rw [sum_const, card_univ, Fintype.card_prod, nsmul_eq_mul, double]
  push_cast
  have square := Real.mul_self_sqrt (show (0 : ℝ) ≤ Fintype.card G / 2 by positivity)
  field_simp
  linear_combination 2 * (Fintype.card G - 1 : ℝ) * square

example := norm_weighedPairing_one_real_le (G := ZMod 5) (by rw [ZMod.card]; decide) (left := 1)
  (right := 1) (fun _ => rfl) (transform_centered_zero (Pi.single 0 1))

end Transformer.TwoBases.TablePrice
