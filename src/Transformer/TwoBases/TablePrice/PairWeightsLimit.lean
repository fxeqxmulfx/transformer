module

public import Transformer.TwoBases.TablePrice.PairWeightsRows

/-!
# What weights on the pairs alone cannot prove

Source: `experiments/capri_milli_convergence/task.md`, hypothesis E. All lower bounds of
`RecordedReal.lean` for real weights are drawn by one method. Each pair gets a weight, and one finds
the `bound` that no real unit exceeds for its sizes when it is paired with the answers so weighed. A
layer that lifts each answer by `1 - 1 / |G|`, as the clock does, then has at least
`(1 - 1 / |G|) · (the sum of the weights) / bound` as its price.

* `pair_weights_below_clock`: with real weights, on a group of odd order, this number is less than
  the price of the clock, whatever the weights are, unless all pairs have the same one.

That it is no more than the price of the clock is clear, for the clock has these lifts. The theorem
says that the two are equal only for even weights, and not by how much others fall short: it may be
by little. So when a pair is hidden, and has the weight `0` while some pair has another, the method
proves less than one clock for leading at the seen pairs. It does not follow that a layer costs less
than one clock. For layers with a wrong winner at every hidden pair `PairWeightsWinners.lean` says
the same. Weights on the leads over single wrong candidates are not covered.

The proof looks at the units of one character. For a fixed `x` such a unit sees the weights of the
row through the double of the character. If no unit exceeds the bound of the even weights, all those
sums are zero, and then each row is even.
-/

@[expose] public section

namespace Transformer.TwoBases.TablePrice

open Finset
open Transformer.TwoBases.SelfFound

variable {G : Type*} [AddCommGroup G] [Fintype G] {weight : G × G → ℝ} {bound : ℝ}

/-- **Weights on the pairs alone prove less than one clock**, with real units and on a group of odd
order. Let no real unit get more than `bound` times its sizes out of the pairs, each pair with its
weight. Then the price that the weights prove for a layer that lifts each answer by `1 - 1 / |G|`,
which is `(1 - 1 / |G|) · (their sum) / bound`, is less than that of the clock, unless all pairs
have the same weight. The weights may have any sign.

With `≤` in place of `<` it is clear, for the clock has such lifts itself. The content is that the
two are equal for even weights only. By how much others fall short is not said. It is a limit
of this method: no layer is said to be cheaper than the clock, and weights on the leads over single
wrong candidates may prove more. -/
theorem pair_weights_below_clock [Nontrivial G] (odd : Odd (Fintype.card G))
    (units : ∀ left right out : G → ℂ, (∀ x, (left x).im = 0) → (∀ x, (right x).im = 0) →
      (∀ x, (out x).im = 0) → (weighedPairing weight left right (centered out)).re ≤
        bound * (size left * size right * size out))
    {first second : G × G} (uneven : weight first ≠ weight second) :
    (1 - 1 / (Fintype.card G : ℝ)) * ∑ pair, weight pair < bound * (realClockLayer G).price := by
  classical
  by_contra! most
  have card_gt : (1 : ℝ) < Fintype.card G := by exact_mod_cast Fintype.one_lt_card
  have card_pos : (0 : ℝ) < Fintype.card G := by linarith
  have bound_nonneg : 0 ≤ bound := by
    have h := units (fun _ => 1) (fun _ => 1) (fun _ => 1) (fun _ => rfl) (fun _ => rfl)
      fun _ => rfl
    have none : centered (fun _ => 1 : G → ℂ) = 0 := by
      funext x
      simp [centered]
    have one : 0 < size (fun _ => 1 : G → ℂ) := by
      rw [size]
      simpa using card_pos
    rw [none] at h
    simp only [weighedPairing, Pi.zero_apply, mul_zero, sum_const_zero, Complex.zero_re] at h
    exact nonneg_of_mul_nonneg_left h (by positivity)
  have small : bound * √(2 * Fintype.card G : ℝ) * Fintype.card G ≤ ∑ pair, weight pair := by
    rw [price_realClockLayer odd, one_sub_div card_pos.ne', div_mul_eq_mul_div,
      le_div_iff₀ card_pos] at most
    exact le_of_mul_le_mul_left (by linarith) (sub_pos.mpr card_gt)
  have squared : 2 * bound ^ 2 * Fintype.card G ^ 3 ≤ (∑ pair, weight pair) ^ 2 := by
    have h := pow_le_pow_left₀ (by positivity) small 2
    rw [mul_pow, mul_pow, Real.sq_sqrt (by positivity)] at h
    linarith
  rw [Fintype.sum_prod_type] at squared
  have rows := sq_sum_le_card_mul_sum_sq (s := (univ : Finset G)) (f := fun x => ∑ c, weight (x, c))
  rw [card_univ] at rows
  have none : ∀ character : AddChar G ℂ, character ≠ 0 →
      ∑ x, ‖transform (fun c => (weight (x, c) : ℂ)) character‖ ^ 2 ≤ 0 ∧
        Fintype.card G * ∑ x, (∑ c, weight (x, c)) ^ 2 ≤ (∑ x, ∑ c, weight (x, c)) ^ 2 :=
    fun character nontrivial => by
      obtain ⟨half, half_ne, rfl⟩ := exists_double_eq odd nontrivial
      have h := mul_le_mul_of_nonneg_left (sum_row_sq_le odd units half_ne) card_pos.le
      have wave_nonneg : 0 ≤ ∑ x, ‖transform (fun c => (weight (x, c) : ℂ)) (half + half)‖ ^ 2 :=
        sum_nonneg fun _ _ => sq_nonneg _
      constructor
      · refine le_of_mul_le_mul_left ?_ card_pos
        nlinarith
      · nlinarith [mul_nonneg card_pos.le wave_nonneg]
  have : Nontrivial (AddChar G ℂ) := by
    rw [← Fintype.one_lt_card_iff_nontrivial, AddChar.card_eq]
    exact Fintype.one_lt_card
  obtain ⟨some, some_ne⟩ := exists_ne (0 : AddChar G ℂ)
  have even_rows := eq_mean_of_sum_sq_le (none some some_ne).2
  have even : ∀ x c, weight (x, c) = (∑ y, weight (x, y)) / Fintype.card G := fun x => by
    refine eq_mean_of_sum_sq_le (le_of_eq ?_)
    have h := sum_norm_sq_transform fun c => (weight (x, c) : ℂ)
    rw [← add_sum_erase _ _ (mem_univ 0), sum_eq_zero fun character member => ?_, transform_zero,
      add_zero, size_sq_eq_sum, ← Complex.ofReal_sum, Complex.norm_real, Real.norm_eq_abs,
      sq_abs] at h
    · rw [h]
      congr 1
      exact sum_congr rfl fun c _ => by rw [Complex.norm_real, Real.norm_eq_abs, sq_abs]
    · exact (sum_eq_zero_iff_of_nonneg fun _ _ => sq_nonneg _).mp (le_antisymm
        (none character (ne_of_mem_erase member)).1 (sum_nonneg fun _ _ => sq_nonneg _)) x
          (mem_univ x)
  exact uneven (by rw [even first.1 first.2, even second.1 second.2, even_rows, even_rows])

/-- The witness: modulo 5 with one hidden pair, which has the weight `0` and all others `1`. No unit
gets more than `√5` times its sizes out of them. This is not the best bound for real units, so the
two sides, `19.2` and `28.3`, are far apart. -/
example : (1 - 1 / 5) * 24 < √5 * (realClockLayer (ZMod 5)).price := by
  have : Nontrivial (ZMod 5) := ⟨0, 1, by decide⟩
  have h := pair_weights_below_clock (G := ZMod 5) (by rw [ZMod.card]; decide)
    (weight := fun pair => if pair = (0, 0) then 0 else 1) (bound := √(Fintype.card (ZMod 5)))
    (first := (0, 0)) (second := (0, 1)) (fun left right out _ _ _ =>
      Layer.re_centered_le (Real.sqrt_nonneg _) (norm_weighedPairing_le fun answer => by
        refine (sum_le_univ_sum_of_nonneg fun _ => sq_nonneg _).trans ((sum_le_card_nsmul _ _ 1
          fun x _ => by split_ifs <;> simp).trans_eq (by simp))))
    (by simp)
  have total : ∑ pair : ZMod 5 × ZMod 5, (if pair = (0, 0) then 0 else 1 : ℝ) = 24 := by
    have each : ∀ pair : ZMod 5 × ZMod 5, (if pair = (0, 0) then 0 else 1 : ℝ) =
        1 - if pair = (0, 0) then 1 else 0 := fun pair => by split_ifs <;> norm_num
    rw [sum_congr rfl fun pair _ => each pair, sum_sub_distrib]
    norm_num [ZMod.card]
  rw [total, ZMod.card] at h
  exact_mod_cast h

end Transformer.TwoBases.TablePrice
