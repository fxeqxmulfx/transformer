module

public import Transformer.TwoBases.HiddenPairs.Irregular

/-!
# The size of the corrections from the counts of the lines

Source: the argument for `experiments/hidden_pair_margin/README.md`, § *The theorem to aim at*, for
hidden pairs drawn at random. Let the numbers of the lines solve the equations of `Potentials`.

* `card_mul_deviations`: multiplied by their distances from the mean and added up, the equations say
  how large these distances are together.
* `sqrt_deviations_le`: so with `T` hidden pairs, at most `h` on each line, their size is at most of
  the order of `√irregularity / |G|`, where the irregularity is that of the counts.

`FiveHundred` draws the conclusion for the weights.
-/

@[expose] public section

namespace Transformer.TwoBases.HiddenPairs

open Finset

variable {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G] {seen : Finset (G × G)}
  {potential : Fin 3 → G → ℝ}

lemma sum_seen (seen : Finset (G × G)) (direction : Fin 3) (function : G × G → ℝ) :
    ∑ line, ∑ pair ∈ onLine direction line with pair ∈ seen, function pair =
      ∑ pair ∈ seen, function pair := by
  simp only [sum_filter]
  rw [sum_lines direction, ← sum_filter]
  exact sum_congr (by ext; simp) fun _ _ => rfl

/-- The equations of one direction, added up, give the common mean. -/
lemma mean_mul_card (nonempty : seen.Nonempty) (solves : ∀ direction line,
      system seen potential direction line = #(hiddenOn seen direction line)) :
    #seen * mean potential 0 = #seenᶜ + ∑ pair ∈ seenᶜ, together potential pair := by
  have total : ∑ pair ∈ seen, correction potential pair = (#seenᶜ : ℝ) := by
    rw [← sum_seen seen 0, sum_congr rfl fun line _ => sum_correction nonempty solves 0 line]
    have := sum_hidden seen 0 fun _ => 1
    simpa using this
  have whole := sum_add_sum_compl seen (together potential)
  rw [sum_together] at whole
  simp only [correction, sum_add_distrib, sum_const, nsmul_eq_mul] at total
  linarith

/-- **The equations, multiplied by the distances from the mean and added up.** -/
theorem card_mul_deviations (nonempty : seen.Nonempty) (solves : ∀ direction line,
      system seen potential direction line = #(hiddenOn seen direction line)) :
    Fintype.card G * deviations potential =
      (1 + mean potential 0) * ∑ pair ∈ seenᶜ, together potential pair +
        ∑ pair ∈ seenᶜ, together potential pair ^ 2 := by
  have by_counts : ∑ direction, ∑ line, fromMean potential direction line *
      system seen potential direction line = ∑ pair ∈ seenᶜ, together potential pair := by
    simp only [together_eq]
    rw [sum_comm (s := seenᶜ)]
    refine sum_congr rfl fun direction _ => ?_
    rw [sum_hidden_place seen direction (fromMean potential direction)]
    exact sum_congr rfl fun line _ => by rw [solves, mul_comm]
  have by_pairs : ∑ direction, ∑ line, fromMean potential direction line *
      system seen potential direction line =
        ∑ pair ∈ seen, together potential pair * correction potential pair := by
    simp only [together_eq _ _, sum_mul]
    rw [sum_comm (s := seen)]
    refine sum_congr rfl fun direction _ => ?_
    rw [← sum_seen seen direction]
    refine sum_congr rfl fun line _ => ?_
    rw [system, mul_sum]
    refine sum_congr rfl fun pair mem => ?_
    have on_line := (mem_filter.mp mem).1
    rw [correction_eq nonempty solves on_line, mem_onLine.mp on_line]
  have whole := sum_add_sum_compl seen fun pair => together potential pair ^ 2
  have whole_sum := sum_add_sum_compl seen (together potential)
  rw [sum_sq_together] at whole
  rw [sum_together] at whole_sum
  rw [by_counts] at by_pairs
  simp only [correction, mul_add, sum_add_distrib, ← sum_mul, ← sq] at by_pairs
  linear_combination -whole - by_pairs - mean potential 0 * whole_sum

/-- The squares of the corrections on the hidden pairs. -/
lemma sum_hidden_sq_together_le {most : ℕ}
    (few : ∀ direction line, #(hiddenOn seen direction line) ≤ most) :
    ∑ pair ∈ seenᶜ, together potential pair ^ 2 ≤ 3 * most * deviations potential := by
  have term (pair : G × G) : together potential pair ^ 2 ≤
      3 * ∑ direction, fromMean potential direction (place direction pair) ^ 2 := by
    have bound := sq_sum_le_card_mul_sum_sq (s := univ)
      (f := fun direction => fromMean potential direction (place direction pair))
    rwa [card_univ, Fintype.card_fin] at bound
  refine (sum_le_sum fun pair _ => term pair).trans ?_
  rw [← mul_sum, sum_comm, mul_assoc, deviations, mul_sum (a := (most : ℝ))]
  refine mul_le_mul_of_nonneg_left (sum_le_sum fun direction _ => ?_) (by norm_num)
  rw [sum_hidden_place seen direction fun line => fromMean potential direction line ^ 2, mul_sum]
  exact sum_le_sum fun line _ => mul_le_mul_of_nonneg_right
    (Nat.cast_le.mpr (few direction line)) (sq_nonneg _)

/-- **The distances from the mean are small when the counts are nearly equal.** -/
theorem sqrt_deviations_le {most : ℕ}
    (few : ∀ direction line, #(hiddenOn seen direction line) ≤ most) (nonempty : seen.Nonempty)
    (solves : ∀ direction line,
      system seen potential direction line = #(hiddenOn seen direction line)) :
    ((Fintype.card G - 3 * most) * (Fintype.card G ^ 2 - #seenᶜ) - irregularity seen) *
      √(deviations potential) ≤ Fintype.card G ^ 2 * √(irregularity seen) := by
  have irregular_nonneg : 0 ≤ irregularity seen :=
    sum_nonneg fun _ _ => sum_nonneg fun _ _ => sq_nonneg _
  have identity := card_mul_deviations nonempty solves
  have hidden_squares := sum_hidden_sq_together_le (potential := potential) few
  have at_mean := mean_mul_card nonempty solves
  have square := sum_hidden_sq_le seen potential
  have counts : (#seen : ℝ) = Fintype.card G ^ 2 - #seenᶜ := by
    have := card_add_card_compl seen
    rw [Fintype.card_prod] at this
    rw [eq_sub_iff_add_eq]
    exact_mod_cast this.trans (sq _).symm
  rw [counts] at at_mean
  have seen_pos : (0 : ℝ) ≤ Fintype.card G ^ 2 - #seenᶜ := counts ▸ Nat.cast_nonneg _
  generalize ∑ pair ∈ seenᶜ, together potential pair = total at *
  have root := Real.sq_sqrt (deviations_nonneg potential)
  have root_nonneg := Real.sqrt_nonneg (deviations potential)
  have other_root := Real.sq_sqrt irregular_nonneg
  have other_nonneg := Real.sqrt_nonneg (irregularity seen)
  generalize √(deviations potential) = size at *
  generalize √(irregularity seen) = spread at *
  have total_le : |total| ≤ spread * size :=
    abs_le_of_sq_le_sq (by rw [mul_pow, other_root, root]; exact square) (by positivity)
  rcases root_nonneg.eq_or_lt with zero | positive
  · rw [← zero, mul_zero]
    positivity
  · refine le_of_mul_le_mul_right ?_ positive
    have scaled : (Fintype.card G - 3 * most) * (Fintype.card G ^ 2 - #seenᶜ) * size ^ 2 ≤
        (Fintype.card G ^ 2 + total) * total := by
      rw [root]
      have step : (Fintype.card G - 3 * most) * deviations potential ≤
          (1 + mean potential 0) * total := by linarith
      calc _ = (Fintype.card G ^ 2 - #seenᶜ) *
            ((Fintype.card G - 3 * most) * deviations potential) := by ring
        _ ≤ (Fintype.card G ^ 2 - #seenᶜ) * ((1 + mean potential 0) * total) :=
            mul_le_mul_of_nonneg_left step seen_pos
        _ = _ := by linear_combination total * at_mean
    have above : (Fintype.card G ^ 2 + total) * total ≤
        Fintype.card G ^ 2 * (spread * size) + (spread * size) ^ 2 := by
      have := (le_abs_self total).trans total_le
      have := sq_le_sq' (by linarith [neg_abs_le total]) this
      nlinarith [sq_nonneg (Fintype.card G : ℝ)]
    rw [← other_root]
    linarith

end Transformer.TwoBases.HiddenPairs
