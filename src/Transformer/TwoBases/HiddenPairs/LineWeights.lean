module

public import Transformer.TwoBases.HiddenPairs.Counts

/-!
# The weights on one line, from the mean square of the corrections

Source: the argument for `experiments/hidden_pair_margin/README.md`, § *The theorem to aim at*, for
hidden pairs drawn at random.

`sum_sq_line_le`: on a line with at most `h` hidden pairs the squared distances of the weights from
`1` add up to at most `h + |G| ((h + √(2 h E)) / (|G| - h))² + 2 E`, with `E` a bound of the
`deviations`. The first term is the hidden pairs themselves, the second the number that the line gives
each of its seen pairs, and the third what the other two directions give them.
-/

@[expose] public section

namespace Transformer.TwoBases.HiddenPairs

open Finset

variable {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G] {seen : Finset (G × G)}
  {potential : Fin 3 → G → ℝ}

/-- The arithmetic of a line: its number is at most `(h + √(2 h E)) / (|G| - h)`. -/
lemma number_le {count hidden least level number total : ℝ}
    (hidden_le : hidden ≤ least) (small : least < count) (number_nonneg : 0 ≤ number)
    (equation : (count - hidden) * number = hidden + total)
    (square : total ^ 2 ≤ hidden * (2 * level)) (level_nonneg : 0 ≤ level) :
    number ≤ (least + √(2 * least * level)) / (count - least) := by
  rw [le_div_iff₀ (by linarith)]
  have total_le : total ≤ √(2 * least * level) := by
    refine Real.le_sqrt_of_sq_le (square.trans ?_)
    nlinarith
  nlinarith

/-- **The weights on one line**: with at most `least` hidden pairs on it and `deviations ≤ level`. -/
theorem sum_sq_line_le {least : ℕ} {level : ℝ} (nonempty : seen.Nonempty)
    (solves : ∀ direction line,
      system seen potential direction line = #(hiddenOn seen direction line)) {direction : Fin 3}
    {line : G} (number_nonneg : 0 ≤ potential direction line)
    (few : #(hiddenOn seen direction line) ≤ least) (small : least < Fintype.card G)
    (level_ge : deviations potential ≤ level) :
    ∑ pair ∈ onLine direction line, (correctedWeight seen potential pair - 1) ^ 2 ≤
      least + Fintype.card G * ((least + √(2 * least * level)) / (Fintype.card G - least)) ^ 2 +
        2 * level := by
  have squares := sum_sq_others_le potential direction line
  have none := sum_others potential direction line
  have few_real : (#(hiddenOn seen direction line) : ℝ) ≤ least := by exact_mod_cast few
  have small_real : (least : ℝ) < Fintype.card G := by exact_mod_cast small
  have level_nonneg := (deviations_nonneg potential).trans level_ge
  have seen_count : (#{pair ∈ onLine direction line | pair ∈ seen} : ℝ) =
      Fintype.card G - #(hiddenOn seen direction line) := by
    rw [← card_seen_add_card_hidden seen direction line]
    push_cast
    ring
  have split := sum_filter_add_sum_filter_not (onLine direction line) (· ∈ seen)
    (others potential direction)
  have equation : (Fintype.card G - #(hiddenOn seen direction line)) * potential direction line =
      #(hiddenOn seen direction line) +
        ∑ pair ∈ hiddenOn seen direction line, others potential direction pair := by
    have total := solves direction line
    rw [system, sum_add_distrib, sum_const, nsmul_eq_mul, seen_count] at total
    rw [hiddenOn] at total ⊢
    linarith
  have hidden_square : (∑ pair ∈ hiddenOn seen direction line, others potential direction pair) ^ 2 ≤
      #(hiddenOn seen direction line) * (2 * level) := by
    refine sq_sum_le_card_mul_sum_sq.trans (mul_le_mul_of_nonneg_left ?_ (Nat.cast_nonneg _))
    refine (sum_le_sum_of_subset_of_nonneg (filter_subset _ _) fun _ _ _ => sq_nonneg _).trans ?_
    linarith
  have number := number_le few_real small_real number_nonneg equation
    hidden_square level_nonneg
  have corrections : ∑ pair ∈ onLine direction line with pair ∈ seen,
      correction potential pair ^ 2 ≤
        Fintype.card G * potential direction line ^ 2 + 2 * deviations potential := by
    refine (sum_le_sum_of_subset_of_nonneg (filter_subset _ _) fun _ _ _ => sq_nonneg _).trans ?_
    rw [sum_congr rfl fun pair mem => by rw [correction_eq nonempty solves mem, add_sq]]
    rw [sum_add_distrib, sum_add_distrib, ← mul_sum, none, sum_const, card_onLine, nsmul_eq_mul]
    linarith
  rw [sum_sq_correctedWeight]
  have := pow_le_pow_left₀ number_nonneg number 2
  have := mul_le_mul_of_nonneg_left this (Nat.cast_nonneg (α := ℝ) (Fintype.card G))
  linarith

end Transformer.TwoBases.HiddenPairs
