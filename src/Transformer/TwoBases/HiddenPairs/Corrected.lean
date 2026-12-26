module

public import Transformer.TwoBases.HiddenPairs.Solution

/-!
# Balanced weights from the numbers of the lines

Source: `experiments/hidden_pair_margin/README.md`, § *The theorem to aim at*: "the correction that
moves the hidden pairs' weight onto the seen ones". A solution of the equations of `Potentials` gives
each seen pair the weight `1 + correction`, and each hidden pair has the weight `0`.

* `balanced_correctedWeight`: these weights are balanced.
* `correctedWeight_pos`: they are positive on the seen pairs when fewer than a fifth of each line is
  hidden.
* `sum_sq_correctedWeight`: their squared distances from `1` add up on a line to the number of its
  hidden pairs and the squared corrections of its seen ones.
-/

@[expose] public section

namespace Transformer.TwoBases.HiddenPairs

open Finset

variable {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G] {seen : Finset (G × G)}
  {potential : Fin 3 → G → ℝ}

/-- What a seen pair gets for the hidden pairs on its lines. -/
noncomputable def correction (potential : Fin 3 → G → ℝ) (pair : G × G) : ℝ :=
  together potential pair + mean potential 0

/-- The weight of a pair: `0` when it is hidden, and `1` with the correction when it is seen. -/
noncomputable def correctedWeight (seen : Finset (G × G)) (potential : Fin 3 → G → ℝ)
    (pair : G × G) : ℝ :=
  if pair ∈ seen then 1 + correction potential pair else 0

/-- The seen and the hidden pairs of a line are all its pairs. -/
lemma card_seen_add_card_hidden (seen : Finset (G × G)) (direction : Fin 3) (line : G) :
    #{pair ∈ onLine direction line | pair ∈ seen} + #(hiddenOn seen direction line) =
      Fintype.card G := by
  rw [hiddenOn, card_filter_add_card_filter_not, card_onLine]

lemma nonempty_of_few
    (few : ∀ direction line, 5 * #(hiddenOn seen direction line) < Fintype.card G) :
    seen.Nonempty := by
  have some_seen : 0 < #{pair ∈ onLine 0 (0 : G) | pair ∈ seen} := by
    have := card_seen_add_card_hidden seen 0 0
    have := few 0 0
    lia
  obtain ⟨pair, mem⟩ := card_pos.mp some_seen
  exact ⟨pair, (mem_filter.mp mem).2⟩

/-- On a line the correction is its number and what the other two directions give, when the three
means agree. -/
lemma correction_eq_of_means (same : ∀ first second, mean potential first = mean potential second)
    {direction : Fin 3} {line : G} {pair : G × G} (mem : pair ∈ onLine direction line) :
    correction potential pair = potential direction line + others potential direction pair := by
  rw [correction, same 0 direction, ← potential_add_others, mem_onLine.mp mem]

/-- The same for a solution of the equations. -/
lemma correction_eq (nonempty : seen.Nonempty) (solves : ∀ direction line,
      system seen potential direction line = #(hiddenOn seen direction line)) {direction : Fin 3}
    {line : G} {pair : G × G} (mem : pair ∈ onLine direction line) :
    correction potential pair = potential direction line + others potential direction pair :=
  correction_eq_of_means (mean_eq nonempty solves) mem

/-- The seen pairs of a line get back as much as its hidden pairs lose. -/
lemma sum_correction (nonempty : seen.Nonempty) (solves : ∀ direction line,
      system seen potential direction line = #(hiddenOn seen direction line)) (direction : Fin 3)
    (line : G) : ∑ pair ∈ onLine direction line with pair ∈ seen, correction potential pair =
      #(hiddenOn seen direction line) := by
  rw [← solves, system]
  exact sum_congr rfl fun pair mem => correction_eq nonempty solves (mem_filter.mp mem).1

/-- A function of the weights, added up on a line. -/
lemma sum_correctedWeight (function : ℝ → ℝ) (direction : Fin 3) (line : G) :
    ∑ pair ∈ onLine direction line, function (correctedWeight seen potential pair) =
      ∑ pair ∈ onLine direction line with pair ∈ seen, function (1 + correction potential pair) +
        #(hiddenOn seen direction line) * function 0 := by
  rw [← sum_filter_add_sum_filter_not _ (· ∈ seen), hiddenOn, ← nsmul_eq_mul, ← sum_const]
  congr 1 <;> refine sum_congr rfl fun pair mem => ?_
  · rw [correctedWeight, ite_eq_left (mem_filter.mp mem).2]
  · rw [correctedWeight, ite_eq_right (mem_filter.mp mem).2]

/-- **The weights are balanced.** -/
theorem balanced_correctedWeight (nonempty : seen.Nonempty) (solves : ∀ direction line,
      system seen potential direction line = #(hiddenOn seen direction line)) :
    Balanced seen fun x y => correctedWeight seen potential (x, y) := by
  refine balanced_of_lines (fun pair outside => by rw [correctedWeight, ite_eq_right outside])
    fun direction line => ?_
  have total := sum_correctedWeight (seen := seen) (potential := potential) id direction line
  simp only [id, mul_zero, add_zero, sum_add_distrib, sum_correction nonempty solves, sum_const,
    nsmul_eq_mul, mul_one] at total
  rw [total]
  exact_mod_cast card_seen_add_card_hidden seen direction line

/-- **The squared distances of the weights from `1` on a line.** -/
theorem sum_sq_correctedWeight (seen : Finset (G × G)) (potential : Fin 3 → G → ℝ)
    (direction : Fin 3) (line : G) :
    ∑ pair ∈ onLine direction line, (correctedWeight seen potential pair - 1) ^ 2 =
      ∑ pair ∈ onLine direction line with pair ∈ seen, correction potential pair ^ 2 +
        #(hiddenOn seen direction line) := by
  rw [sum_correctedWeight fun weight => (weight - 1) ^ 2]
  simp

/-- The correction from the numbers of the three lines of a pair. -/
lemma correction_eq_three (nonempty : seen.Nonempty) (solves : ∀ direction line,
      system seen potential direction line = #(hiddenOn seen direction line)) (pair : G × G) :
    correction potential pair = potential 0 (place 0 pair) + potential 1 (place 1 pair) +
      potential 2 (place 2 pair) - 2 * mean potential 0 := by
  rw [correction, together, Fin.sum_univ_three, mean_eq nonempty solves 1 0,
    mean_eq nonempty solves 2 0]
  ring

omit [DecidableEq G] in
/-- The mean of the numbers is between the bounds of the numbers. -/
lemma mean_bounds {high : ℝ} (bounds : ∀ direction line, 0 ≤ potential direction line ∧
      potential direction line ≤ high) (direction : Fin 3) :
    0 ≤ mean potential direction ∧ mean potential direction ≤ high := by
  have card_pos : (0 : ℝ) < Fintype.card G := Nat.cast_pos.mpr Fintype.card_pos
  refine ⟨div_nonneg (sum_nonneg fun l _ => (bounds direction l).1) card_pos.le, ?_⟩
  rw [mean, div_le_iff₀ card_pos]
  simpa [mul_comm] using sum_le_card_nsmul univ _ high fun l _ => (bounds direction l).2

/-- **The weights are positive on the seen pairs** when fewer than a fifth of each line is hidden. -/
theorem correctedWeight_pos {most : ℕ}
    (few : ∀ direction line, #(hiddenOn seen direction line) ≤ most)
    (small : 5 * most < Fintype.card G) (solves : ∀ direction line,
      system seen potential direction line = #(hiddenOn seen direction line)) {pair : G × G}
    (mem : pair ∈ seen) : 0 < correctedWeight seen potential pair := by
  have small_real : (5 : ℝ) * most < Fintype.card G := by exact_mod_cast small
  have most_nonneg := Nat.cast_nonneg (α := ℝ) most
  have half (direction : Fin 3) (line : G) : 0 ≤ potential direction line ∧
      potential direction line ≤ most / (Fintype.card G - 3 * most) := by
    obtain ⟨low, high⟩ := solution_bounds few small solves direction line
    refine ⟨low, (le_div_iff₀ (by linarith)).mpr ?_⟩
    rwa [mul_comm]
  have mean_le := (mean_bounds half 0).2
  have less : most / (Fintype.card G - 3 * most : ℝ) < 1 / 2 := by
    rw [div_lt_div_iff₀ (by linarith) (by norm_num)]
    linarith
  rw [correctedWeight, ite_eq_left mem, correction_eq_three ⟨pair, mem⟩ solves]
  linarith [(half 0 (place 0 pair)).1, (half 1 (place 1 pair)).1, (half 2 (place 2 pair)).1]

end Transformer.TwoBases.HiddenPairs
