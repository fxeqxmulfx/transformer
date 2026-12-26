module

public import Transformer.TwoBases.HiddenPairs.Corrected

/-!
# The corrections are small in the mean square when the lines have nearly equal counts

Source: the argument for `experiments/hidden_pair_margin/README.md`, § *The theorem to aim at*, for
hidden pairs drawn at random. `FewHidden` bounds every number of the lines by the fullest line. With
random hidden pairs the fullest line is far from typical, and a bound in the mean square is better.

`deviations` is the sum over all lines of the squared distances of their numbers from the mean, and
`irregularity` the same for the numbers of their hidden pairs.

* `sum_sq_together`: over all pairs the corrections, less their mean, have the squares
  `|G| · deviations`, for the three directions are orthogonal.
* `sum_sq_others_le`: over one line what the other two directions give has at most the squares
  `2 · deviations`.
* `sum_hidden_sq_le`: over the hidden pairs the sum of the corrections has a square of at most
  `irregularity · deviations`.
-/

@[expose] public section

namespace Transformer.TwoBases.HiddenPairs

open Finset

variable {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G]

/-- The distance of the number of a line from the mean of its direction. -/
noncomputable def fromMean (potential : Fin 3 → G → ℝ) (direction : Fin 3) (line : G) : ℝ :=
  potential direction line - mean potential direction

/-- The squared distances of the numbers of all lines from their means. -/
noncomputable def deviations (potential : Fin 3 → G → ℝ) : ℝ :=
  ∑ direction, ∑ line, fromMean potential direction line ^ 2

/-- The squared distances of the counts of hidden pairs of all lines from their mean. -/
noncomputable def irregularity (seen : Finset (G × G)) : ℝ :=
  ∑ direction, ∑ line, (#(hiddenOn seen direction line) - (#seenᶜ : ℝ) / Fintype.card G) ^ 2

omit [AddCommGroup G] [DecidableEq G] in
lemma deviations_nonneg (potential : Fin 3 → G → ℝ) : 0 ≤ deviations potential :=
  sum_nonneg fun _ _ => sum_nonneg fun _ _ => sq_nonneg _

omit [DecidableEq G] in
lemma sum_fromMean (potential : Fin 3 → G → ℝ) (direction : Fin 3) :
    ∑ line, fromMean potential direction line = 0 := by
  have card_ne : (Fintype.card G : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero
  simp only [fromMean, sum_sub_distrib, sum_const, card_univ, nsmul_eq_mul, mean]
  field_simp
  ring

/-- A sum over all pairs of a function of the place in one direction. -/
lemma sum_place (direction : Fin 3) (function : G → ℝ) :
    ∑ pair, function (place direction pair) = Fintype.card G * ∑ line, function line := by
  rw [← sum_lines direction, mul_sum]
  refine sum_congr rfl fun line _ => ?_
  rw [sum_congr rfl fun pair mem => by rw [mem_onLine.mp mem], sum_const, card_onLine, nsmul_eq_mul]

/-- Two directions are orthogonal: over all pairs their distances from the mean multiply to `0`. -/
lemma sum_fromMean_mul (potential : Fin 3 → G → ℝ) {first second : Fin 3} (different : second ≠ first) :
    ∑ pair, fromMean potential first (place first pair) *
      fromMean potential second (place second pair) = 0 := by
  rw [← sum_lines first]
  refine sum_eq_zero fun line _ => ?_
  rw [sum_congr rfl fun pair mem => by rw [mem_onLine.mp mem], ← mul_sum,
    sum_onLine_place different line, sum_fromMean, mul_zero]

omit [DecidableEq G] in
lemma together_eq (potential : Fin 3 → G → ℝ) (pair : G × G) :
    together potential pair = ∑ direction, fromMean potential direction (place direction pair) := rfl

/-- Over all pairs the corrections, less their mean, add up to `0`. -/
lemma sum_together (potential : Fin 3 → G → ℝ) : ∑ pair, together potential pair = 0 := by
  simp only [together_eq]
  rw [sum_comm]
  exact sum_eq_zero fun direction _ => by rw [sum_place, sum_fromMean, mul_zero]

/-- **Over all pairs the squares of the corrections**, less their mean. -/
theorem sum_sq_together (potential : Fin 3 → G → ℝ) :
    ∑ pair, together potential pair ^ 2 = Fintype.card G * deviations potential := by
  have term (pair : G × G) : together potential pair ^ 2 = ∑ first, ∑ second,
      fromMean potential first (place first pair) * fromMean potential second (place second pair) := by
    rw [together_eq, sq, sum_mul_sum]
  simp only [term]
  rw [sum_comm, deviations, mul_sum]
  refine sum_congr rfl fun first _ => ?_
  rw [sum_comm, sum_eq_single first (fun second _ other => sum_fromMean_mul potential other)
    fun outside => absurd (mem_univ _) outside, ← sum_place first]
  exact sum_congr rfl fun pair _ => (sq _).symm

/-- **On a line the other two directions** have at most the squares `2 · deviations`. -/
theorem sum_sq_others_le (potential : Fin 3 → G → ℝ) (direction : Fin 3) (line : G) :
    ∑ pair ∈ onLine direction line, others potential direction pair ^ 2 ≤
      2 * deviations potential := by
  have term (pair : G × G) : others potential direction pair ^ 2 ≤
      2 * ∑ other ∈ univ.erase direction, fromMean potential other (place other pair) ^ 2 := by
    have bound := sq_sum_le_card_mul_sum_sq (s := univ.erase direction)
      (f := fun other => fromMean potential other (place other pair))
    rwa [card_erase_of_mem (mem_univ _), card_univ, Fintype.card_fin] at bound
  refine (sum_le_sum fun pair _ => term pair).trans ?_
  rw [← mul_sum, sum_comm]
  refine mul_le_mul_of_nonneg_left ?_ zero_le_two
  rw [deviations, ← add_sum_erase univ _ (mem_univ direction)]
  refine le_add_of_nonneg_of_le (sum_nonneg fun _ _ => sq_nonneg _) (sum_le_sum fun other mem => ?_)
  exact (sum_onLine_place (ne_of_mem_erase mem) line fun l => fromMean potential other l ^ 2).le

variable {seen : Finset (G × G)}

/-- A sum over the hidden pairs, line by line. -/
lemma sum_hidden (seen : Finset (G × G)) (direction : Fin 3) (function : G × G → ℝ) :
    ∑ line, ∑ pair ∈ hiddenOn seen direction line, function pair =
      ∑ pair ∈ seenᶜ, function pair := by
  simp only [hiddenOn, sum_filter]
  rw [sum_lines direction, ← sum_filter]
  exact sum_congr (by ext; simp) fun _ _ => rfl

/-- The counts of the lines of a direction add up to the number of all hidden pairs. -/
lemma sum_card_hiddenOn (seen : Finset (G × G)) (direction : Fin 3) :
    ∑ line, #(hiddenOn seen direction line) = #seenᶜ := by
  have ones := sum_hidden seen direction fun _ => 1
  simp only [sum_const, nsmul_eq_mul, mul_one] at ones
  exact_mod_cast ones

/-- What the hidden pairs of a line have in the direction of the line. -/
lemma sum_hidden_place (seen : Finset (G × G)) (direction : Fin 3) (function : G → ℝ) :
    ∑ pair ∈ seenᶜ, function (place direction pair) =
      ∑ line, #(hiddenOn seen direction line) * function line := by
  rw [← sum_hidden seen direction]
  refine sum_congr rfl fun line _ => ?_
  rw [sum_congr rfl fun pair mem => by rw [mem_onLine.mp (mem_filter.mp mem).1], sum_const,
    nsmul_eq_mul]

/-- **The irregularity from the squares of the counts.** -/
theorem irregularity_eq (seen : Finset (G × G)) : irregularity seen =
    ∑ direction, ∑ line, (#(hiddenOn seen direction line) : ℝ) ^ 2 -
      3 * (#seenᶜ : ℝ) ^ 2 / Fintype.card G := by
  have card_ne : (Fintype.card G : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero
  have total (direction : Fin 3) :
      ∑ line, (#(hiddenOn seen direction line) : ℝ) = #seenᶜ := by
    exact_mod_cast sum_card_hiddenOn seen direction
  have one (direction : Fin 3) :
      ∑ line, (#(hiddenOn seen direction line) - (#seenᶜ : ℝ) / Fintype.card G) ^ 2 =
        ∑ line, (#(hiddenOn seen direction line) : ℝ) ^ 2 -
          (#seenᶜ : ℝ) ^ 2 / Fintype.card G := by
    simp only [sub_sq, sum_add_distrib, sum_sub_distrib, ← sum_mul, ← mul_sum, total, sum_const,
      card_univ, nsmul_eq_mul]
    field_simp
    ring
  simp only [irregularity, one, sum_sub_distrib, sum_const, card_univ, Fintype.card_fin,
    nsmul_eq_mul]
  push_cast
  ring

/-- **The corrections of the hidden pairs, added up**
: only the distances of the counts from their
mean enter. -/
theorem sum_hidden_sq_le (seen : Finset (G × G)) (potential : Fin 3 → G → ℝ) :
    (∑ pair ∈ seenᶜ, together potential pair) ^ 2 ≤ irregularity seen * deviations potential := by
  have value : ∑ pair ∈ seenᶜ, together potential pair = ∑ index : Fin 3 × G,
      (#(hiddenOn seen index.1 index.2) - (#seenᶜ : ℝ) / Fintype.card G) *
        fromMean potential index.1 index.2 := by
    simp only [together_eq]
    rw [sum_comm, Fintype.sum_prod_type]
    refine sum_congr rfl fun direction _ => ?_
    rw [sum_hidden_place seen direction (fromMean potential direction)]
    simp only [sub_mul, sum_sub_distrib, ← mul_sum, sum_fromMean, mul_zero, sub_zero]
  rw [value, irregularity, deviations, ← Fintype.sum_prod_type', ← Fintype.sum_prod_type']
  exact sum_mul_sq_le_sq_mul_sq _ _ _

end Transformer.TwoBases.HiddenPairs
