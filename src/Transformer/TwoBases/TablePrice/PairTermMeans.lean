module

public import Transformer.TwoBases.SelfFound.SizeUnits

/-!
# The means that the experiment takes out of the scores

Source: `experiments/capri_milli_mixed/src/spectral.rs`, `Spectrum::new`, whose output
`experiments/capri_milli_mixed/README.md` reads. The scores are those of a quotient `x`, a summand
`c` and a candidate `q`. The program takes the mean over the pairs, and over the pairs on a line, in
seven ways, and takes these means out of the scores, each less what the ones before it have of it.
The definitions follow it.

* `pairTerm`: what is left, the term `pairs`, the scores less all other terms of the program.

The lemmas are the sums of these tables over a line, which `PairTermOf.lean` needs.
-/

@[expose] public section

namespace Transformer.TwoBases.TablePrice

open Finset

variable {G : Type*} [AddCommGroup G] [Fintype G]

/-- The program's `clock`: the mean score at one distance from the answer. -/
noncomputable def clockMean (scores : G → G → G → ℝ) (distance : G) : ℝ :=
  (∑ x, ∑ c, scores x c (distance + x + c)) / (Fintype.card G : ℝ) ^ 2

/-- The program's `candidate`: the mean score of one candidate. -/
noncomputable def candidateMean (scores : G → G → G → ℝ) (q : G) : ℝ :=
  (∑ x, ∑ c, scores x c q) / (Fintype.card G : ℝ) ^ 2

/-- The program's `quotient` before the subtraction: the mean over the summands. -/
noncomputable def quotientMean (scores : G → G → G → ℝ) (x q : G) : ℝ :=
  (∑ c, scores x c q) / Fintype.card G

/-- The program's `shift` before the subtraction: the mean over the quotients. -/
noncomputable def summandMean (scores : G → G → G → ℝ) (c q : G) : ℝ :=
  (∑ x, scores x c q) / Fintype.card G

/-- The program's `answer` before the subtraction: the mean over the pairs with one answer. -/
noncomputable def answerMean (scores : G → G → G → ℝ) (s q : G) : ℝ :=
  (∑ x, scores x (s - x) q) / Fintype.card G

/-- The program's `quotient_difference` before the subtraction, with the Dirichlet clock in it. -/
noncomputable def quotientDifferenceMean (scores : G → G → G → ℝ) (x difference : G) : ℝ :=
  (∑ c, scores x c (difference + c)) / Fintype.card G

/-- The program's `shift_difference` before the subtraction. -/
noncomputable def summandDifferenceMean (scores : G → G → G → ℝ) (c difference : G) : ℝ :=
  (∑ x, scores x c (difference + x)) / Fintype.card G

/-- **The program's `pair_table`**: the scores less its other terms, one bracket for each. -/
noncomputable def pairTerm (scores : G → G → G → ℝ) (x c q : G) : ℝ :=
  scores x c q - (clockMean scores (q - x - c) + candidateMean scores q +
    (quotientMean scores x q - candidateMean scores q) +
    (summandMean scores c q - candidateMean scores q) +
    (answerMean scores (x + c) q - candidateMean scores q - clockMean scores (q - x - c)) +
    (quotientDifferenceMean scores x (q - c) -
      (∑ other, quotientDifferenceMean scores other (q - c)) / Fintype.card G -
      clockMean scores (q - x - c)) +
    (summandDifferenceMean scores c (q - x) -
      (∑ other, summandDifferenceMean scores other (q - x)) / Fintype.card G -
      clockMean scores (q - x - c)))

variable {scores : G → G → G → ℝ}

/-! ## The sums of the program's tables -/

lemma card_real_ne : (Fintype.card G : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero

/-- A sum over all values may start anywhere. -/
lemma sum_add_place (table : G → ℝ) (start : G) :
    ∑ place, table (place + start) = ∑ place, table place :=
  Equiv.sum_comp (Equiv.addRight start) table

lemma sum_sub_place (table : G → ℝ) (start : G) :
    ∑ place, table (place - start) = ∑ place, table place :=
  Equiv.sum_comp (Equiv.subRight start) table

lemma sum_place_sub (table : G → ℝ) (start : G) :
    ∑ place, table (start - place) = ∑ place, table place :=
  Equiv.sum_comp (Equiv.subLeft start) table

omit [AddCommGroup G] in
lemma sum_quotientMean_pairs (q : G) :
    ∑ x, quotientMean scores x q = Fintype.card G * candidateMean scores q := by
  simp only [quotientMean, candidateMean, ← sum_div]
  field_simp

omit [AddCommGroup G] in
lemma sum_summandMean_pairs (q : G) :
    ∑ c, summandMean scores c q = Fintype.card G * candidateMean scores q := by
  simp only [summandMean, candidateMean, ← sum_div]
  rw [Finset.sum_comm]
  field_simp

lemma sum_answerMean_pairs (q : G) :
    ∑ s, answerMean scores s q = Fintype.card G * candidateMean scores q := by
  have card_ne := card_real_ne (G := G)
  simp only [answerMean, candidateMean, ← sum_div]
  rw [Finset.sum_comm, sum_congr rfl fun x _ => sum_sub_place (fun c => scores x c q) x]
  field_simp

lemma sum_quotientDifferenceMean_moved (distance : G) :
    ∑ x, quotientDifferenceMean scores x (distance + x) =
      Fintype.card G * clockMean scores distance := by
  have card_ne := card_real_ne (G := G)
  simp only [quotientDifferenceMean, clockMean, ← sum_div]
  field_simp

lemma sum_summandDifferenceMean_moved (distance : G) :
    ∑ c, summandDifferenceMean scores c (distance + c) =
      Fintype.card G * clockMean scores distance := by
  have card_ne := card_real_ne (G := G)
  simp only [summandDifferenceMean, clockMean, ← sum_div]
  rw [Finset.sum_comm]
  simp only [add_right_comm]
  field_simp

lemma sum_answerMean_moved (distance : G) :
    ∑ s, answerMean scores s (distance + s) = Fintype.card G * clockMean scores distance := by
  have card_ne := card_real_ne (G := G)
  simp only [answerMean, clockMean, ← sum_div]
  rw [Finset.sum_comm]
  have inner : ∀ x, ∑ s, scores x (s - x) (distance + s) = ∑ c, scores x c (distance + x + c) :=
    fun x => by
      rw [← sum_sub_place (fun c => scores x c (distance + x + c)) x]
      refine sum_congr rfl fun s _ => ?_
      rw [show distance + x + (s - x) = distance + s by abel]
  simp only [inner]
  field_simp

lemma sum_summandMean_moved (difference : G) :
    ∑ c, summandMean scores c (difference + c) =
      ∑ x, quotientDifferenceMean scores x difference := by
  simp only [summandMean, quotientDifferenceMean, ← sum_div]
  rw [Finset.sum_comm]

section Centered

variable (centered : ∀ x c, ∑ q, scores x c q = 0)
include centered

lemma sum_quotientDifferenceMean (x : G) :
    ∑ difference, quotientDifferenceMean scores x difference = 0 := by
  simp only [quotientDifferenceMean, ← sum_div]
  rw [Finset.sum_comm, sum_eq_zero fun c _ => (sum_add_place _ c).trans (centered x c), zero_div]

lemma sum_summandDifferenceMean (c : G) :
    ∑ difference, summandDifferenceMean scores c difference = 0 := by
  simp only [summandDifferenceMean, ← sum_div]
  rw [Finset.sum_comm, sum_eq_zero fun x _ => (sum_add_place _ x).trans (centered x c), zero_div]

omit [AddCommGroup G] in
lemma sum_quotientMean (x : G) : ∑ q, quotientMean scores x q = 0 := by
  simp only [quotientMean, ← sum_div]
  rw [Finset.sum_comm, sum_eq_zero fun c _ => centered x c, zero_div]

omit [AddCommGroup G] in
lemma sum_summandMean (c : G) : ∑ q, summandMean scores c q = 0 := by
  simp only [summandMean, ← sum_div]
  rw [Finset.sum_comm, sum_eq_zero fun x _ => centered x c, zero_div]

lemma sum_answerMean (s : G) : ∑ q, answerMean scores s q = 0 := by
  simp only [answerMean, ← sum_div]
  rw [Finset.sum_comm, sum_eq_zero fun x _ => centered x (s - x), zero_div]

omit [AddCommGroup G] in
lemma sum_candidateMean [Nonempty G] : ∑ q, candidateMean scores q = 0 := by
  have card_ne : (Fintype.card G : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  refine (mul_eq_zero.mp (?_ : (Fintype.card G : ℝ) * _ = 0)).resolve_left card_ne
  rw [mul_sum, ← sum_congr rfl fun q _ => sum_quotientMean_pairs q, Finset.sum_comm]
  exact sum_eq_zero fun x _ => sum_quotientMean centered x

lemma sum_clockMean : ∑ distance, clockMean scores distance = 0 := by
  refine (mul_eq_zero.mp (?_ : (Fintype.card G : ℝ) * _ = 0)).resolve_left card_real_ne
  rw [mul_sum, ← sum_congr rfl fun distance _ => sum_quotientDifferenceMean_moved distance,
    Finset.sum_comm]
  exact sum_eq_zero fun x _ => (sum_add_place _ x).trans (sum_quotientDifferenceMean centered x)

end Centered

end Transformer.TwoBases.TablePrice
