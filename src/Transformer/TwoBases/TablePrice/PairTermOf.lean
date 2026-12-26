module

public import Transformer.TwoBases.TablePrice.PairTerm
public import Transformer.TwoBases.TablePrice.PairTermMeans

/-!
# The term `pairs` of any scores is a table of the pairs

Source: `experiments/capri_milli_mixed/src/spectral.rs`, `pair_table`. `PairTerm.lean` says by which
sums a table of the pairs is known. The term itself is `pairTerm` in `PairTermMeans.lean`, built as
the program builds it.

* `isPairTerm_pairTerm`: it is a table of the pairs in the sense of `IsPairTerm`, for any scores
  whose mean over the candidates is zero at every pair. The program subtracts that mean first.
* `pairTerm_eq_self`: the term of a table of the pairs is the table itself, so `IsPairTerm` asks for
  no more than the program does.

The program splits what is a function of `x` and `q - c` into its Dirichlet clock and the rest,
which does not change what is left. The scores here are its means over all `a` and `b` with one
quotient.
-/

@[expose] public section

namespace Transformer.TwoBases.TablePrice

open Finset

variable {G : Type*} [AddCommGroup G] [Fintype G] {scores : G → G → G → ℝ}

/-- A sum of the term over a line, from the sums of its parts. -/
lemma sum_pairTerm (x c q : G → G) :
    ∑ place, pairTerm scores (x place) (c place) (q place) =
      ∑ place, scores (x place) (c place) (q place) +
      2 * ∑ place, clockMean scores (q place - x place - c place) +
      2 * ∑ place, candidateMean scores (q place) -
      ∑ place, quotientMean scores (x place) (q place) -
      ∑ place, summandMean scores (c place) (q place) -
      ∑ place, answerMean scores (x place + c place) (q place) -
      ∑ place, quotientDifferenceMean scores (x place) (q place - c place) -
      ∑ place, summandDifferenceMean scores (c place) (q place - x place) +
      (∑ other, ∑ place, quotientDifferenceMean scores other (q place - c place)) /
        Fintype.card G +
      (∑ other, ∑ place, summandDifferenceMean scores other (q place - x place)) /
        Fintype.card G := by
  rw [Finset.sum_comm (f := fun other place => quotientDifferenceMean scores other _),
    Finset.sum_comm (f := fun other place => summandDifferenceMean scores other _)]
  simp only [sum_div, mul_sum, ← sum_add_distrib, ← sum_sub_distrib]
  refine sum_congr rfl fun place _ => ?_
  rw [pairTerm, sum_div, sum_div]
  ring

/-- The two numbers of a pair change places. -/
lemma pairTerm_swap (x c q : G) :
    pairTerm (fun c x q => scores x c q) c x q = pairTerm scores x c q := by
  have clock : ∀ distance, clockMean (fun c x q => scores x c q) distance =
      clockMean scores distance := fun distance => by
    rw [clockMean, clockMean, Finset.sum_comm]
    simp only [add_right_comm]
  have candidate : ∀ q, candidateMean (fun c x q => scores x c q) q = candidateMean scores q :=
    fun q => by rw [candidateMean, candidateMean, Finset.sum_comm]
  have answer : answerMean (fun c x q => scores x c q) (c + x) q = answerMean scores (x + c) q := by
    rw [answerMean, answerMean, ← Equiv.sum_comp (Equiv.subLeft (x + c))]
    simp [add_comm c x]
  simp only [pairTerm, clock, candidate, answer, sub_right_comm q c x]
  simp only [quotientMean, summandMean, quotientDifferenceMean, summandDifferenceMean]
  ring

variable (centered : ∀ x c, ∑ q, scores x c q = 0)
include centered

lemma pairTerm_quotient (x q : G) : ∑ c, pairTerm scores x c q = 0 := by
  have card_ne := card_real_ne (G := G)
  have here : ∑ c, scores x c q = Fintype.card G * quotientMean scores x q := by
    rw [quotientMean]
    field_simp
  rw [sum_pairTerm (fun _ => x) (fun c => c) fun _ => q]
  simp only [here, sum_place_sub, sum_clockMean centered, sum_quotientDifferenceMean centered,
    sum_summandMean_pairs, sum_const, card_univ, nsmul_eq_mul, ← mul_sum]
  rw [sum_congr rfl fun c _ => congrArg (answerMean scores · q) (add_comm x c),
    sum_add_place (fun s => answerMean scores s q) x, sum_answerMean_pairs]
  field_simp
  simp only [mul_zero]
  ring

lemma pairTerm_candidates (x c : G) : ∑ q, pairTerm scores x c q = 0 := by
  rw [sum_pairTerm (fun _ => x) (fun _ => c) fun q => q]
  have clock : ∑ q, clockMean scores (q - x - c) = 0 := by
    rw [sum_sub_place (fun place => clockMean scores (place - c)) x, sum_sub_place,
      sum_clockMean centered]
  simp only [centered, clock, sum_sub_place, sum_candidateMean centered, sum_quotientMean centered,
    sum_summandMean centered, sum_answerMean centered, sum_quotientDifferenceMean centered,
    sum_summandDifferenceMean centered, sum_const_zero]
  ring

lemma pairTerm_answer (s q : G) : ∑ x, pairTerm scores x (s - x) q = 0 := by
  have card_ne := card_real_ne (G := G)
  have here : ∑ x, scores x (s - x) q = Fintype.card G * answerMean scores s q := by
    rw [answerMean]
    field_simp
  have first : ∑ x, quotientDifferenceMean scores x (q - (s - x)) =
      Fintype.card G * clockMean scores (q - s) := by
    rw [← sum_quotientDifferenceMean_moved]
    exact sum_congr rfl fun x _ => by rw [show q - (s - x) = q - s + x by abel]
  have second : ∑ x, summandDifferenceMean scores (s - x) (q - x) =
      Fintype.card G * clockMean scores (q - s) := by
    rw [← sum_summandDifferenceMean_moved, ← sum_place_sub _ s]
    exact sum_congr rfl fun x _ => by
      rw [sub_sub_cancel, show q - (s - x) = q - s + x by abel]
  have third : ∀ other, ∑ x, quotientDifferenceMean scores other (q - (s - x)) = 0 := fun other =>
    (sum_place_sub (fun c => quotientDifferenceMean scores other (q - c)) s).trans
      ((sum_place_sub _ q).trans (sum_quotientDifferenceMean centered other))
  rw [sum_pairTerm (fun x => x) (fun x => s - x) fun _ => q]
  simp only [here, first, second, third, sum_place_sub, sum_summandDifferenceMean centered,
    sum_quotientMean_pairs, sum_place_sub (fun c => summandMean scores c q), sum_summandMean_pairs,
    add_sub_cancel, sub_sub, sum_const, card_univ, nsmul_eq_mul, mul_zero]
  ring

lemma pairTerm_quotient_difference (x difference : G) :
    ∑ c, pairTerm scores x c (difference + c) = 0 := by
  have card_ne := card_real_ne (G := G)
  have here : ∑ c, scores x c (difference + c) =
      Fintype.card G * quotientDifferenceMean scores x difference := by
    rw [quotientDifferenceMean]
    field_simp
  have clock : ∀ c, difference + c - x - c = difference - x := fun c => by abel
  have first : ∑ c, answerMean scores (x + c) (difference + c) =
      Fintype.card G * clockMean scores (difference - x) := by
    rw [← sum_answerMean_moved,
      ← sum_add_place (fun s => answerMean scores s (difference - x + s)) x]
    exact sum_congr rfl fun c _ => by
      rw [add_comm x c, show difference - x + (c + x) = difference + c by abel]
  have second : ∑ c, summandDifferenceMean scores c (difference + c - x) =
      Fintype.card G * clockMean scores (difference - x) := by
    rw [← sum_summandDifferenceMean_moved]
    exact sum_congr rfl fun c _ => by rw [show difference - x + c = difference + c - x by abel]
  have moved : ∀ table : G → ℝ, ∑ c, table (difference + c) = ∑ c, table c := fun table =>
    Equiv.sum_comp (Equiv.addLeft difference) table
  have third : ∀ other, ∑ c, summandDifferenceMean scores other (difference + c - x) = 0 :=
    fun other => (moved fun place => summandDifferenceMean scores other (place - x)).trans
      ((sum_sub_place _ x).trans (sum_summandDifferenceMean centered other))
  rw [sum_pairTerm (fun _ => x) (fun c => c) fun c => difference + c]
  simp only [here, clock, first, second, third, moved, add_sub_cancel_right,
    sum_candidateMean centered, sum_quotientMean centered, sum_summandMean_moved, sum_const,
    card_univ, nsmul_eq_mul, ← mul_sum]
  field_simp
  simp only [mul_zero]
  ring

/-- **What the program calls `pairs` is a table of the pairs**, for any scores whose mean over the
candidates is zero at every pair. -/
theorem isPairTerm_pairTerm : IsPairTerm (pairTerm scores) where
  candidates := pairTerm_candidates centered
  quotient := pairTerm_quotient centered
  summand c q := by
    rw [← pairTerm_quotient (scores := fun c x q => scores x c q) (fun c x => centered x c) c q]
    exact sum_congr rfl fun x _ => (pairTerm_swap x c q).symm
  answer := pairTerm_answer centered
  quotient_difference := pairTerm_quotient_difference centered
  summand_difference c difference := by
    rw [← pairTerm_quotient_difference (scores := fun c x q => scores x c q)
      (fun c x => centered x c) c difference]
    exact sum_congr rfl fun x _ => by rw [add_comm x difference, pairTerm_swap]

omit centered in
/-- **The term of a table of the pairs is the table itself.** -/
theorem pairTerm_eq_self (table : IsPairTerm scores) : pairTerm scores = scores := by
  have clock : ∀ distance, clockMean scores distance = 0 := fun distance => by
    rw [clockMean, sum_eq_zero fun x _ => table.quotient_difference x (distance + x), zero_div]
  have candidate : ∀ q, candidateMean scores q = 0 := fun q => by
    rw [candidateMean, sum_eq_zero fun x _ => table.quotient x q, zero_div]
  have quotient : ∀ x q, quotientMean scores x q = 0 := fun x q => by
    rw [quotientMean, table.quotient, zero_div]
  have summand : ∀ c q, summandMean scores c q = 0 := fun c q => by
    rw [summandMean, table.summand, zero_div]
  have answer : ∀ s q, answerMean scores s q = 0 := fun s q => by
    rw [answerMean, table.answer, zero_div]
  have first : ∀ x difference, quotientDifferenceMean scores x difference = 0 :=
    fun x difference => by
      rw [quotientDifferenceMean, table.quotient_difference, zero_div]
  have second : ∀ c difference, summandDifferenceMean scores c difference = 0 :=
    fun c difference => by
      simp only [summandDifferenceMean, add_comm difference]
      rw [table.summand_difference, zero_div]
  funext x c q
  simp [pairTerm, clock, candidate, quotient, summand, answer, first, second]

/-! The witness: the wave of `PairTerm.lean`, whose mean over the candidates is zero. -/

example := isPairTerm_pairTerm isPairTerm_wave.candidates

example := pairTerm_eq_self isPairTerm_wave

end Transformer.TwoBases.TablePrice
