module

public import Transformer.TwoBases.Roads
public import Transformer.TwoBases.TablePrice.Pairing
public import Mathlib.Analysis.SpecialFunctions.Complex.CircleAddChar

/-!
# The table of the experiment, by its scores

Source: `experiments/capri_milli_mixed/README.md`, *What the scores are made of*. The table there is
the term `pairs` of the scores, in the words of the page "what is a function of no two of `x`, `c`,
`q` and their sums and differences". The program (`experiments/capri_milli_mixed/src/spectral.rs`)
takes the mean over all `a` and `b` with one quotient `x`, and then every part out of the scores
that is a function of the candidate `q` and one more number, the quotient `x`, the summand `c` or
the answer `x + c`, or one of `x` and `q - c`, or one of `c` and `q - x`. The clock, a function of
`q - x - c`, goes with these. What is left is the term.

* `IsPairTerm`: scores of this kind. The mean over the pairs on which each of these parts is
  constant is zero, and so is the mean over the candidates.
* `IsPairTerm.sum_lift`: the lifts of the answers sum to zero. So what the term lifts the seen
  answers by it takes from the hidden ones.
* `IsPairTerm.two_le_hidden_of_quotient`, `IsPairTerm.two_le_hidden_of_summand`: if it is right at
  every seen pair, then at least two pairs are hidden with each `x`, and with each `c`. For over the
  pairs with one `x` the scores of their answers sum to zero, and so do those of any one candidate.
  Take for it the answer of the only hidden pair with this `x`: there the two are the same score,
  and at every other pair the answer would be the larger.

`RecordedPairTerm.lean` has the ten recorded splits, on each of which one of the two fails.
-/

@[expose] public section

namespace Transformer.TwoBases.TablePrice

open Finset

variable {G : Type*} [AddCommGroup G] [Fintype G] {scores : G → G → G → ℝ}

/-- **The scores are a table of the pairs as the experiment has it.** Each mean that
`experiments/capri_milli_mixed/src/spectral.rs` takes out of the scores is zero. By the frequencies
`j` of `x`, `k` of `c` and `l` of `q` these are the scores with none at `l = 0`, `k = 0`, `j = 0`,
`j = k`, `l = -k` or `l = -j`, in this order. -/
structure IsPairTerm (scores : G → G → G → ℝ) : Prop where
  /-- Nothing is a function of `x` and `c`: the mean over the candidates is zero. -/
  candidates : ∀ x c, ∑ q, scores x c q = 0
  /-- Nothing is a function of `x` and `q`. -/
  quotient : ∀ x q, ∑ c, scores x c q = 0
  /-- Nothing is a function of `c` and `q`. -/
  summand : ∀ c q, ∑ x, scores x c q = 0
  /-- Nothing is a function of the answer and `q`. -/
  answer : ∀ s q, ∑ x, scores x (s - x) q = 0
  /-- Nothing is a function of `x` and `q - c`. -/
  quotient_difference : ∀ x difference, ∑ c, scores x c (difference + c) = 0
  /-- Nothing is a function of `c` and `q - x`. -/
  summand_difference : ∀ c difference, ∑ x, scores x c (x + difference) = 0

/-- **The lifts of the answers sum to zero**, for a layer whose scores are such a table. -/
theorem IsPairTerm.sum_lift {layer : Layer G}
    (table : IsPairTerm fun x c q => (layer.scores x c q).re) : ∑ pair, layer.lift pair = 0 := by
  have value : ∀ pair, layer.lift pair = (layer.scores pair.1 pair.2 (pair.1 + pair.2)).re :=
    fun pair => by
      rw [Layer.lift, centered, Complex.sub_re, Complex.div_natCast_re, Complex.re_sum,
        table.candidates pair.1 pair.2, zero_div, sub_zero]
  rw [sum_congr rfl fun pair _ => value pair, Fintype.sum_prod_type]
  exact sum_eq_zero fun x _ => table.quotient_difference x x

/-- Of two functions that sum to zero and agree at one place, one is not below the other at all
other places. -/
lemma exists_not_lt {Place : Type*} [Fintype Place] [Nontrivial Place] {first second : Place → ℝ}
    (first_zero : ∑ place, first place = 0) (second_zero : ∑ place, second place = 0)
    (out : Place) (same : first out = second out) :
    ∃ place ≠ out, ¬ first place < second place := by
  by_contra! less
  obtain ⟨other, different⟩ := exists_ne out
  have h : ∑ place, first place < ∑ place, second place :=
    sum_lt_sum (fun place _ => by
      by_cases here : place = out
      · rw [here, same]
      · exact (less place here).le) ⟨other, mem_univ _, less other different⟩
  rw [first_zero, second_zero] at h
  exact lt_irrefl _ h

omit [AddCommGroup G] in
/-- A place such that nothing is chosen at any other, if at most one is chosen. -/
lemma exists_only [Nontrivial G] {chosen : G → Prop} [DecidablePred chosen]
    (few : #{place | chosen place} < 2) : ∃ out, ∀ place ≠ out, ¬ chosen place := by
  obtain ⟨out, within⟩ := card_le_one_iff_subset_singleton.mp (Nat.le_of_lt_succ few)
  exact ⟨out, fun place other member =>
    other (mem_singleton.mp (within (mem_filter.mpr ⟨mem_univ _, member⟩)))⟩

namespace IsPairTerm

variable [DecidableEq G] [Nontrivial G]

/-- **At least two pairs are hidden with each `x`**, if a table as the experiment has it is right at
every seen pair. -/
theorem two_le_hidden_of_quotient (table : IsPairTerm scores) {seen : Finset (G × G)}
    (right : ∀ pair ∈ seen, RightOn scores pair.1 pair.2) (x : G) :
    2 ≤ #{c | (x, c) ∉ seen} := by
  by_contra! few
  obtain ⟨out, only⟩ := exists_only few
  obtain ⟨c, other, not_less⟩ := exists_not_lt (table.quotient x (x + out))
    (table.quotient_difference x x) out rfl
  exact not_less (right (x, c) (not_not.mp (only c other)) (x + out) fun same =>
    other (add_left_cancel same).symm)

/-- **At least two pairs are hidden with each `c`**, if a table as the experiment has it is right at
every seen pair. -/
theorem two_le_hidden_of_summand (table : IsPairTerm scores) {seen : Finset (G × G)}
    (right : ∀ pair ∈ seen, RightOn scores pair.1 pair.2) (c : G) :
    2 ≤ #{x | (x, c) ∉ seen} := by
  by_contra! few
  obtain ⟨out, only⟩ := exists_only few
  obtain ⟨x, other, not_less⟩ := exists_not_lt (table.summand c (out + c))
    (table.summand_difference c c) out rfl
  exact not_less (right (x, c) (not_not.mp (only x other)) (out + c) fun same =>
    other (add_right_cancel same).symm)

end IsPairTerm

/-! ## The witness: a wave of three frequencies, right at the pair `(0, 0)` -/

/-- A wave sums to zero over a line that it moves along. -/
lemma sum_wave {slope : ZMod 97} (moves : slope ≠ 0) {phase : ZMod 97 → ZMod 97} (rest : ZMod 97)
    (value : ∀ place, phase place = place * slope + rest) :
    ∑ place, (ZMod.stdAddChar (phase place) : ℂ).re = 0 := by
  have h := AddChar.sum_mulShift slope (ZMod.isPrimitive_stdAddChar 97)
  rw [ite_eq_right moves, Nat.cast_zero] at h
  rw [← Complex.re_sum, sum_congr rfl fun place _ => by
    rw [value, AddChar.map_add_eq_mul], ← sum_mul, h, zero_mul, Complex.zero_re]

/-- The wave that the test `each_part_finds_its_own` in `spectral.rs` finds in the term `pairs`. -/
lemma isPairTerm_wave :
    IsPairTerm fun x c q : ZMod 97 => (ZMod.stdAddChar (3 * x + 5 * c + 7 * q) : ℂ).re where
  candidates x c := sum_wave (slope := 7) (by decide) (3 * x + 5 * c) fun q => by ring
  quotient x q := sum_wave (slope := 5) (by decide) (3 * x + 7 * q) fun c => by ring
  summand c q := sum_wave (slope := 3) (by decide) (5 * c + 7 * q) fun x => by ring
  answer s q := sum_wave (slope := -2) (by decide) (5 * s + 7 * q) fun x => by ring
  quotient_difference x difference :=
    sum_wave (slope := 12) (by decide) (3 * x + 7 * difference) fun c => by ring
  summand_difference c difference :=
    sum_wave (slope := 10) (by decide) (5 * c + 7 * difference) fun x => by ring

/-- That wave is right at the pair `(0, 0)`. -/
lemma rightOn_wave : RightOn
    (fun x c q : ZMod 97 => (ZMod.stdAddChar (3 * x + 5 * c + 7 * q) : ℂ).re) 0 0 := by
  intro q wrong
  have norm := AddChar.norm_apply (ZMod.stdAddChar (N := 97)) (7 * q)
  simp only [mul_zero, zero_add, AddChar.map_zero_eq_one, Complex.one_re]
  refine lt_of_le_of_ne (norm ▸ Complex.re_le_norm _) fun top => wrong ?_
  have real := Complex.re_eq_norm.mp (top.trans norm.symm)
  have one : (ZMod.stdAddChar (7 * q) : ℂ) = ZMod.stdAddChar (0 : ZMod 97) := by
    rw [AddChar.map_zero_eq_one, Complex.eq_coe_norm_of_nonneg real, norm, Complex.ofReal_one]
  have all : ∀ q : ZMod 97, 7 * q = 0 → q = 0 + 0 := by decide
  exact all q (ZMod.injective_stdAddChar one)

/-- With the pair `(0, 0)` seen alone, all others are hidden, those with `x = 1` among them. -/
example : 2 ≤ #{c : ZMod 97 | (1, c) ∉ ({(0, 0)} : Finset (ZMod 97 × ZMod 97))} :=
  have : Nontrivial (ZMod 97) := ⟨0, 1, by decide⟩
  isPairTerm_wave.two_le_hidden_of_quotient (fun pair member => by
    rw [mem_singleton.mp member]
    exact rightOn_wave) 1

example : 2 ≤ #{x : ZMod 97 | (x, 1) ∉ ({(0, 0)} : Finset (ZMod 97 × ZMod 97))} :=
  have : Nontrivial (ZMod 97) := ⟨0, 1, by decide⟩
  isPairTerm_wave.two_le_hidden_of_summand (fun pair member => by
    rw [mem_singleton.mp member]
    exact rightOn_wave) 1

end Transformer.TwoBases.TablePrice
