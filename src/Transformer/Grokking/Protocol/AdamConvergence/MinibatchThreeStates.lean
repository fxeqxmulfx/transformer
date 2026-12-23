module

public import Transformer.Grokking.Protocol.AdamConvergence.MinibatchReadout

/-!
# Three samples with one gradient at a normalized readout have the state zero

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`, for the readout with
RMS-normalized rows and the cross-entropy. `MinibatchSamples` shows that at a limit of a minibatch
run all samples have the same gradient. This file says what that means at such a readout.

By `MinibatchReadout` the gradient of a sample at the row of a class that it reads nowhere else is
`(probability of the class - [the class is the answer]) · J x` for the state `x` of the sample, and
`J` is linear and injective. The factor is negative for the answer and positive for every other
class. Take three samples whose answers are `c₁`, `c₂` and a third class, with one gradient at the
rows of `c₁` and `c₂`. At `c₁` the state of the first sample is a negative multiple of the third
state; at `c₂` it is a positive multiple of the third state. So the first and the third state are
zero, and likewise the second: **all three states are zero** (`states_eq_zero_of_common_slopes`),
and all classes have the logit `0`.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Transformer.Grokking.Geometry (probability probability_pos sum_probability)

variable {channel category : Type*} [Fintype channel] [Fintype category] [DecidableEq category]

omit [Fintype category] [DecidableEq category] in
/-- Equal multiples of two slopes come from equal multiples of the states. -/
lemma mul_state_eq_of_mul_slope_eq {epsilon left right : ℝ} (epsilon_pos : 0 < epsilon)
    {first second row : channel → ℝ} (equal : ∀ entry, left * readoutSlope epsilon first row entry =
      right * readoutSlope epsilon second row entry) (entry : channel) :
    left * first entry = right * second entry := by
  have difference := eq_zero_of_readoutSlope_eq_zero epsilon_pos
    (state := fun other => left * first other + -right * second other) (row := row)
    (fun entry => by rw [readoutSlope_combination, equal entry]; ring) entry
  linarith

omit [DecidableEq category] in
/-- With two classes no probability is `1`. -/
lemma probability_lt_one_of_ne (logits : category → ℝ) {name other : category}
    (different : other ≠ name) : probability logits name < 1 := by
  classical
  rw [← sum_probability logits name, ← Finset.add_sum_erase _ _ (Finset.mem_univ name)]
  exact lt_add_of_pos_right _ (Finset.sum_pos (fun other _ => probability_pos logits other)
    ⟨other, Finset.mem_erase.2 ⟨different, Finset.mem_univ other⟩⟩)

/-- **Three samples with one gradient at the rows of two of their answers have the state zero.** The
answers are `one`, `two` and a third class; the hypothesis is the equality of the derivatives of
`hasDerivAt_readoutLoss` at the rows of `one` and `two`. -/
theorem states_eq_zero_of_common_slopes {epsilon : ℝ} (epsilon_pos : 0 < epsilon)
    (rows : category → channel → ℝ) {one two third : category} (one_ne_two : one ≠ two)
    (one_ne_third : one ≠ third) (two_ne_third : two ≠ third) (logits : Fin 3 → category → ℝ)
    (states : Fin 3 → channel → ℝ)
    (common : ∀ name, name = one ∨ name = two → ∀ first second entry,
      (probability (logits first) name - if name = ![one, two, third] first then 1 else 0) *
          readoutSlope epsilon (states first) (rows name) entry =
        (probability (logits second) name - if name = ![one, two, third] second then 1 else 0) *
          readoutSlope epsilon (states second) (rows name) entry) :
    ∀ sample entry, states sample entry = 0 := by
  have at_one := fun first second => mul_state_eq_of_mul_slope_eq epsilon_pos
    (common one (Or.inl rfl) first second)
  have at_two := fun first second => mul_state_eq_of_mul_slope_eq epsilon_pos
    (common two (Or.inr rfl) first second)
  have first_third := at_one 0 2
  have second_third := at_two 1 2
  have crossed := at_two 0 2
  simp only [Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val, ite_true,
    one_ne_third, two_ne_third, one_ne_two.symm, ite_false,
    sub_zero] at first_third second_third crossed
  have first_neg := sub_neg.2 (probability_lt_one_of_ne (logits 0) one_ne_two.symm)
  have second_neg := sub_neg.2 (probability_lt_one_of_ne (logits 1) one_ne_two)
  have positive := fun sample name => probability_pos (logits sample) name
  have third_zero : ∀ entry, states 2 entry = 0 := fun entry => by
    have opposite := first_third entry
    have aligned := crossed entry
    by_contra nonzero
    have square : 0 < states 2 entry ^ 2 := by positivity
    have product : (probability (logits 0) one - 1) * probability (logits 0) two *
        (states 0 entry ^ 2) = probability (logits 2) one * probability (logits 2) two *
          states 2 entry ^ 2 := by
      calc _ = ((probability (logits 0) one - 1) * states 0 entry) *
            (probability (logits 0) two * states 0 entry) := by ring
        _ = _ := by rw [opposite, aligned]; ring
    have below : (probability (logits 0) one - 1) * probability (logits 0) two *
        (states 0 entry ^ 2) ≤ 0 :=
      mul_nonpos_of_nonpos_of_nonneg (mul_neg_of_neg_of_pos first_neg (positive 0 two)).le
        (sq_nonneg _)
    linarith [mul_pos (mul_pos (positive 2 one) (positive 2 two)) square]
  intro sample entry
  fin_cases sample
  · exact (mul_eq_zero.1 ((first_third entry).trans (by rw [third_zero, mul_zero]))).resolve_left
      first_neg.ne
  · exact (mul_eq_zero.1 ((second_third entry).trans (by rw [third_zero, mul_zero]))).resolve_left
      second_neg.ne
  · exact third_zero entry

/-! The witness: two channels and three classes with the rows `(1, 0)`, `(0, 1)`, `(1, 1)`. -/

example := states_eq_zero_of_common_slopes (epsilon := 1) one_pos ![![1, 0], ![0, 1], ![(1 : ℝ), 1]]
  (one := 0) (two := 1) (third := 2) (by decide) (by decide) (by decide) 0
  (0 : Fin 3 → Fin 2 → ℝ) fun _ _ _ _ _ => by simp [readoutSlope]

example (entry : Fin 2) := mul_state_eq_of_mul_slope_eq (epsilon := 1) one_pos (left := 2)
  (right := 1) (first := ![1, 0]) (second := ![2, 0]) (row := 0)
  (fun other => by fin_cases other <;> simp [readoutSlope, div_eq_mul_inv]) entry

example := probability_lt_one_of_ne ![(0 : ℝ), 5] (name := 1) (other := 0) (by decide)

end Transformer.Grokking.Protocol.AdamConvergence
