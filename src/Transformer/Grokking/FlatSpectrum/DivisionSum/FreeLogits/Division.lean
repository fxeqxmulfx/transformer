module

public import Mathlib.Analysis.Complex.ExponentialBounds
public import Transformer.Grokking.FlatSpectrum.DivisionSum.Defs
public import Transformer.Grokking.FlatSpectrum.DivisionSum.FreeLogits.Answers

/-!
# Neither complex numbers nor a given wave: `a / b + c` modulo `97` with free logits

Source: the task `(a / b + c) mod 97` of `experiments/capri_milli_v3/README.md` with the
cross-entropy over the `97` residues; openai/grok at 3d64b1d8, `grok/training.py`,
`CustomAdamW.step` and `_step` (a mean loss). The model and the statements are not there.

The model is a product of two real matrices of any width from `98` on. A pair `(a, b)` has a row, and
every summand `c` has a row for each of the `97` residues; the products are the logits. No wave is
given. If a question is seen or not according to `a / b` and `c`, the pairs are of `97` kinds, and one
unit vector is free (`SameCodes`).

`exists_rateBound_free_division`: under `10¹³ · decay ≤ count · ε` and `count · ε · decay ≤ 1 / 100`,
with `count` the number of the seen triples, almost every start of a box has a run of full-batch AdamW
on the mean cross-entropy that ends at right answers to every seen question.

What this leaves open, the largest first.

* The recorded constants. At `ε = 10⁻⁸` and all triples the first condition asks for a decay of at
  most `9 · 10⁻¹⁶`, where the runs have `0.01` or `10⁻⁴`. The proof uses one free vector and one
  entry of the table and bounds every row by the loss at equal logits, which is far from what a
  trained model has. In a small search for bad points, by L-BFGS on the penalized loss with steps down
  the directions of negative curvature, three points at the width `128`, `ε = 10⁻⁸` and `95%` of the
  pairs `(a / b, c)` seen, two at the decay `0.01` and one at `10⁻⁴`, had every seen pair right. That
  is no proof.
* The readout. Here every summand has its own row for a residue, so nothing that is learned at one
  summand helps at another, and the hidden questions stay wrong: `339` of `429`, `341` of `443` and
  `355` of `451` hidden pairs at the three points. In the programs all questions share one readout.
  For the simplest model with a shared readout the second-order points do not all answer the seen
  questions (`SharedReadout`).
* The bound on the rate is not computed, and the batch is the full one.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum.FreeLogits

open Filter Topology MeasureTheory
open Transformer.Grokking.Protocol Transformer.Grokking.Protocol.AdamConvergence

attribute [local instance] fact97

variable {width : Type*} [Fintype width]

/-- The triples whose quotient and summand are in a set of pairs. -/
def askedTriples (asked : Finset (ZMod 97 × ZMod 97)) : Finset Question :=
  {question | (question.1.1 / (question.1.2 : ZMod 97), question.2) ∈ asked}

lemma card_askedTriples_univ : (askedTriples Finset.univ).card = 903264 := by
  rw [askedTriples]
  simp only [Finset.mem_univ, Finset.filter_true]
  exact card_question

lemma log_ninetySeven_le : Real.log 97 ≤ 5 := by
  have small : Real.log 97 ≤ Real.log (2 ^ 7) := Real.log_le_log (by norm_num) (by norm_num)
  rw [Real.log_pow] at small
  have := Real.log_two_lt_d9
  push_cast at small
  linarith

/-- The inequality of `exists_rateBound_free_logits` for `97` summands and the energy `46560`. -/
lemma division_small {unit decay : ℝ} (decay_pos : 0 < decay) (ratio : 10 ^ 13 * decay ≤ unit)
    (strength : unit * decay ≤ 1 / 100) :
    (97 * (46560 / unit) ^ 2 + 5 * (unit * decay) * (1 + decay * 46560 / unit) ^ 2) *
      (5 * (unit * decay) * (1 + decay * 46560 / unit) ^ 2) < 1 / 4 := by
  have unit_pos : 0 < unit := by linarith
  have strength_pos : 0 < unit * decay := mul_pos unit_pos decay_pos
  have bend : decay * 46560 / unit ≤ 1 / 10 ^ 6 := by
    rw [div_le_iff₀ unit_pos]
    linarith
  have bend_nonneg : 0 ≤ decay * 46560 / unit := by positivity
  have square : (1 + decay * 46560 / unit) ^ 2 ≤ 11 / 10 := by nlinarith
  have cost : 5 * (unit * decay) * (1 + decay * 46560 / unit) ^ 2 ≤ 11 / 2 * (unit * decay) := by
    nlinarith
  have cost_nonneg : 0 ≤ 5 * (unit * decay) * (1 + decay * 46560 / unit) ^ 2 := by positivity
  have sends : 97 * (46560 / unit) ^ 2 * (11 / 2 * (unit * decay)) ≤ 1 / 8 := by
    have value : 97 * (46560 / unit) ^ 2 * (11 / 2 * (unit * decay)) =
        97 * 46560 ^ 2 * (11 / 2) * decay / unit := by
      field_simp
    rw [value, div_le_iff₀ unit_pos]
    linarith
  calc _ ≤ (97 * (46560 / unit) ^ 2 + 11 / 2 * (unit * decay)) * (11 / 2 * (unit * decay)) :=
        mul_le_mul (by linarith) cost cost_nonneg (by positivity)
    _ < 1 / 4 := by nlinarith

/-- **Two real matrices with free logits come to answer every seen question of `a / b + c` modulo
`97`, if the decay is small.** The width is at least `98`, `asked` is any set of pairs `(a / b, c)`
that is not empty, the seen questions are all their triples, `count` is the number of these, and the
loss is the mean cross-entropy over them. For `ε, decay > 0` with `10¹³ · decay ≤ count · ε` and
`count · ε · decay ≤ 1 / 100`, all `0 ≤ β₁, β₂ < 1`, every warmup and every box of starts with
`decay · size < 1` there is a bound on the rate, and at every rate below it almost every start of the
box has a run of full-batch AdamW that converges to weights whose largest logit is the right one, for
every seen question.

Not promised: anything at the recorded decays, which are larger than allowed here by a factor above
`10¹¹`; the unseen questions; a readout that all summands share; a value of the bound on the rate. -/
theorem exists_rateBound_free_division (asked : Finset (ZMod 97 × ZMod 97))
    (nonempty : (askedTriples asked).Nonempty) (wide : 98 ≤ Fintype.card width) {eps decay : ℝ}
    (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    (ratio : 10 ^ 13 * decay ≤ (askedTriples asked).card * eps)
    (strength : (askedTriples asked).card * eps * decay ≤ 1 / 100)
    {beta1 beta2 : ℝ} (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1) (beta2_nonneg : 0 ≤ beta2)
    (beta2_lt : beta2 < 1) (warmup : ℕ) {size : ℝ} (size_lt : decay * size < 1) :
    ∃ rateBound > 0, ∀ rate, 0 < rate → rate < rateBound →
      ∀ᵐ start : RowPlace Pair (ZMod 97) (ZMod 97) width → ℝ, (∀ place, |start place| ≤ size) →
        ∃ limit : RowPlace Pair (ZMod 97) (ZMod 97) width → ℝ,
          Tendsto (fun step => (adamRun ⟨rate, warmup, beta1, beta2, eps, decay⟩
            (fun _ => lossField fun weights =>
              bilinearLoss (askedTriples asked) answer weights / (askedTriples asked).card)
                start step).params) atTop (𝓝 limit) ∧
          ∀ question ∈ askedTriples asked, ∀ option, option ≠ answer question →
            bilinearLogit limit question option < bilinearLogit limit question (answer question) := by
  have logarithm := log_ninetySeven_le
  refine exists_rateBound_free_logits (askedTriples asked) (energy := 46560)
    (fun pair : Pair => pair.1 / (pair.2 : ZMod 97)) (fun first second same column => ?_)
      (fun first second same column => ?_) (by rwa [ZMod.card]) (Nat.cast_pos.2 nonempty.card_pos)
        eps_pos decay_pos ?_ ?_ ?_ beta1_nonneg beta1_lt beta2_nonneg beta2_lt warmup size_lt
  · simp only [askedTriples, Finset.mem_filter_univ]
    rw [same]
  · simp only [answer]
    rw [same]
  · rw [card_pair, ZMod.card]
    push_cast
    linarith
  · rw [ZMod.card]
    push_cast
    linarith
  · rw [ZMod.card]
    exact_mod_cast division_small decay_pos ratio strength

/-- All questions, `ε = 10⁻⁸`, the decay `10⁻¹⁶`, the width `98` and starts in `|x i| ≤ 1`. -/
example := exists_rateBound_free_division (width := Fin 98) Finset.univ
  ⟨((0, 1), 0), by simp [askedTriples]⟩ (by simp) (eps := 1 / 10 ^ 8) (decay := 1 / 10 ^ 16)
  (by norm_num) (by norm_num) (by rw [card_askedTriples_univ]; norm_num)
  (by rw [card_askedTriples_univ]; norm_num) (beta1 := 9 / 10) (beta2 := 49 / 50) (by norm_num)
  (by norm_num) (by norm_num) (by norm_num) 10 (size := 1) (by norm_num)

end Transformer.Grokking.FlatSpectrum.DivisionSum.FreeLogits
