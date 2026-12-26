module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.FreeLogits.Entry
public import Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors.Runs

/-!
# With free logits and the cross-entropy a small decay brings right answers

Source: openai/grok at 3d64b1d8, `grok/training.py`, `CustomAdamW.step` and `_step` (a mean loss). The
statements are not there.

* `logit_lt_of_residual`: a residual of the label with a square below `1 / 4` means a probability
  above `1 / 2`, so the logit of the label is the largest.
* `exists_rateBound_free_logits`: full-batch AdamW on the mean cross-entropy of a product of two real
  matrices. If there are fewer kinds of pairs than units and the constants satisfy one inequality,
  almost every start of a box has a run that ends at right answers to every seen question. The
  inequality is satisfied for a fixed `ε` once the decay is small.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum.FreeLogits

open Filter Topology MeasureTheory
open Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors
open Transformer.Grokking.Geometry (probability probability_pos sum_probability)
open Transformer.Grokking.Protocol Transformer.Grokking.Protocol.AdamConvergence
open Transformer.Landscape.Neural (sum_exp_pos)

variable {pair summand candidate width : Type*} [Fintype candidate] [Fintype width]
  [DecidableEq candidate] {label : pair × summand → candidate}
  {weights : RowPlace pair summand candidate width → ℝ}

/-- **A small residual of the label is a right answer.** -/
theorem logit_lt_of_residual {question : pair × summand}
    (small : residual label weights question (label question) ^ 2 < 1 / 4) {option : candidate}
    (different : option ≠ label question) :
    bilinearLogit weights question option < bilinearLogit weights question (label question) := by
  have total := sum_probability (bilinearLogit weights question) (label question)
  have two := Finset.add_le_sum (s := Finset.univ) (f := probability (bilinearLogit weights question))
    (fun other _ => (probability_pos _ other).le) (Finset.mem_univ option)
      (Finset.mem_univ (label question)) different
  rw [total] at two
  have large : 1 / 2 < probability (bilinearLogit weights question) (label question) := by
    rw [residual, ite_eq_left rfl] at small
    nlinarith
  have less : probability (bilinearLogit weights question) option <
      probability (bilinearLogit weights question) (label question) := by linarith
  exact Real.exp_lt_exp.1 ((div_lt_div_iff_of_pos_right (sum_exp_pos _ option)).1 less)

variable [Fintype pair] [Fintype summand] [DecidableEq pair] [DecidableEq summand]

/-- **Full-batch AdamW on the cross-entropy of free logits comes to answer the seen questions.** The
logits are the products of two real matrices, a row for each pair and one for each summand and
candidate; the loss is the sum of the cross-entropies over `seen`, divided by `count`. Every pair has
a kind that says its answers and the summands it is seen with, and there are fewer kinds than units.
`energy` is at least `log |candidates|` times the number of the pairs and times that of the summands,
and the constants satisfy `small`, with `unit = count · ε`.

Not promised: a value of the bound on the rate; the unseen questions; anything for constants that
fail `small`; a readout that all summands share. -/
theorem exists_rateBound_free_logits (seen : Finset (pair × summand)) {kind : Type*} [Fintype kind]
    (kindOf : pair → kind) (sameSeen : ∀ first second, kindOf first = kindOf second → ∀ column,
      (first, column) ∈ seen ↔ (second, column) ∈ seen)
    (sameLabel : ∀ first second, kindOf first = kindOf second → ∀ column,
      label (first, column) = label (second, column))
    (wide : Fintype.card kind < Fintype.card width) {count eps decay energy : ℝ}
    (count_pos : 0 < count) (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    (pairs_le : Fintype.card pair * Real.log (Fintype.card candidate) ≤ energy)
    (summands_le : Fintype.card summand * Real.log (Fintype.card candidate) ≤ energy)
    (small : (Fintype.card summand * (energy / (count * eps)) ^ 2 +
      5 * (count * eps * decay) * (1 + decay * energy / (count * eps)) ^ 2) *
        (5 * (count * eps * decay) * (1 + decay * energy / (count * eps)) ^ 2) < 1 / 4)
    {beta1 beta2 : ℝ} (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1) (beta2_nonneg : 0 ≤ beta2)
    (beta2_lt : beta2 < 1) (warmup : ℕ) {size : ℝ} (size_lt : decay * size < 1) :
    ∃ rateBound > 0, ∀ rate, 0 < rate → rate < rateBound →
      ∀ᵐ start : RowPlace pair summand candidate width → ℝ, (∀ place, |start place| ≤ size) →
        ∃ limit : RowPlace pair summand candidate width → ℝ,
          Tendsto (fun step => (adamRun ⟨rate, warmup, beta1, beta2, eps, decay⟩
            (fun _ => lossField fun weights => bilinearLoss seen label weights / count)
              start step).params) atTop (𝓝 limit) ∧
          ∀ question ∈ seen, ∀ option, option ≠ label question →
            bilinearLogit limit question option < bilinearLogit limit question (label question) := by
  have unit_pos : 0 < count * eps := mul_pos count_pos eps_pos
  have energy_nonneg : 0 ≤ energy := le_trans (by positivity) pairs_le
  have margin_pos : 0 < count * eps * decay := mul_pos unit_pos decay_pos
  obtain ⟨rateBound, rateBound_pos, converges⟩ := adamW_converges_to_second_order
    (analyticAt_bilinearLoss (width := width) seen label) warmup beta1_nonneg beta1_lt beta2_nonneg
      beta2_lt unit_pos decay_pos size_lt margin_pos
  refine ⟨rateBound, rateBound_pos, fun rate rate_pos rate_lt => ?_⟩
  filter_upwards [converges rate rate_pos rate_lt] with start run_converges start_le
  obtain ⟨limit, tends, balance, curved⟩ := run_converges start_le
  rw [lossField_div fun point => (analyticAt_bilinearLoss seen label point).differentiableAt]
  simp only [adamRun_div_params ⟨rate, warmup, beta1, beta2, eps, decay⟩ count_pos
    (fun _ => lossField (bilinearLoss seen label)) start]
  refine ⟨limit, tends, fun question member option different => logit_lt_of_residual ?_ different⟩
  obtain ⟨vector, length, kernel⟩ := exists_unit_kernel kindOf unit_pos decay_pos balance sameSeen
    sameLabel wide
  refine lt_of_le_of_lt ((residual_sq_le unit_pos decay_pos margin_pos.le balance curved length kernel
    pairs_le summands_le member (label question)).trans ?_) small
  have square : 1 ≤ (1 + decay * energy / (count * eps)) ^ 2 :=
    one_le_pow₀ (le_add_of_nonneg_right (by positivity))
  have costs : 4 * (count * eps * decay) * (1 + decay * energy / (count * eps)) ^ 2 +
      count * eps * decay ≤
        5 * (count * eps * decay) * (1 + decay * energy / (count * eps)) ^ 2 := by
    nlinarith [mul_le_mul_of_nonneg_left square margin_pos.le]
  gcongr

end Transformer.Grokking.FlatSpectrum.DivisionSum.FreeLogits
