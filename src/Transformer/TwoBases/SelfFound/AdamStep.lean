module

public import Transformer.Grokking.Protocol.AdamConvergence.MinibatchPath
public import Transformer.TwoBases.SelfFound.BatchUnread
public import Transformer.TwoBases.SelfFound.JointWatchStep

/-!
# The steps of AdamW on both layers

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`;
`experiments/capri_milli_v2/capri_milli_v2.cu`, `adamw`, for the update, whose moments start at `0`
and are corrected for that.

AdamW divides every real number of the network by a number of its own. So the complex weights are
split into real and imaginary parts.

* `fromParts`, `toParts`: a network and the list of its real numbers. `inner_fromParts` and
  `norm_sq_fromParts`: products and squares are the same on both sides.
* `adamDirection`: where an update of AdamW goes for each unit of its rate, turned round: the weight
  decay `wear` times the weights and the corrected first moment over the root of the corrected
  second one plus `eps`.
* `path_step`: an update of a path of AdamW (`IsMinibatchPath`) is minus the rate times this.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open Transformer.Grokking.AdamW
open Transformer.Grokking.Protocol.AdamConvergence
open Transformer.Grokking.FlatSpectrum.DivisionSum

variable {k l : Type*}

/-- One real number of a network: a place and which part of the weight there, `0` for the real one
and `1` for the imaginary one. -/
abbrev Part (k l : Type*) := Place k l × Fin 2

/-- The network with these real numbers. -/
def fromParts (parts : Part k l → ℝ) : AllWeights k l :=
  WithLp.toLp 2 fun place => ⟨parts (place, 0), parts (place, 1)⟩

/-- The real numbers of a network. -/
def toParts (weights : AllWeights k l) : Part k l → ℝ
  | (place, 0) => (weights place).re
  | (place, 1) => (weights place).im

@[simp] lemma fromParts_toParts (weights : AllWeights k l) :
    fromParts (toParts weights) = weights := rfl

@[simp] lemma toParts_fromParts (parts : Part k l → ℝ) : toParts (fromParts parts) = parts := by
  funext ⟨place, part⟩
  fin_cases part <;> rfl

lemma fromParts_sub (parts other : Part k l → ℝ) :
    fromParts (fun part => parts part - other part) = fromParts parts - fromParts other := rfl

lemma fromParts_smul (scale : ℝ) (parts : Part k l → ℝ) :
    fromParts (fun part => scale * parts part) = scale • fromParts parts := by
  ext place
  apply Complex.ext <;> simp [fromParts]

variable [Fintype k] [Fintype l]

/-- Products of networks, from their real numbers. -/
lemma inner_fromParts (parts other : Part k l → ℝ) :
    inner ℝ (fromParts parts) (fromParts other) = ∑ part, parts part * other part := by
  rw [PiLp.inner_apply, Fintype.sum_prod_type]
  refine sum_congr rfl fun place _ => ?_
  rw [Fin.sum_univ_two, Complex.inner]
  simp only [fromParts, Complex.mul_re, Complex.conj_re, Complex.conj_im]
  ring

lemma norm_sq_fromParts (parts : Part k l → ℝ) :
    ‖fromParts parts‖ ^ 2 = ∑ part, parts part ^ 2 := by
  rw [← real_inner_self_eq_norm_sq, inner_fromParts]
  exact sum_congr rfl fun part _ => (sq _).symm

/-- **Where an update of AdamW goes for each unit of its rate**, turned round. Only the rate of the
update itself is left out: the weights and the moments are those that it finds and makes. -/
noncomputable def adamDirection (wear beta1 beta2 eps : ℝ)
    (fields : ℕ → (Part k l → ℝ) → Part k l → ℝ) (path : ℕ → Part k l → ℝ) (step : ℕ)
    (part : Part k l) : ℝ :=
  wear * path step part +
    historyDirection beta1 beta2 eps (seenGradient fields path part) (step + 1)

omit [Fintype k] [Fintype l] in
/-- **An update of a path of AdamW** is minus its rate times `adamDirection`. -/
lemma path_step {rates : ℕ → ℝ} {wear beta1 beta2 eps : ℝ}
    {fields : ℕ → (Part k l → ℝ) → Part k l → ℝ} {path : ℕ → Part k l → ℝ}
    (updates : IsMinibatchPath rates (fun _ => wear) beta1 beta2 eps fields path) (step : ℕ) :
    fromParts (path (step + 1)) - fromParts (path step) =
      -(rates (step + 1) • fromParts (adamDirection wear beta1 beta2 eps fields path step)) := by
  rw [← fromParts_sub, ← fromParts_smul, ← neg_one_smul ℝ, ← fromParts_smul]
  congr 1
  funext part
  rw [updates step part, adamDirection]
  ring

/-- The gradient of the loss, as the list of numbers that an update of AdamW without batches
sees. -/
noncomputable def wholeSlope (decay : ℝ) (parts : Part k l → ℝ) : Part k l → ℝ :=
  toParts (gradient (jointLoss decay) (fromParts parts))

omit [Fintype k] [Fintype l] in
/-- The first direction from zero moments: every number is divided by its own size and `eps`. -/
lemma adamDirection_zero {wear beta1 beta2 eps : ℝ} (beta1_ne : beta1 ≠ 1) (beta2_ne : beta2 ≠ 1)
    (fields : ℕ → (Part k l → ℝ) → Part k l → ℝ) (path : ℕ → Part k l → ℝ) (part : Part k l) :
    adamDirection wear beta1 beta2 eps fields path 0 part =
      wear * path 0 part + fields 1 (path 0) part / (|fields 1 (path 0) part| + eps) := by
  have one : 1 - beta1 ≠ 0 := sub_ne_zero.mpr beta1_ne.symm
  have two : 1 - beta2 ≠ 0 := sub_ne_zero.mpr beta2_ne.symm
  rw [adamDirection, historyDirection, zero_add, pow_one, pow_one]
  simp only [firstMomentAt, secondMomentAt, momentAt, seenGradient]
  simp only [mul_zero, zero_add, mul_div_cancel_left₀ _ one, mul_div_cancel_left₀ _ two,
    Real.sqrt_sq_eq_abs]

example (weights : AllWeights (Fin 97) (Fin 97)) : ‖weights‖ ^ 2 =
    ∑ part, toParts weights part ^ 2 := by
  rw [← norm_sq_fromParts, fromParts_toParts]

/-- A run on all questions from the network whose weights are all `1`, with the moments, `eps`, the
weight decay and the largest rate of the recorded runs, here from the first update on. -/
example := path_step (k := Fin 97) (l := Fin 97) (isMinibatchPath_scheduledAdamRun
  (fun _ => 1 / 100) (fun _ => 1 / 100) (9 / 10) (49 / 50) (1 / 10 ^ 8)
    (fun _ => wholeSlope (1 / 100)) fun _ => 1) 5

end Transformer.TwoBases.SelfFound
