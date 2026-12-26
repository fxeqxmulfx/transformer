module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.AdamLargeDecay

/-!
# Which constants the second-order theorem about AdamW allows

Source: openai/grok at 3d64b1d8, `grok/training.py`: `CustomAdamW.step`, `_scheduler_lr` and
`configure_optimizers` (`eps = 10⁻⁸`, weight decay `1` in the paper's runs with decay, a mean loss);
`experiments/capri_milli_v2/capri_milli_v2.cu` (`ε = 10⁻⁸`, decay `10⁻⁴` by default) and the README
of `experiments/capri_milli_v3` (decay `0.01`); the task `(a / b + c) mod 97`.

`Learnable.exists_second_order_answers` promises a `threshold > 0` with `ε · decay < threshold` and
`decay < threshold · ε`, and gives no number. Can the recorded constants meet the two conditions?

* Together they force `decay < threshold`, whatever `ε` is and whatever unit the loss has
  (`decay_lt_threshold`).
* Every threshold with the property is below `31` (`threshold_lt_of_second_order_answers`): at
  `ε = 1` and decay `30` the zero factors satisfy both the identity of a limit and the bound on the
  second-order form, and they answer nothing.
* So at `ε = 10⁻⁸` with half the sum of the squared errors as the loss, decays from `3.1 · 10⁻⁷` on
  are excluded, the recorded `1`, `0.01` and `10⁻⁴` among them. With the mean over `count ≤ 903264`
  questions `count · ε` stands for `ε`, and the decay `1` is excluded
  (`recorded_constants_excluded`); for `0.01` and `10⁻⁴` this bound does not decide.
* The threshold that the proof takes is far smaller: at most `1 / (320 · 903264) < 3.5 · 10⁻⁹`, by
  the bound `80 ‖K‖_S1² · threshold ≤ slack² ≤ 1 / 4` in it with `‖K‖_S1² = 903264`. This is read
  off the proof and is not a theorem. By the first point it excludes all three recorded decays for
  every `ε` and every unit of the loss.
* `Learnable.exists_adamW_answers`, about runs, has its own threshold, for which only the bound
  `952` is proved (`threshold_lt_of_run_answers`). For a mean over `451632` questions or more it
  excludes none of the recorded decays.

What this says is that the hypotheses of the second-order theorem fail with the summed loss at the
recorded constants, and with a mean at the decay `1`. It does not say that the trained model then
answers wrongly. In these cases nothing is proved about the answers at the complex width `128`.
In a model wider than `9409` the condition `decay < threshold · ε` is not needed (`AdamWideSeen`,
`AdamWideHidden`).

For the mean with the decay `0.01` or `10⁻⁴`, which the bound `31` does not exclude, the seen
questions are answered at the complex width `128` (`AdamRecorded`). About the unseen ones nothing is
known at that width; those with the answer `0` are answered from some width on (`AdamWideZero`).
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum

open Matrix
open Transformer.Grokking.FlatSpectrum.Training
open Transformer.Grokking.Protocol.AdamConvergence

attribute [local instance] fact97

/-- **The two conditions on the constants force `decay < threshold`**: multiply the first,
`ε · decay < threshold`, by `threshold` and the second, `decay < threshold · ε`, by `decay`. -/
theorem decay_lt_threshold {eps decay threshold : ℝ} (decay_pos : 0 < decay)
    (threshold_pos : 0 < threshold) (strength_lt : eps * decay < threshold)
    (decay_lt : decay < threshold * eps) : decay < threshold := by
  nlinarith [mul_lt_mul_of_pos_left strength_lt threshold_pos,
    mul_lt_mul_of_pos_left decay_lt decay_pos]

/-- **The second-order form at the zero factors** is at least `(ε · decay - 950.5) |d|²`, for every
set `Ω` of seen questions and every width. -/
theorem le_penalizedCurvature_zero (Ω : Set Question) {k : Type*} [Fintype k] {eps decay : ℝ}
    (eps_pos : 0 < eps) (direction : (Pair × k ⊕ ZMod 97 × k) × Bool → ℝ) :
    (eps * decay - 1901 / 2) * ∑ position, direction position ^ 2 ≤
      penalizedCurvature (pairField fun X => mask Ω (X - answerKernel)) eps decay (pairCoords 0 0)
        direction := by
  rw [← pairCoords_coords direction, penalizedCurvature, sum_fderiv_pairField_mask_mul]
  set A := coordsU direction
  set B := coordsV direction
  have squares : ∑ position, pairCoords A B position ^ 2 = frobeniusSq A + frobeniusSq B := by
    simp_rw [sq]
    rw [sum_pairCoords_mul, pairing_self, pairing_self]
  have weights : ∑ position, (|pairField (fun X => mask Ω (X - answerKernel))
      (pairCoords (0 : Matrix Pair k ℂ) 0) position| + eps) ^ 2 / eps * pairCoords A B position ^ 2 =
        eps * (frobeniusSq A + frobeniusSq B) := by
    rw [pairField_pairCoords, Matrix.mul_zero, Matrix.mul_zero, pairCoords_zero, ← squares,
      Finset.mul_sum]
    refine Finset.sum_congr rfl fun position _ => ?_
    rw [Pi.zero_apply, abs_zero, zero_add, sq eps, mul_div_cancel_right₀ _ eps_pos.ne']
  have most := (abs_le.1 (abs_pairing_mask_answerKernel_le Ω A B)).2
  have product_nonneg := frobeniusSq_nonneg
    (mask Ω (A * (0 : Matrix (ZMod 97) k ℂ)ᴴ + (0 : Matrix Pair k ℂ) * Bᴴ))
  have loss : pairing (mask Ω ((0 : Matrix Pair k ℂ) * (0 : Matrix (ZMod 97) k ℂ)ᴴ - answerKernel))
      (A * Bᴴ) = -pairing (mask Ω answerKernel) (A * Bᴴ) := by
    have empty : mask Ω (0 : Matrix Pair (ZMod 97) ℂ) = 0 := by
      ext
      simp [mask]
    rw [Matrix.zero_mul, mask_sub, empty, pairing_sub_left, pairing_zero_left, zero_sub]
  rw [weights, squares, loss]
  linarith

/-- **Every threshold of `Learnable.exists_second_order_answers` is below `31`**, for every set `Ω`
and already at the width `98`: at `ε = 1` and decay `30` the zero factors satisfy all hypotheses and
answer nothing. -/
theorem threshold_lt_of_second_order_answers {Ω : Set Question} {threshold : ℝ}
    (answers : ∀ eps decay : ℝ, 0 < eps → 0 < decay → eps * decay < threshold →
      decay < threshold * eps → ∀ (U : Matrix Pair (Fin 98) ℂ) (V : Matrix (ZMod 97) (Fin 98) ℂ),
        (∀ q, decay * pairCoords U V q =
          -(pairField (fun X => mask Ω (X - answerKernel)) (pairCoords U V) q /
            (|pairField (fun X => mask Ω (X - answerKernel)) (pairCoords U V) q| + eps))) →
        (∀ direction, -(eps * decay * threshold) * ∑ q, direction q ^ 2 ≤ penalizedCurvature
          (pairField fun X => mask Ω (X - answerKernel)) eps decay (pairCoords U V) direction) →
        ∀ question, Answers (U * Vᴴ) question) :
    threshold < 31 := by
  by_contra small
  have large : 31 ≤ threshold := not_lt.1 small
  have wrong := answers 1 30 one_pos (by norm_num) (by linarith) (by linarith) 0 0 (fun position => by
      rw [pairField_pairCoords, Matrix.mul_zero, Matrix.mul_zero, pairCoords_zero]
      simp) (fun direction => by
      refine le_trans (mul_le_mul_of_nonneg_right ?_ (Finset.sum_nonneg fun _ _ => sq_nonneg _))
        (le_penalizedCurvature_zero Ω one_pos direction)
      linarith) ((0, 1), 0)
  rw [Matrix.zero_mul] at wrong
  exact not_answers_zero _ wrong

/-- **The recorded constants fail `decay < threshold · ε`** at `ε = 10⁻⁸` for every threshold below
`31`: with the summed loss for every decay from `3.1 · 10⁻⁷` on, so for `1`, `0.01` and `10⁻⁴`; and
for the decay `1` also with the mean over at most `903264` questions, where `count · ε` stands for
`ε`. -/
theorem recorded_constants_excluded {threshold : ℝ} (threshold_lt : threshold < 31) :
    (∀ decay : ℝ, 31 / 10 ^ 8 ≤ decay → ¬ decay < threshold * (1 / 10 ^ 8)) ∧
      ∀ count : ℝ, 0 < count → count ≤ 903264 → ¬ 1 < threshold * (count * (1 / 10 ^ 8)) := by
  refine ⟨fun decay large => ?_, fun count count_pos count_le => ?_⟩
  · linarith
  · have := mul_lt_mul_of_pos_right threshold_lt count_pos
    linarith

example := decay_lt_threshold (eps := 1) (decay := 1) (threshold := 2) one_pos two_pos (by norm_num)
  (by norm_num)

example := le_penalizedCurvature_zero Set.univ (k := Fin 98) (eps := 1) (decay := 30) one_pos 1

/-- The threshold of the theorem for the questions whose answer is not `0`: the recorded decay `1`
is excluded for every mean and the recorded decay `0.01` for the sum. -/
example : ∃ threshold > (0 : ℝ), threshold < 31 ∧ ¬ (1 / 100 : ℝ) < threshold * (1 / 10 ^ 8) := by
  obtain ⟨threshold, threshold_pos, answers⟩ :=
    learnable_answer_ne_zero.exists_second_order_answers.{0}
  have small : threshold < 31 := threshold_lt_of_second_order_answers
    fun eps decay eps_pos decay_pos strength_lt decay_lt =>
      answers eps decay eps_pos decay_pos strength_lt decay_lt (Fin 98) (by simp)
  exact ⟨threshold, threshold_pos, small, (recorded_constants_excluded small).1 _ (by norm_num)⟩

end Transformer.Grokking.FlatSpectrum.DivisionSum
