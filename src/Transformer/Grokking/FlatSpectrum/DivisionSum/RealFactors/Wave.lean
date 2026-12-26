module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.AdamWideRun
public import Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors.Answers
public import Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors.Runs

/-!
# Two real matrices trained on the wave of `a / b + c`

Source: the task `(a / b + c) mod 97` of `experiments/capri_milli_v3/README.md`; openai/grok at
3d64b1d8, `grok/training.py`, `CustomAdamW.step` and `_step` (a mean loss). The model is not there.

`realOutput` is the output, `realWaveLoss` the loss, and `RealRunAnswers` is what the theorems of
`Recorded` say about the runs of AdamW. The definitions are written out in the real numbers of the
model, and `realWaveLoss_eq` says that the loss is that of `Model` for the table `waveTable`.
`realOutput_two_units` has the table itself with two units, so the table does not need the width `128` of
`Recorded`. The width `2` is too small for the theorem all the same: for some seen sets there are
second-order limits at it that answer seen questions wrongly (`TwoUnits`). From which width below `128` on it
holds is not known.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors

open Matrix Filter Topology MeasureTheory
open Transformer.Grokking.FlatSpectrum.Training
open Transformer.Grokking.Protocol Transformer.Grokking.Protocol.AdamConvergence

attribute [local instance] fact97

variable {width : Type*} [Fintype width]

/-- **The output of two real matrices.** A pair `(a, b)` has a row of `width` real numbers and a
summand two; the real and the imaginary part of the output are the two dot products. -/
def realOutput (weights : RealPlace (ZMod 97) Pair width → ℝ) : Matrix Pair (ZMod 97) ℂ :=
  of fun pair summand =>
    ⟨∑ unit, weights (.inl ((summand, unit), false)) * weights (.inr (pair, unit)),
      ∑ unit, weights (.inl ((summand, unit), true)) * weights (.inr (pair, unit))⟩

/-- **The loss**: half the sum of the squared distances of the outputs from the wave `ψ(a / b + c)`
over the seen questions, divided by `count`. -/
noncomputable def realWaveLoss (Ω : Set Question) (count : ℝ)
    (weights : EuclideanSpace ℝ (RealPlace (ZMod 97) Pair width)) : ℝ :=
  fitLoss Ω answerKernel (realOutput (WithLp.ofLp weights)) / count

lemma realOutput_eq (weights : RealPlace (ZMod 97) Pair width → ℝ) :
    realOutput weights = (readoutOf weights * (asComplex (codeOf weights))ᴴ)ᵀ := by
  ext pair summand
  rw [transpose_apply, Matrix.mul_apply]
  simp only [conjTranspose_apply, asComplex_apply, Complex.star_def, Complex.conj_ofReal]
  apply Complex.ext <;> simp [realOutput, readoutOf, codeOf]

/-- The squared loss of a transposed table. -/
lemma fitLoss_swap {m n : Type*} [Fintype m] [Fintype n] (Ω : Set (m × n))
    (table product : Matrix n m ℂ) :
    fitLoss Ω tableᵀ productᵀ = fitLoss (Prod.swap ⁻¹' Ω) table product := by
  simp only [fitLoss, frobeniusSq]
  congr 1
  rw [Finset.sum_comm]
  rfl

lemma answerKernel_eq_transpose : answerKernel = waveTableᵀ := by
  ext pair summand
  rw [transpose_apply, waveTable_apply]
  rfl

/-- The loss is that of the general real model at the transposed table. -/
lemma realWaveLoss_eq (Ω : Set Question) (count : ℝ) : realWaveLoss (width := width) Ω count =
    fun weights => realPairLoss (Prod.swap ⁻¹' Ω) waveTable weights / count := by
  funext weights
  rw [realWaveLoss, realPairLoss_apply, realOutput_eq, answerKernel_eq_transpose, fitLoss_swap]

/-- **Full-batch AdamW on the mean loss of two real matrices ends at weights that answer the
questions of `goal`.** The loss is `realWaveLoss Ω count`. For all `0 ≤ β₁, β₂ < 1`, every warmup
and every box `|x i| ≤ size` with `decay · size < 1` there is a `rateBound > 0` such that at every
constant rate below it (after the warmup) almost every start of the box has a run that converges,
its limit answers every question of `goal`, and from some step on the model does. The width counts
real numbers. The bound on the rate is not computed. -/
def RealRunAnswers (Ω goal : Set Question) (count eps decay : ℝ) (width : Type*) [Fintype width] :
    Prop :=
  ∀ beta1 beta2 : ℝ, 0 ≤ beta1 → beta1 < 1 → 0 ≤ beta2 → beta2 < 1 → ∀ (warmup : ℕ) (size : ℝ),
    decay * size < 1 → ∃ rateBound > 0, ∀ rate, 0 < rate → rate < rateBound →
      ∀ᵐ start : RealPlace (ZMod 97) Pair width → ℝ, (∀ place, |start place| ≤ size) →
        let run := fun step => (adamRun ⟨rate, warmup, beta1, beta2, eps, decay⟩
          (fun _ => lossField (realWaveLoss Ω count)) start step).params
        ∃ limit, Tendsto run atTop (𝓝 limit) ∧
          (∀ question ∈ goal, Answers (realOutput limit) question) ∧
          ∀ᶠ step in atTop, ∀ question ∈ goal, Answers (realOutput (run step)) question

lemma continuous_realOutput :
    Continuous (realOutput : (RealPlace (ZMod 97) Pair width → ℝ) → Matrix Pair (ZMod 97) ℂ) := by
  refine continuous_matrix fun pair summand => ?_
  simp only [realOutput, of_apply, Complex.mk_eq_add_mul_I]
  fun_prop

/-- **Two units have the table as their output**: the code of a pair is the cosine and the sine of its
quotient, and each of the two rows of a summand turns them by its own angle. -/
theorem realOutput_two_units :
    ∃ weights : RealPlace (ZMod 97) Pair (Fin 2) → ℝ, realOutput weights = answerKernel := by
  refine ⟨Sum.elim (fun place => reIm (ZMod.stdAddChar place.1.1 * ![1, Complex.I] place.1.2) place.2)
    fun place => reIm (ZMod.stdAddChar (place.1.1 / (place.1.2 : ZMod 97)))
      (![false, true] place.2), ?_⟩
  ext pair summand
  rw [answerKernel_eq_vecMulVec, vecMulVec_apply]
  apply Complex.ext <;>
    simp [realOutput, reIm, Fin.sum_univ_two, Complex.mul_re, Complex.mul_im] <;> ring

end Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors
