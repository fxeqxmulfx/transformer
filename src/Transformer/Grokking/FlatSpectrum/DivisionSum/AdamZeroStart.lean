module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.AdamAnswers

/-!
# From the zero factors AdamW never answers a question

Source: openai/grok at 3d64b1d8, `grok/training.py`, `CustomAdamW.step`; the task
`(a / b + c) mod 97` of `experiments/capri_milli_v3/README.md`. `Learnable.exists_adamW_answers`
speaks of almost every start. It cannot speak of every start: at `U = 0`, `V = 0` both blocks `G V`
and `Gᴴ U` of the gradient are zero, so the run never moves, and the model `0` gives the same score
to all candidates (`not_answers_of_zero_start`). This holds for every set of seen questions, every
width and all regular constants of the optimizer (a rate other than `0`, `0 ≤ β₁, β₂ < 1` and
`ε > 0`), with any decay. For `ε · decay ≥ 951` every convergent run ends at these factors, whatever
its start (`AdamLargeDecay`).
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum

open Matrix
open Transformer.Grokking.FlatSpectrum.Training
open Transformer.Grokking.Protocol

attribute [local instance] fact97

/-- **The run of AdamW from the zero factors answers no question at any step**, for every set `Ω` of
seen questions, every width and every regular choice of the constants. So "almost every start" in
`Learnable.exists_adamW_answers` cannot be replaced by "every start". -/
theorem not_answers_of_zero_start (Ω : Set Question) {k : Type*} [Fintype k] {hyper : Hyper}
    (regular : hyper.Regular) (step : ℕ) (question : Question) :
    ¬ Answers (coordsU (adamRun hyper (fun _ => pairField (k := k) fun X =>
        mask Ω (X - answerKernel)) 0 step).params *
      (coordsV (adamRun hyper (fun _ => pairField (k := k) fun X =>
        mask Ω (X - answerKernel)) 0 step).params)ᴴ) question := by
  have origin : (0 : (Pair × k ⊕ ZMod 97 × k) × Bool → ℝ) = pairCoords 0 0 := by
    funext ⟨entry, part⟩
    rcases entry with _ | _ <;> cases part <;> simp [pairCoords, reIm]
  have rest : ∀ position, hyper.decay * (0 : (Pair × k ⊕ ZMod 97 × k) × Bool → ℝ) position =
      -(pairField (k := k) (fun X => mask Ω (X - answerKernel)) 0 position /
        (|pairField (k := k) (fun X => mask Ω (X - answerKernel)) 0 position| + hyper.eps)) := by
    intro position
    have still : pairField (k := k) (fun X => mask Ω (X - answerKernel)) 0 = 0 := by
      rw [origin, pairField_pairCoords, Matrix.mul_zero, Matrix.mul_zero]
    rw [still]
    simp
  rw [adamRun_eq_of_decay_mul_eq regular rest step, origin, coordsU_pairCoords, Matrix.zero_mul]
  intro answers
  have strict := answers (answer question + 1) (by simp)
  simp [score] at strict

/-- The source's constants with weight decay `1`, width `128` and all questions seen. -/
example := not_answers_of_zero_start (k := Fin 128) Set.univ (Hyper.source_regular 1)

end Transformer.Grokking.FlatSpectrum.DivisionSum
