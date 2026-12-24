module

public import Transformer.CapriMilli.Wide.JointMomentBasin
public import Transformer.CapriMilli.V3.Training

/-!
# A much wider Capri-Milli, all weights trained together: the runs of the program

Both runs of AdamW that the development of Capri-Milli v3 uses are a `MomentRun` of
`JointMoments.lean`: `programRun`, with the rates of the program (`momentRun_programRun`), and
`partialAdamRun`, with those of openai/grok (`momentRun_partialAdamRun`). The program's field, whose
offsets' part is capped, is at most the gradient of the mean loss in length
(`norm_programField_le`).

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `wsd`, `finish_backward` and `adamw`, in the
real arithmetic of `CapriMilli.V3.Training`.
-/

@[expose] public section

open Transformer.CapriMilli.V3
open Transformer.Grokking.FlatSpectrum.DivisionSum (Question)
open Transformer.Grokking.Protocol (Hyper)
open Transformer.Grokking.Protocol.AdamConvergence

namespace Transformer.CapriMilli.Wide

/-- The run of the program is a run of AdamW with the program's rates. -/
theorem momentRun_programRun {shape : Shape} (hyper : Hyper) (activationBound : ℝ)
    (seen : Finset Question) (start : Weights (divisionShape shape)) :
    MomentRun decays hyper.beta1 hyper.beta2 hyper.eps hyper.decay
      (programField activationBound seen)
      (fun step => programRate hyper.rate hyper.warmup (step + 1))
      (programRun hyper activationBound seen start) where
  first_zero := rfl
  first_succ step coordinate := by
    simp only [programRun, programStep]
    ring
  params_succ step coordinate := by
    rcases decision : decays coordinate <;>
    · simp only [programRun, programStep, momentQuotient, coordinateDecay, decision, ite_true,
        ite_false, Bool.false_eq_true]
      ring

/-- The run of `fullBatchPath` is a run of AdamW with the rates of openai/grok. -/
theorem momentRun_partialAdamRun {index : Type*} (hyper : Hyper) (decayed : index → Bool)
    (field : (index → ℝ) → index → ℝ) (start : index → ℝ) :
    MomentRun decayed hyper.beta1 hyper.beta2 hyper.eps hyper.decay field
      (fun step => hyper.rateAt (step + 1)) (partialAdamRun hyper decayed field start) where
  first_zero := rfl
  first_succ _ _ := rfl
  params_succ step coordinate :=
    partialAdamPath_succ_apply hyper decayed field start step coordinate

theorem programRate_nonneg {rate : ℝ} (rate_nonneg : 0 ≤ rate) (warmup step : ℕ) :
    0 ≤ programRate rate warmup step := by
  unfold programRate
  split_ifs <;> positivity

theorem programRate_le {rate : ℝ} (rate_nonneg : 0 ≤ rate) (warmup step : ℕ) :
    programRate rate warmup step ≤ rate := by
  unfold programRate
  split_ifs with early
  · exact mul_le_of_le_one_left rate_nonneg
      (div_le_one_of_le₀ (by exact_mod_cast early.le) (Nat.cast_nonneg _))
  · exact le_rfl

/-- The program's field is at most the gradient of the mean loss in length. -/
theorem norm_programField_le {shape : Shape} (activationBound : ℝ) (seen : Finset Question)
    (point : EuclideanSpace ℝ (Coordinate (divisionShape shape))) :
    ‖(WithLp.toLp 2 (programField activationBound seen (WithLp.ofLp point)) :
      EuclideanSpace ℝ (Coordinate (divisionShape shape)))‖ ≤
        ‖gradient (meanLoss (shape := shape) activationBound seen) point‖ := by
  refine (norm_le_of_abs_le zero_le_one fun coordinate => ?_).trans_eq (one_mul _)
  change |offsetDamping _ coordinate * gradient (meanLoss (shape := shape) activationBound seen)
    point coordinate| ≤ _
  rw [abs_mul, abs_of_pos (offsetDamping_pos _ _)]
  exact mul_le_mul_of_nonneg_right (offsetDamping_le_one _ _) (abs_nonneg _)

/-! The witnesses: the peak rate of the runs at update `500` of the warmup. -/

example := programRate_nonneg (rate := 3 / 1000) (by norm_num) 1000 500

example := programRate_le (rate := 3 / 1000) (by norm_num) 1000 500

end Transformer.CapriMilli.Wide
