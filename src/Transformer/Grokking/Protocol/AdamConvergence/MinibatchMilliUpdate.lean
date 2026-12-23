module

public import Transformer.Grokking.Protocol.AdamConvergence.MinibatchMilliReadout
public import Transformer.Grokking.Protocol.AdamConvergence.MinibatchPath
public import Transformer.Grokking.Protocol.AdamConvergence.MinibatchSamples

/-!
# Capri-Milli v3: the run of the division program on its batches

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `train_division`, with `finish_backward`,
`wsd` and `adamw` of `experiments/capri_milli_v2/capri_milli_v2.cu`. `V3.Training` states the run on
the full batch. The program draws `size` windows for every update. `drawnRun` takes the mean of the
gradients of their cross-entropies, caps the offsets' part, and moves all numbers of the network by
AdamW with the warmup, then at a constant rate, decaying the table and the matrices only. Its update
is `programStep` at the field of the batch (`drawnRun_succ`), and its cap is `offsetDamping`
(`cappedSlope_isOffset`). As in `V3.Training` the arithmetic is real and the cooldown of the last
tenth is left out.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Filter Topology Transformer.CapriMilli.V3
open Transformer.Grokking.FlatSpectrum.DivisionSum (Question)

variable {shape : Shape}

/-- The offsets of LeRoPE among the numbers of the network. -/
def isOffset : Coordinate shape → Bool
  | .offset _ => true
  | _ => false

/-- The cap of `MinibatchSamples` on the offsets is the program's damping `offsetDamping`. -/
theorem cappedSlope_isOffset (slope : Coordinate shape → ℝ) (coordinate : Coordinate shape) :
    cappedSlope isOffset slope coordinate = offsetDamping slope coordinate * slope coordinate := by
  have offsets : (∑ other : Coordinate shape, if isOffset other then slope other ^ 2 else 0) =
      ∑ band, slope (.offset band) ^ 2 := by
    rw [← Finset.sum_filter]
    refine (Finset.sum_bij (fun band _ => Coordinate.offset band) ?_ ?_ ?_ fun _ _ => rfl).symm
    · exact fun band _ => Finset.mem_filter.2 ⟨Finset.mem_univ _, rfl⟩
    · exact fun _ _ _ _ equal => Coordinate.offset.inj equal
    · intro other member
      cases other <;> first
        | exact ⟨_, Finset.mem_univ _, rfl⟩
        | exact absurd (Finset.mem_filter.1 member).2 Bool.false_ne_true
  rw [cappedSlope, offsets]
  cases coordinate <;> first
    | exact (inv_mul_eq_div _ _).symm
    | exact (one_mul _).symm

/-- **The run of the program on drawn batches**: `draws t` are the windows of update `t`. -/
noncomputable def drawnRun (hyper : Hyper) (activationBound : ℝ) {size : ℕ}
    (draws : ℕ → Fin size → Question) (start : Weights (divisionShape shape)) :
    ℕ → AdamState (Coordinate (divisionShape shape)) :=
  scheduledAdamRun (programRate hyper.rate hyper.warmup)
    (coordinateDecay hyper.decay CapriMilli.V3.decays) hyper.beta1 hyper.beta2 hyper.eps
    (fun update => batchField isOffset (questionSlopes activationBound) (draws update)) start

/-- The program's rate is constant after warmup. -/
lemma tendsto_programRate (rate : ℝ) (warmup : ℕ) :
    Tendsto (programRate rate warmup) atTop (𝓝 rate) :=
  tendsto_const_nhds.congr' ((eventually_ge_atTop warmup).mono fun update late => by
    rw [programRate, ite_eq_right late.not_gt])

/-- The gradient of a question is continuous in the numbers of the network. -/
lemma continuous_questionSlopes (activationBound : ℝ) (question : Question)
    (coordinate : Coordinate (divisionShape shape)) :
    Continuous fun weights => questionSlopes activationBound question weights coordinate :=
  (EuclideanSpace.proj coordinate :
    EuclideanSpace ℝ (Coordinate (divisionShape shape)) →L[ℝ] ℝ).continuous.comp
      ((contDiff_gradient_of_analytic
        (analyticAt_questionLoss activationBound question)).continuous.comp
          (PiLp.continuous_toLp 2 _))

/-- **The run is the program's**: update `step + 1` is `programStep` at the field of the drawn
batch. -/
theorem drawnRun_succ {hyper : Hyper} (regular : hyper.Regular) (activationBound : ℝ) {size : ℕ}
    (draws : ℕ → Fin size → Question) (start : Weights (divisionShape shape)) (step : ℕ) :
    drawnRun hyper activationBound draws start (step + 1) = programStep hyper (step + 1)
      (batchField isOffset (questionSlopes activationBound) (draws (step + 1))
        (drawnRun hyper activationBound draws start step).params)
      (drawnRun hyper activationBound draws start step) := by
  have correction : 0 ≤ 1 - hyper.beta2 ^ (step + 1) :=
    sub_nonneg.2 (pow_le_one₀ regular.2.2.2.1 regular.2.2.2.2.1.le)
  refine (AdamState.mk.injEq _ _ _ _ _ _).mpr ⟨funext fun coordinate => ?_, funext fun _ => ?_, rfl⟩
  · rw [Real.sqrt_div' _ correction, coordinateDecay]
    rcases CapriMilli.V3.decays coordinate <;>
    · simp only [ite_true, ite_false, Bool.false_eq_true]
      rw [drawnRun]
      ring
  · rw [drawnRun]
    ring

/-! The witnesses, at the trained shape and the constants of the runs at the rate `0.003`. -/

example (slope : Coordinate trainedShape → ℝ) := cappedSlope_isOffset slope (.offset 0)

example (draws : ℕ → Fin 2048 → Question) (start : Weights trainedShape) :=
  drawnRun_succ (shape := trainedShape) (hyper := trainedHyper (3 / 1000))
    ⟨by norm_num [trainedHyper], by norm_num [trainedHyper], by norm_num [trainedHyper],
      by norm_num [trainedHyper], by norm_num [trainedHyper], by norm_num [trainedHyper]⟩
    6 draws start 0

end Transformer.Grokking.Protocol.AdamConvergence
