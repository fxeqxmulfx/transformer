module

public import Transformer.CapriMilli.V3.Cap
public import Transformer.Grokking.Protocol.AdamConvergence.PartialDefs

/-!
# Capri-Milli v3: the update of the division runs

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `wsd`, `finish_backward` and `adamw`, which
v3 reuses. The field of the full batch is the gradient of the mean loss with the offsets' part
capped at norm `1` (`programField`). An update decays the table and the matrices only, moves both
moments and divides by the corrected root plus `ε` (`programStep`), at the rate
`programRate rate warmup step` for the update `step`, counted from `1`.

The program's schedule is linear for the first hundredth of the updates, then constant, and falls
as a cosine over the last tenth. A run without end has no last tenth, so `programRate` leaves the
cooldown out: it is the program's rate up to nine tenths of a finite run.

The update is `partialAdamStep` except for the warmup (`programStep_eq_partialAdamStep`):
`Hyper.rateAt` follows openai/grok, whose update `t` has the rate `(t - 1) / warmup`, while the
program's has `t / warmup`. The two are equal from update `warmup + 1` on
(`programRate_eq_rateAt`).
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Grokking.FlatSpectrum.DivisionSum (Question)
open Grokking.Protocol (AdamState Hyper adamStep)
open Grokking.Protocol.AdamConvergence (dampedField partialAdamStep)

variable {shape : Shape}

/-- `wsd` before the cooldown, times the peak rate: `step / warmup` of it, then all of it. -/
noncomputable def programRate (rate : ℝ) (warmup step : ℕ) : ℝ :=
  if step < warmup then (step : ℝ) / warmup * rate else rate

/-- The constants of the recorded division runs of `100000` updates, at a peak rate: `β₁ = 0.9`,
`β₂ = 0.98`, `ε = 10⁻⁸`, decay `0.01` and a warmup of `1000` updates. The runs had the rate `0.003`
or `0.01`. The program's defaults are the rate `0.003` and the decay `10⁻⁴`, and its warmup is a
hundredth of the updates (`programWarmup` in `V3.StaysSchedule`): `4410` in the runs of `441047`
updates with hidden pairs. -/
noncomputable def trainedHyper (rate : ℝ) : Hyper :=
  ⟨rate, 1000, 9 / 10, 49 / 50, 1 / 10 ^ 8, 1 / 100⟩

/-- `finish_backward` on the full batch: the gradient of the mean loss over the seen triples, its
offsets' part divided by `max 1 ‖offsets' part‖`. -/
noncomputable def programField (activationBound : ℝ) (seen : Finset Question) :
    Weights (divisionShape shape) → Weights (divisionShape shape) :=
  dampedField (meanLoss activationBound seen) fun point =>
    offsetDamping (WithLp.ofLp (gradient (meanLoss activationBound seen) point))

theorem programField_apply (activationBound : ℝ) (seen : Finset Question)
    (weights : Weights (divisionShape shape)) (coordinate : Coordinate (divisionShape shape)) :
    let slope := WithLp.ofLp (gradient (meanLoss activationBound seen) (WithLp.toLp 2 weights))
    programField activationBound seen weights coordinate =
      offsetDamping slope coordinate * slope coordinate := rfl

/-- The offsets' part of the field is divided by the cap, as in `doffset[b] /= cap`. -/
theorem programField_offset (activationBound : ℝ) (seen : Finset Question)
    (weights : Weights (divisionShape shape)) (band : Capri.Band (divisionShape shape).toShape) :
    let slope := WithLp.ofLp (gradient (meanLoss activationBound seen) (WithLp.toLp 2 weights))
    programField activationBound seen weights (.offset band) =
      slope (.offset band) / max 1 √(∑ other, slope (.offset other) ^ 2) :=
  inv_mul_eq_div _ _

/-- The field of a decayed coordinate is the gradient of the mean loss. -/
theorem programField_of_decays (activationBound : ℝ) (seen : Finset Question)
    (weights : Weights (divisionShape shape)) {coordinate : Coordinate (divisionShape shape)}
    (decayed : decays coordinate) : programField activationBound seen weights coordinate =
      gradient (meanLoss activationBound seen) (WithLp.toLp 2 weights) coordinate := by
  rw [programField_apply, offsetDamping_of_decays _ decayed, one_mul]

/-- `adamw`: the update `step`, counted from `1`, at the gradient `slope`. -/
noncomputable def programStep (hyper : Hyper) (step : ℕ) (slope : Weights shape)
    (state : AdamState (Coordinate shape)) : AdamState (Coordinate shape) where
  first coordinate := state.first coordinate +
    (1 - hyper.beta1) * (slope coordinate - state.first coordinate)
  second coordinate := hyper.beta2 * state.second coordinate +
    (1 - hyper.beta2) * slope coordinate ^ 2
  params coordinate :=
    (if decays coordinate then
      state.params coordinate * (1 - programRate hyper.rate hyper.warmup step * hyper.decay)
    else state.params coordinate) -
      programRate hyper.rate hyper.warmup step / (1 - hyper.beta1 ^ step) *
        (state.first coordinate + (1 - hyper.beta1) * (slope coordinate - state.first coordinate)) /
        (√(hyper.beta2 * state.second coordinate + (1 - hyper.beta2) * slope coordinate ^ 2) /
          √(1 - hyper.beta2 ^ step) + hyper.eps)

/-- **The run of the program on the full batch**, from zero moments: the state after `step` updates
of all the numbers of the network, in real arithmetic. -/
noncomputable def programRun (hyper : Hyper) (activationBound : ℝ) (seen : Finset Question)
    (start : Weights (divisionShape shape)) : ℕ → AdamState (Coordinate (divisionShape shape))
  | 0 => ⟨start, 0, 0⟩
  | step + 1 => programStep hyper (step + 1)
      (programField activationBound seen (programRun hyper activationBound seen start step).params)
      (programRun hyper activationBound seen start step)

/-- From update `warmup + 1` on both schedules are at the peak rate. -/
theorem programRate_eq_rateAt {hyper : Hyper} (warmup_pos : 0 < hyper.warmup) {step : ℕ}
    (late : hyper.warmup < step) :
    programRate hyper.rate hyper.warmup step = hyper.rateAt step := by
  rw [programRate, ite_eq_right late.not_gt, Hyper.rateAt]
  split_ifs with last
  · have equal : step - 1 = hyper.warmup := by omega
    rw [equal, max_eq_left warmup_pos, div_self (by exact_mod_cast warmup_pos.ne'), one_mul]
  · rfl

/-- **The program's update is `partialAdamStep`** wherever the two schedules agree. -/
theorem programStep_eq_partialAdamStep {hyper : Hyper} {step : ℕ}
    (rates : programRate hyper.rate hyper.warmup step = hyper.rateAt step) (slope : Weights shape)
    (state : AdamState (Coordinate shape)) :
    programStep hyper step slope state = partialAdamStep hyper decays step slope state := by
  have first (coordinate : Coordinate shape) : state.first coordinate +
      (1 - hyper.beta1) * (slope coordinate - state.first coordinate) =
      hyper.beta1 * state.first coordinate + (1 - hyper.beta1) * slope coordinate := by ring
  refine (AdamState.mk.injEq _ _ _ _ _ _).mpr ⟨funext fun coordinate => ?_, funext first, rfl⟩
  rw [rates, first]
  rcases decision : decays coordinate <;>
  · simp only [adamStep, Hyper.rateAt, ite_true, ite_false, Bool.false_eq_true]
    ring

/-! The witnesses: the constants of the runs at the rate `0.003`. -/

example : programRate (3 / 1000) 1000 500 = 3 / 2000 := by norm_num [programRate]

example := programRate_eq_rateAt (hyper := trainedHyper (3 / 1000)) (step := 1001)
  (by simp [trainedHyper]) (by simp [trainedHyper])

example (slope : Weights trainedShape) (state : AdamState (Coordinate trainedShape)) :=
  programStep_eq_partialAdamStep (programRate_eq_rateAt (hyper := trainedHyper (3 / 1000))
    (step := 1001) (by simp [trainedHyper]) (by simp [trainedHyper])) slope state

example (seen : Finset Question) (weights : Weights trainedShape) :=
  programField_of_decays (shape := trainedShape) 6 seen weights
    (coordinate := .table 0 (0, 0, 0)) rfl

end Transformer.CapriMilli.V3
