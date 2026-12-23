module

public import Transformer.Grokking.Protocol.AdamConvergence.PartialLyapunov
public import Transformer.Grokking.Protocol.AdamConvergence.PerturbedEnergy

/-!
# Training keeps the right answers: the energy

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `adamw`, for the update that Capri-Milli v3
shares; `review/flat_spectrum.md`, item WD17, for the penalty `h` (`adamPenalty`) of a decayed
number. The energy of a run of AdamW after `t` updates is

`loss (x t) + ε Σ h (x t i) + κ (Σ_{s < t} ρ ^ (t - s) ‖x (s + 1) - x s‖)²`

(`runEnergy`, `runEnergy_eq`). The first sum is over the decayed numbers, with
`h(x) = -|x| - log(1 - decay |x|) / decay`, and the last one is the memory of the past steps, with
`ρ = max β₁ √β₂`. Both added terms are nonnegative in the box `decay |x i| < 1`, so the energy is
at least the loss (`loss_le_runEnergy`).

The weight `κ` is any positive number. A step that lowers `loss + ε Σ h` by `decrease · length²` up
to `perturbation · memory²` does not raise the energy when
`perturbation / (1 - ρ) ≤ κ ≤ decrease (1 - ρ)` (`corrected_succ_le`). For AdamW `decrease` is a
constant over the rate and `perturbation` a constant times the rate, so a small rate opens this
window around any `κ`. `memoryWeight` is its midpoint and changes with the rate. A
fixed `κ` serves all rates below one bound together, so also a rate that changes from update to
update.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Grokking.FlatSpectrum.Training (adamPenalty adamPenalty_lower)
open Grokking.Protocol.AdamConvergence (geometricMemory geometricMemory_eq_sum
  partialPenalizedLoss sq_memory_succ_le)

/-- **A fixed weight for the memory**: a step that lowers `value` by `decrease · length²` up to
`perturbation · memory²` does not raise `value + weight · memory²`, for every weight between
`perturbation / (1 - ratio)` and `decrease (1 - ratio)`. -/
theorem corrected_succ_le {ratio decrease perturbation weight length memory nextMemory value
    nextValue : ℝ} (ratio_nonneg : 0 ≤ ratio) (ratio_lt : ratio < 1)
    (next_nonneg : 0 ≤ nextMemory) (next_le : nextMemory ≤ ratio * (memory + length))
    (weight_nonneg : 0 ≤ weight) (memory_pays : perturbation ≤ weight * (1 - ratio))
    (length_pays : weight ≤ decrease * (1 - ratio))
    (descent : nextValue ≤ value - decrease * length ^ 2 + perturbation * memory ^ 2) :
    nextValue + weight * nextMemory ^ 2 ≤ value + weight * memory ^ 2 := by
  have room : 0 < 1 - ratio := by linarith
  have square := mul_le_mul_of_nonneg_left
    (sq_memory_succ_le ratio_nonneg ratio_lt next_nonneg next_le) weight_nonneg
  have share : weight * (ratio ^ 2 / (1 - ratio)) ≤ decrease := by
    rw [mul_div_assoc', div_le_iff₀ room]
    exact (mul_le_of_le_one_right weight_nonneg (pow_le_one₀ ratio_nonneg ratio_lt.le)).trans
      length_pays
  have length_part := mul_le_mul_of_nonneg_right share (sq_nonneg length)
  have memory_part := mul_le_mul_of_nonneg_right memory_pays (sq_nonneg memory)
  linarith

/-- The penalty of a number in the open box is nonnegative. -/
theorem adamPenalty_nonneg {decay entry : ℝ} (decay_pos : 0 < decay)
    (inside : decay * |entry| < 1) : 0 ≤ adamPenalty decay entry :=
  le_trans (by positivity) (adamPenalty_lower decay_pos inside)

variable {ι : Type*} [Fintype ι]

/-- **The energy of a run**: the loss, `ε` times the penalties of the decayed numbers, and `weight`
times the squared memory of the past steps. -/
noncomputable def runEnergy (loss : EuclideanSpace ℝ ι → ℝ) (eps decay : ℝ) (decays : ι → Bool)
    (ratio weight : ℝ) (path : ℕ → EuclideanSpace ℝ ι) (step : ℕ) : ℝ :=
  partialPenalizedLoss loss eps decay decays (path step) +
    weight * geometricMemory ratio path step ^ 2

variable {loss : EuclideanSpace ℝ ι → ℝ} {eps decay ratio weight : ℝ}
  {decays : ι → Bool}

/-- **The energy written out.** -/
theorem runEnergy_eq (path : ℕ → EuclideanSpace ℝ ι) (step : ℕ) :
    runEnergy loss eps decay decays ratio weight path step = loss (path step) +
      eps * (∑ coordinate, if decays coordinate then
        -|path step coordinate| - Real.log (1 - decay * |path step coordinate|) / decay else 0) +
      weight * (∑ past ∈ Finset.range step,
        ratio ^ (step - past) * dist (path (past + 1)) (path past)) ^ 2 := by
  rw [runEnergy, geometricMemory_eq_sum]
  rfl

/-- **Before the first update the energy is the penalized loss of the start.** -/
theorem runEnergy_zero (path : ℕ → EuclideanSpace ℝ ι) :
    runEnergy loss eps decay decays ratio weight path 0 =
      partialPenalizedLoss loss eps decay decays (path 0) := by
  simp [runEnergy, geometricMemory]

/-- **The loss is at most the energy** at a point whose decayed numbers are in the open box. -/
theorem loss_le_runEnergy (eps_nonneg : 0 ≤ eps) (decay_pos : 0 < decay)
    (weight_nonneg : 0 ≤ weight) {path : ℕ → EuclideanSpace ℝ ι} {step : ℕ}
    (inside : ∀ coordinate, decays coordinate → decay * |path step coordinate| < 1) :
    loss (path step) ≤ runEnergy loss eps decay decays ratio weight path step := by
  have penalties : 0 ≤ ∑ coordinate,
      if decays coordinate then adamPenalty decay (path step coordinate) else 0 :=
    Finset.sum_nonneg fun coordinate _ => by
      split_ifs with decayed
      exacts [adamPenalty_nonneg decay_pos (inside coordinate decayed), le_rfl]
  have penalty_part := mul_nonneg eps_nonneg penalties
  have memory_part := mul_nonneg weight_nonneg (sq_nonneg (geometricMemory ratio path step))
  rw [runEnergy, partialPenalizedLoss]
  linarith

/-! The witnesses: the ratio `1/2`, the weight `1/4` between `1/16 / (1/2)` and `1 · (1/2)`, and a
step of length `1/2` with the memory `1`, which becomes `1/2`; the loss `‖x‖² / 2` along the path
`x t = (1/2, t)` of two numbers of which the first is decayed. -/

example := corrected_succ_le (ratio := 1 / 2) (decrease := 1) (perturbation := 1 / 16)
  (weight := 1 / 4) (length := 1 / 2) (memory := 1) (nextMemory := 1 / 2) (value := 1)
  (nextValue := 1 / 4) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  (by norm_num) (by norm_num) (by norm_num)

example := adamPenalty_nonneg (decay := 1 / 100) (entry := 99) (by norm_num)
  (by norm_num [abs_of_pos])

example (step : ℕ) := loss_le_runEnergy (loss := fun point : EuclideanSpace ℝ (Fin 2) =>
    1 / 2 * ‖point‖ ^ 2) (eps := 1) (decay := 1) (weight := 1) (ratio := 1 / 2)
  (decays := fun index => index = 0) (path := fun step => WithLp.toLp 2 ![1 / 2, (step : ℝ)])
  (step := step) zero_le_one one_pos zero_le_one fun index first => by
    obtain rfl : index = 0 := of_decide_eq_true first
    norm_num [abs_of_pos]

end Transformer.CapriMilli.V3
