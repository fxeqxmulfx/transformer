module

public import Transformer.Grokking.AdamW.SquareDirection
public import Transformer.Grokking.Protocol.AdamConvergence.Interface

/-!
# AdamW on changing batches, with a schedule of rates and a decay for every coordinate

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `adamw`, `Layout` and `triple_windows` (the
trainer that `experiments/capri_milli_v3` shares). Update `t = 1, 2, …` sees the gradient of its own
batch, has its own rate (warmup, constant, cooldown), and decays the table and the matrices but
not the offsets of LeRoPE and the gains of SSMax.

`IsMinibatchPath rates decays β₁ β₂ ε fields path` says that `path` is a sequence of parameters
that such updates produce from zero moments: update `t + 1` moves coordinate `i` by

    -rates (t + 1) · (decays i · path t i + direction)

where the direction is the corrected first moment over the root of the corrected second moment
plus `ε` (`historyDirection`), in the gradients `seenGradient fields path i` that the updates so
far have seen in the coordinate. The fields may be any functions: the gradients of the batches,
clipped or not. The predicate holds

* for the run of the state `scheduledAdamRun`, for any rates and decays
  (`isMinibatchPath_scheduledAdamRun`), so such a path exists from every start;
* for the author's run `adamRun` with its warmup and the same decay in every coordinate
  (`isMinibatchPath_adamRun`).

Nothing here says that a path converges.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Transformer.Grokking.AdamW

variable {ι : Type*}

/-- The gradients that a run sees in one coordinate: entry `past` is the one of update
`past + 1`. -/
def seenGradient (fields : ℕ → (ι → ℝ) → ι → ℝ) (path : ℕ → ι → ℝ) (coordinate : ι) (past : ℕ) :
    ℝ :=
  fields (past + 1) (path past) coordinate

/-- **The parameters of AdamW** when update `t` has the rate `rates t` and sees the field
`fields t`, and coordinate `i` has the weight decay `decays i`, from zero moments. -/
def IsMinibatchPath (rates : ℕ → ℝ) (decays : ι → ℝ) (beta1 beta2 eps : ℝ)
    (fields : ℕ → (ι → ℝ) → ι → ℝ) (path : ℕ → ι → ℝ) : Prop :=
  ∀ step coordinate, path (step + 1) coordinate = path step coordinate - rates (step + 1) *
    (decays coordinate * path step coordinate +
      historyDirection beta1 beta2 eps (seenGradient fields path coordinate) (step + 1))

/-- The run of AdamW with any rates and any decay for every coordinate. -/
noncomputable def scheduledAdamRun (rates : ℕ → ℝ) (decays : ι → ℝ) (beta1 beta2 eps : ℝ)
    (fields : ℕ → (ι → ℝ) → ι → ℝ) (start : ι → ℝ) : ℕ → AdamState ι
  | 0 => ⟨start, 0, 0⟩
  | step + 1 =>
    let state := scheduledAdamRun rates decays beta1 beta2 eps fields start step
    let slope := fields (step + 1) state.params
    let first := fun coordinate => beta1 * state.first coordinate + (1 - beta1) * slope coordinate
    let second := fun coordinate =>
      beta2 * state.second coordinate + (1 - beta2) * slope coordinate ^ 2
    ⟨fun coordinate => state.params coordinate - rates (step + 1) *
      (decays coordinate * state.params coordinate + first coordinate / (1 - beta1 ^ (step + 1)) /
        (√(second coordinate / (1 - beta2 ^ (step + 1))) + eps)), first, second⟩

/-- The moments of the scheduled run are the exponential averages of the gradients seen. -/
theorem scheduledAdamRun_moments (rates : ℕ → ℝ) (decays : ι → ℝ) (beta1 beta2 eps : ℝ)
    (fields : ℕ → (ι → ℝ) → ι → ℝ) (start : ι → ℝ) (step : ℕ) (coordinate : ι) :
    let run := scheduledAdamRun rates decays beta1 beta2 eps fields start
    let seen := seenGradient fields (fun past => (run past).params) coordinate
    (run step).first coordinate = firstMomentAt beta1 seen step ∧
      (run step).second coordinate = secondMomentAt beta2 seen step := by
  induction step with
  | zero => exact ⟨rfl, rfl⟩
  | succ step previous =>
    exact ⟨congrArg (fun moment => beta1 * moment + _) previous.1,
      congrArg (fun moment => beta2 * moment + _) previous.2⟩

/-- **The scheduled run satisfies the predicate**: a path exists from every start. -/
theorem isMinibatchPath_scheduledAdamRun (rates : ℕ → ℝ) (decays : ι → ℝ) (beta1 beta2 eps : ℝ)
    (fields : ℕ → (ι → ℝ) → ι → ℝ) (start : ι → ℝ) :
    IsMinibatchPath rates decays beta1 beta2 eps fields
      fun step => (scheduledAdamRun rates decays beta1 beta2 eps fields start step).params := by
  intro step coordinate
  have moments := scheduledAdamRun_moments rates decays beta1 beta2 eps fields start (step + 1)
    coordinate
  rw [historyDirection, ← moments.1, ← moments.2]
  rfl

/-- The moments of the author's run are the exponential averages of the gradients seen. -/
theorem adamRun_moments (hyper : Hyper) (fields : ℕ → (ι → ℝ) → ι → ℝ) (start : ι → ℝ)
    (step : ℕ) (coordinate : ι) :
    let seen := seenGradient fields (fun past => (adamRun hyper fields start past).params)
      coordinate
    (adamRun hyper fields start step).first coordinate = firstMomentAt hyper.beta1 seen step ∧
      (adamRun hyper fields start step).second coordinate =
        secondMomentAt hyper.beta2 seen step := by
  induction step with
  | zero => exact ⟨rfl, rfl⟩
  | succ step previous =>
    exact ⟨congrArg (fun moment => hyper.beta1 * moment + _) previous.1,
      congrArg (fun moment => hyper.beta2 * moment + _) previous.2⟩

/-- **The author's run satisfies the predicate** with its warmup and one decay for every
coordinate. -/
theorem isMinibatchPath_adamRun {hyper : Hyper} (beta2_nonneg : 0 ≤ hyper.beta2)
    (beta2_le : hyper.beta2 ≤ 1) (fields : ℕ → (ι → ℝ) → ι → ℝ) (start : ι → ℝ) :
    IsMinibatchPath hyper.rateAt (fun _ => hyper.decay) hyper.beta1 hyper.beta2 hyper.eps fields
      fun step => (adamRun hyper fields start step).params := by
  intro step coordinate
  have moments := adamRun_moments hyper fields start (step + 1) coordinate
  beta_reduce
  rw [historyDirection, ← moments.1, ← moments.2, adamRun_succ_params,
    Real.sqrt_div' _ (sub_nonneg.2 (pow_le_one₀ beta2_nonneg beta2_le))]
  ring

/-! The witnesses: two coordinates of which the first is decayed, the rate `1 / t` at update `t`
and batches that ask for `1` and for `-1` in turn. -/

example := scheduledAdamRun_moments (fun step => 1 / (step : ℝ)) (fun index : Fin 2 => 1 - index)
  (9 / 10) (49 / 50) (1 / 10 ^ 8) (fun step point => point - fun _ => (-1) ^ step) 0 7 1

example := isMinibatchPath_scheduledAdamRun (fun step => 1 / (step : ℝ))
  (fun index : Fin 2 => 1 - index) (9 / 10) (49 / 50) (1 / 10 ^ 8)
  (fun step point => point - fun _ => (-1) ^ step) 0

example := adamRun_moments (Hyper.source 1) (fun step (point : Fin 2 → ℝ) => point - fun _ =>
  (-1) ^ step) 0 7 1

example := isMinibatchPath_adamRun (hyper := Hyper.source 1) (by norm_num [Hyper.source])
  (by norm_num [Hyper.source]) (fun step (point : Fin 2 → ℝ) => point - fun _ => (-1) ^ step) 0

end Transformer.Grokking.Protocol.AdamConvergence
