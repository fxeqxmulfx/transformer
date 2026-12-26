module

public import Transformer.Grokking.Protocol.AdamConvergence.Interface

/-!
# AdamW that decays only some of the coordinates

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `adamw` and `Layout` (the trainer that
`experiments/capri_milli_v3` shares). Capri-Milli's program decays the table and the matrices,
which are the first `decayed` entries of its flat buffer, and not the offsets of LeRoPE and the
gains of SSMax. Before the update it divides the gradient of the offsets by `max 1 ‖·‖`
(`finish_backward`).

`partialAdamStep` is `adamStep` with the decay `0` at the coordinates outside `decays`, and
`partialAdamRun` is its run on one field from zero moments. When every coordinate is decayed it is
`adamRun` (`partialAdamRun_of_forall_decays`). `partialAdamPath` is the sequence of parameters in
Euclidean space, and `dampedField` the gradient of the loss with each coordinate multiplied by a
factor. As for `adamRun`, the update moves a coordinate by
`-rate · (coordinateDecay i · x i + partialAdamDirection i)` (`partialAdamPath_succ_apply`), where
`coordinateDecay` is the decay at the coordinates in `decays` and `0` at the others.

One thing is not the program's: the warmup. `partialAdamStep` takes its rate from `Hyper.rateAt`, so
update `t` has `(t - 1) / warmup` of the peak rate, as in openai/grok, where Capri-Milli's `wsd`
gives `t / warmup`. From update `warmup + 1` on the two rates agree
(`CapriMilli.V3.programRate_eq_rateAt`). The results of the files `Partial*`, `Region*` and `Rate*`
are about this run. For the program's own warmup the convergence is proved apart, by
`CapriMilli.V3.scheduledAdamW_converges` and `CapriMilli.V3.programRun_converges`.

The path is studied in the box `coordinateBox (partialRadii decays radius bound)`: the points with
`|x i| ≤ radius` at the decayed coordinates and `|x i| ≤ bound` at the others.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

variable {ι : Type*}

/-- One AdamW update that decays only the coordinates in `decays`, as Capri-Milli's program does:
the table and the matrices, not the LeRoPE offsets and the SSMax gains. During the warmup the rate
is that of openai/grok, `(t - 1) / warmup`, and not the program's `t / warmup`. -/
noncomputable def partialAdamStep (hyper : Hyper) (decays : ι → Bool) (step : ℕ) (slope : ι → ℝ)
    (state : AdamState ι) : AdamState ι where
  first := (adamStep hyper step slope state).first
  second := (adamStep hyper step slope state).second
  params i := (adamStep (if decays i then hyper else { hyper with decay := 0 }) step slope
    state).params i

/-- The run of `partialAdamStep` on a constant field, from zero moments. -/
noncomputable def partialAdamRun (hyper : Hyper) (decays : ι → Bool)
    (field : (ι → ℝ) → ι → ℝ) (start : ι → ℝ) : ℕ → AdamState ι
  | 0 => ⟨start, 0, 0⟩
  | step + 1 => partialAdamStep hyper decays (step + 1)
      (field (partialAdamRun hyper decays field start step).params)
      (partialAdamRun hyper decays field start step)

/-- The weight decay of one coordinate: `decay` in `decays` and `0` elsewhere. -/
def coordinateDecay (decay : ℝ) (decays : ι → Bool) (coordinate : ι) : ℝ :=
  if decays coordinate then decay else 0

/-- The parameters of `partialAdamRun` as points of Euclidean space. -/
noncomputable def partialAdamPath (hyper : Hyper) (decays : ι → Bool) (field : (ι → ℝ) → ι → ℝ)
    (start : ι → ℝ) (step : ℕ) : EuclideanSpace ℝ ι :=
  WithLp.toLp 2 (partialAdamRun hyper decays field start step).params

/-- The direction of update `step` without the decay: the corrected first moment over the root of
the corrected second moment plus `ε`, in the moments after the update. -/
noncomputable def partialAdamDirection (hyper : Hyper) (decays : ι → Bool)
    (field : (ι → ℝ) → ι → ℝ) (start : ι → ℝ) (step : ℕ) (coordinate : ι) : ℝ :=
  (partialAdamRun hyper decays field start step).first coordinate / (1 - hyper.beta1 ^ step) /
    (√((partialAdamRun hyper decays field start step).second coordinate) /
      √(1 - hyper.beta2 ^ step) + hyper.eps)

/-- The gradient of the loss with every coordinate multiplied by its factor: the field that the
update sees when the program scales the gradient of some coordinates. -/
noncomputable def dampedField [Fintype ι] (loss : EuclideanSpace ℝ ι → ℝ)
    (damping : EuclideanSpace ℝ ι → ι → ℝ) : (ι → ℝ) → ι → ℝ :=
  fun point coordinate => damping (WithLp.toLp 2 point) coordinate *
    gradient loss (WithLp.toLp 2 point) coordinate

/-- The closed box with a radius for every coordinate. -/
def coordinateBox (radii : ι → ℝ) : Set (EuclideanSpace ℝ ι) :=
  {point | ∀ coordinate, |point coordinate| ≤ radii coordinate}

/-- The radii of the box of the run: `radius` at the decayed coordinates and `bound` at the
others. -/
def partialRadii (decays : ι → Bool) (radius bound : ℝ) (coordinate : ι) : ℝ :=
  if decays coordinate then radius else bound

lemma coordinateDecay_nonneg {decay : ℝ} (decay_nonneg : 0 ≤ decay) (decays : ι → Bool)
    (coordinate : ι) : 0 ≤ coordinateDecay decay decays coordinate := by
  unfold coordinateDecay
  split_ifs
  exacts [decay_nonneg, le_rfl]

lemma coordinateDecay_le {decay : ℝ} (decay_nonneg : 0 ≤ decay) (decays : ι → Bool)
    (coordinate : ι) : coordinateDecay decay decays coordinate ≤ decay := by
  unfold coordinateDecay
  split_ifs
  exacts [le_rfl, decay_nonneg]

/-- **An update of the partially decayed AdamW**, in the direction that both moments give. -/
theorem partialAdamPath_succ_apply (hyper : Hyper) (decays : ι → Bool) (field : (ι → ℝ) → ι → ℝ)
    (start : ι → ℝ) (step : ℕ) (coordinate : ι) :
    partialAdamPath hyper decays field start (step + 1) coordinate =
      partialAdamPath hyper decays field start step coordinate - hyper.rateAt (step + 1) *
        (coordinateDecay hyper.decay decays coordinate *
          partialAdamPath hyper decays field start step coordinate +
            partialAdamDirection hyper decays field start (step + 1) coordinate) := by
  rcases decision : decays coordinate <;>
  · simp only [partialAdamPath, partialAdamDirection, partialAdamRun, partialAdamStep, adamStep,
      coordinateDecay, decision, Hyper.rateAt, ite_true, ite_false, Bool.false_eq_true]
    ring

/-- **With every coordinate decayed the run is that of `adamRun`.** -/
theorem partialAdamRun_of_forall_decays (hyper : Hyper) {decays : ι → Bool}
    (every : ∀ coordinate, decays coordinate) (field : (ι → ℝ) → ι → ℝ) (start : ι → ℝ)
    (step : ℕ) : partialAdamRun hyper decays field start step =
      adamRun hyper (fun _ => field) start step := by
  induction step with
  | zero => rfl
  | succ step previous =>
    rw [partialAdamRun, previous]
    simp only [partialAdamStep, adamRun, every, ite_true]

/-! The witnesses: two coordinates of which the first is decayed, the source's AdamW and the field
`x`. -/

example := coordinateDecay_nonneg (decay := 1) zero_le_one (fun index : Fin 2 => index = 0) 1

example := coordinateDecay_le (decay := 1) zero_le_one (fun index : Fin 2 => index = 0) 1

example := partialAdamPath_succ_apply (Hyper.source 1) (fun index : Fin 2 => index = 0) id 1 3 1

example := partialAdamRun_of_forall_decays (Hyper.source 1) (decays := fun _ : Fin 2 => true)
  (fun _ => rfl) id 1 3

end Transformer.Grokking.Protocol.AdamConvergence
