module

public import Transformer.Rotate90.CapriMicro.DivisionAdamW
public import Transformer.Rotate90.CapriMicro.FiniteEpsilonRowGradient
public import Transformer.Grokking.AdamW.Rescaling

/-!
# Capri-Initialization coordinates for the actual seed-17 AdamW run

Sources: “Can we drop the √2 from Capri-Norm’s embeddings?” and
`review/flat_spectrum.md`, *Minibatch AdamW on the same split*. The
fan-in representation uses the same SplitMix64 draws, split, batches
and clock as the He-initialized reference. Its RMS epsilon is halved.
The AdamW rate is divided by √2 and its optimizer epsilon and decoupled
decay are multiplied by √2. Both stages use their native row gradients.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Grokking.AdamW

/-- Scale the stored AdamW coordinates and buffers while carrying along
the data and batch state verbatim. -/
noncomputable def DivisionAdamWState.rescale (c : ℝ) (s : DivisionAdamWState) : DivisionAdamWState :=
  { s with optimizer := fun i => (s.optimizer i).rescale c }

theorem DivisionAdamWState.weights_rescale (c : ℝ) (s : DivisionAdamWState) :
    (s.rescale c).weights = fun i => c * s.weights i := rfl

private theorem list_sum_map_div {A : Type*} (l : List A) (f : A → ℝ) (c : ℝ) :
    (l.map fun a => f a / c).sum = (l.map f).sum / c := by
  induction l with
  | nil => simp
  | cons a l ih => simp only [List.map_cons, List.sum_cons, ih, add_div]

/-- Mean row gradient on the scheduled slots at the specified RMS epsilon. -/
noncomputable def divisionBatchGradient (eps : ℝ) (w : Weights 8 16 4)
    (batch : List (Fin 9312)) (i : Coordinate 8 16 4) : ℝ :=
  (batch.map fun slot =>
    let (a, b) := Reference.operands slot
    CapriNorm.WithEpsilon.rowGradient eps w a b (division97Label a b) i).sum / (batch.length : ℝ)

theorem divisionBatchGradient_uniformScale {c : ℝ} (hc : 0 < c) (eps : ℝ)
    (w : Weights 8 16 4) (batch : List (Fin 9312)) (i : Coordinate 8 16 4) :
    divisionBatchGradient eps (fun j => c * w j) batch i =
      divisionBatchGradient (eps / c ^ 2) w batch i / c := by
  simp only [divisionBatchGradient,
    CapriNorm.WithEpsilon.rowGradient_uniformScale hc, list_sum_map_div]
  ring

private theorem divisionBatchGradient_rescale {c : ℝ} (hc : 0 < c) (eps : ℝ)
    (s : DivisionAdamWState) (batch : List (Fin 9312)) (i : Coordinate 8 16 4) :
    divisionBatchGradient eps (s.rescale c).weights batch i =
      divisionBatchGradient (eps / c ^ 2) s.weights batch i / c :=
  divisionBatchGradient_uniformScale hc eps s.weights batch i

/-- A training step in uniformly rescaled parameters. The input rate is
the scheduled rate in the original units. -/
noncomputable def divisionAdamWRescaledStep (c rate : ℝ) (completed : ℕ)
    (s : DivisionAdamWState) : Option DivisionAdamWState :=
  (CapriMini.scheduledBatch CapriMini.fullTraining completed s.table s.sampler).map fun out =>
    let optimizer i := scalarNativeStep (9 / 10) (98 / 100)
      (c * (1 / 100000000)) (c * (1 / 100)) (rate / c) (s.optimizer i)
      (divisionBatchGradient (CapriMini.epsilon / c ^ 2) s.weights out.2 i)
    { s with sampler := out.1, optimizer }

/-- The cross-entropy minibatch update agrees in both units, retaining both
actual moment buffers, the sampler and the clock. -/
theorem divisionAdamWStepWithRate_eq_map_rescaled {c : ℝ} (hc : 0 < c)
    (rate : ℝ) (completed : ℕ) (s : DivisionAdamWState) :
    divisionAdamWStepWithRate rate completed (s.rescale c) =
      (divisionAdamWRescaledStep c rate completed s).map (DivisionAdamWState.rescale c) := by
  unfold divisionAdamWStepWithRate divisionAdamWRescaledStep
  change ((CapriMini.scheduledBatch CapriMini.fullTraining completed s.table s.sampler).bind _) =
    ((CapriMini.scheduledBatch CapriMini.fullTraining completed s.table s.sampler).map _).map _
  cases hb : CapriMini.scheduledBatch CapriMini.fullTraining completed s.table s.sampler with
  | none => rfl
  | some out =>
    obtain ⟨sampler, batch⟩ := out
    have hgrad (i : Coordinate 8 16 4) :
        ((batch.map fun slot =>
            let (a, b) := Reference.operands slot
            CapriNorm.rowGradient (s.rescale c).weights a b (division97Label a b) i).sum /
          (batch.length : ℝ)) =
        divisionBatchGradient (CapriMini.epsilon / c ^ 2) s.weights batch i / c := by
      rw [← divisionBatchGradient_rescale hc CapriMini.epsilon]
      simp only [divisionBatchGradient, CapriNorm.WithEpsilon.rowGradient_default]
    simp only [Option.bind_some, Option.map_some]
    change some _ = some _
    congr 1
    have hopt (i : Coordinate 8 16 4) :
        scalarNativeStep (9 / 10) (98 / 100) (1 / 100000000) (1 / 100) rate
          ((s.optimizer i).rescale c)
          ((batch.map fun slot =>
            let (a, b) := Reference.operands slot
            CapriNorm.rowGradient (s.rescale c).weights a b (division97Label a b) i).sum /
            (batch.length : ℝ)) =
        (scalarNativeStep (9 / 10) (98 / 100) (c * (1 / 100000000)) (c * (1 / 100))
          (rate / c) (s.optimizer i)
          (divisionBatchGradient (CapriMini.epsilon / c ^ 2) s.weights batch i)).rescale c := by
      rw [hgrad]
      exact scalarNativeStep_rescale hc _ _ _ _ _ _ _
    exact congrArg (fun optimizer => { s with sampler, optimizer }) (funext hopt)

example (s : DivisionAdamWState) :=
  divisionAdamWStepWithRate_eq_map_rescaled two_pos (1 / 1000) 2000 s

/-- The coupled fan-in draw uses the same three source streams as the
reference initializer. Both optimizer buffers and the clock start at zero. -/
noncomputable def divisionAdamWFanInInitial : Option DivisionAdamWState := do
  let table ← Reference.splitOrder 17
  let sampler ← Reference.firstEpoch 17
  return ⟨table, sampler, fun i => seededScalarState (fanInWeights 8 16 4 17 i)⟩

private theorem initial_eq_map_fanIn :
    divisionAdamWInitial = divisionAdamWFanInInitial.map (DivisionAdamWState.rescale (Real.sqrt 2)) := by
  unfold divisionAdamWInitial divisionAdamWFanInInitial
  cases Reference.splitOrder 17 <;> cases Reference.firstEpoch 17 <;>
    simp [DivisionAdamWState.rescale, initialWeights_eq_sqrtTwo_fanIn, rescale_seeded]

/-- The first 2,000 scheduled updates expressed in the coupled
Capri-Initialization coordinates. -/
noncomputable def divisionAdamWFanInRun : ℕ → Option DivisionAdamWState
  | 0 => divisionAdamWFanInInitial
  | t + 1 => (divisionAdamWFanInRun t).bind
      (divisionAdamWRescaledStep (Real.sqrt 2) (divisionAdamWRate (t + 1)) t)

theorem divisionAdamWRun_eq_map_fanIn (t : ℕ) :
    divisionAdamWRun t = (divisionAdamWFanInRun t).map (DivisionAdamWState.rescale (Real.sqrt 2)) := by
  induction t with
  | zero => exact initial_eq_map_fanIn
  | succ t ih =>
    rw [divisionAdamWRun, divisionAdamWFanInRun, ih]
    cases divisionAdamWFanInRun t with
    | none => rfl
    | some s =>
      exact divisionAdamWStepWithRate_eq_map_rescaled (by positivity) _ t s

/-- Continue from the coupled fan-in state exactly at the original
boundary, keeping its scaled buffers and its completed clock. -/
noncomputable def divisionAdamWFanInContinuation (rate : ℕ → ℝ) : ℕ → Option DivisionAdamWState
  | 0 => divisionAdamWFanInRun 2000
  | t + 1 => (divisionAdamWFanInContinuation rate t).bind
      (divisionAdamWRescaledStep (Real.sqrt 2) (rate t) (2000 + t))

theorem divisionAdamWContinuation_eq_map_fanIn (rate : ℕ → ℝ) (t : ℕ) :
    divisionAdamWContinuation rate t =
      (divisionAdamWFanInContinuation rate t).map (DivisionAdamWState.rescale (Real.sqrt 2)) := by
  induction t with
  | zero => exact divisionAdamWRun_eq_map_fanIn 2000
  | succ t ih =>
    rw [divisionAdamWContinuation, divisionAdamWFanInContinuation, ih]
    cases divisionAdamWFanInContinuation rate t with
    | none => rfl
    | some s =>
      exact divisionAdamWStepWithRate_eq_map_rescaled (by positivity) _ (2000 + t) s

/-- The fan-in state with half the RMS epsilon gives the same logits as
its corresponding reference state, including any continued checkpoint. -/
theorem divisionFanInLogits (s : DivisionAdamWState) :
    capriLogits (CapriMini.epsilon / 2) s.weights =
      CapriNorm.logits (s.rescale (Real.sqrt 2)).weights := by
  rw [← capriLogits_epsilon, DivisionAdamWState.weights_rescale,
    capriLogits_uniformScale (by positivity), Real.sq_sqrt (by norm_num)]

end Transformer.Rotate90.CapriMicro
