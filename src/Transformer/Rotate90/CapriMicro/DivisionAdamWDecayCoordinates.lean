module

public import Transformer.Rotate90.CapriMicro.DivisionEffectiveSchedule

/-!
# The native division continuation in coordinates that absorb decay

Source: `review/flat_spectrum.md`, *AdamW in coordinates that absorb decay*.
The scaled continuation starts with the exact update-2,000 state. Each
step uses the source sampler and clock, with the two buffers expressed
in gradient units at that step's scale. No assumption on the native
gradient or on the ReLU signs is needed.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Grokking.AdamW

/-- Scheduled step in the moving coordinates. The new weight is computed
with the current gradient units, then both updated moments are expressed
in the next scale's gradient units. -/
noncomputable def divisionAdamWEffectiveStep (c c' rate : ℝ) (completed : ℕ)
    (s : DivisionAdamWState) : Option DivisionAdamWState :=
  (CapriMini.scheduledBatch CapriMini.fullTraining completed s.table s.sampler).map fun out =>
    let optimizer i :=
      (scalarNativeStep (9 / 10) (98 / 100) (c * (1 / 100000000)) 0 rate (s.optimizer i)
        (divisionBatchGradient (CapriMini.epsilon / c ^ 2) s.weights out.2 i)).scaleMoments (c' / c)
    { s with sampler := out.1, optimizer }

/-- The exact same scheduled update in the two sets of coordinates. -/
theorem divisionAdamWStep_eq_map_effective {c c' : ℝ} (hc : 0 < c) (hc' : 0 < c')
    (nativeRate rate : ℝ) (hRate : nativeRate = c' * rate) (hScale : c' = c * (1 - nativeRate / 100))
    (completed : ℕ) (s : DivisionAdamWState) :
    divisionAdamWStepWithRate nativeRate completed (s.rescale c) =
      (divisionAdamWEffectiveStep c c' rate completed s).map (DivisionAdamWState.rescale c') := by
  obtain ⟨⟨sampler, batch⟩, hb⟩ :=
    CapriMini.scheduledBatch_total CapriMini.fullTraining completed s.table s.sampler
  have hbatch : CapriMini.scheduledBatch CapriMini.fullTraining completed
      (s.rescale c).table (s.rescale c).sampler = some (sampler, batch) := hb
  rw [divisionAdamWStep_eq_some_of_batch _ _ _ _ _ hbatch, divisionAdamWEffectiveStep, hb]
  simp only [Option.map_some]
  congr 1
  simp only [DivisionAdamWState.rescale]
  apply congrArg (DivisionAdamWState.mk s.table sampler)
  funext i
  change scalarNativeStep (9 / 10) (98 / 100) (1 / 100000000) (1 / 100) nativeRate
      ((s.optimizer i).rescale c)
      (divisionBatchGradient CapriMini.epsilon (s.rescale c).weights batch i) = _
  rw [DivisionAdamWState.weights_rescale, divisionBatchGradient_uniformScale hc]
  apply scalarNativeStep_decay_coordinates hc hc' _ _ _ _ _ _ _ _ hRate
  simpa only [div_eq_mul_inv, one_mul] using hScale

/-- Start the transformation at update 2,000 in any positive units.
The expression carries the given starting sampler and buffers. -/
noncomputable def divisionAdamWEffectiveRun (initial : ℝ) (rate : ℕ → ℝ)
    (s : DivisionAdamWState) : ℕ → Option DivisionAdamWState
  | 0 => some s
  | t + 1 => (divisionAdamWEffectiveRun initial rate s t).bind
      (divisionAdamWEffectiveStep (divisionDecayScale initial rate t)
        (divisionDecayScale initial rate (t + 1)) (rate t) (2000 + t))

/-- Each scaled state gives the native continuation from the exact
seeded endpoint, with its own weights, moments, clock and split. -/
theorem divisionAdamWContinuation_eq_map_effective {initial : ℝ} (hi : 0 < initial)
    {rate : ℕ → ℝ} (hr : ∀ t, 0 ≤ rate t) {seed : UInt32} {s : DivisionAdamWState}
    (hinit : divisionAdamWRun 2000 seed = some (s.rescale initial)) (t : ℕ) :
    divisionAdamWContinuation (divisionNativeRate initial rate) t seed =
      (divisionAdamWEffectiveRun initial rate s t).map
        (DivisionAdamWState.rescale (divisionDecayScale initial rate t)) := by
  induction t with
  | zero => simpa only [divisionAdamWContinuation, divisionAdamWEffectiveRun,
      Option.map_some, divisionDecayScale_zero] using hinit
  | succ t ih =>
    rw [divisionAdamWContinuation, divisionAdamWEffectiveRun, ih]
    cases divisionAdamWEffectiveRun initial rate s t with
    | none => rfl
    | some s =>
      exact divisionAdamWStep_eq_map_effective (divisionDecayScale_pos hi hr t)
        (divisionDecayScale_pos hi hr (t + 1)) _ _ rfl (divisionDecayScale_succ hi hr t) _ s

/-- Decay in the moving coordinates appears in the RMS epsilon at which
the weights must be read out. The native logits agree exactly. -/
theorem divisionAdamW_effective_logits {c : ℝ} (hc : 0 < c) (s : DivisionAdamWState) :
    CapriNorm.logits (s.rescale c).weights = capriLogits (CapriMini.epsilon / c ^ 2) s.weights := by
  rw [← capriLogits_epsilon, DivisionAdamWState.weights_rescale, capriLogits_uniformScale hc]

private theorem rescale_inverse_then {initial : ℝ} (h : initial ≠ 0) (s : DivisionAdamWState) :
    (s.rescale initial⁻¹).rescale initial = s := by
  cases s with
  | mk table sampler optimizer =>
    apply congrArg (DivisionAdamWState.mk table sampler)
    funext i
    change ((optimizer i).rescale initial⁻¹).rescale initial = optimizer i
    generalize optimizer i = v
    cases v
    simp only [ScalarState.rescale, ScalarState.mk.injEq]
    refine ⟨?_, ?_, ?_, trivial⟩ <;> field_simp

/-- For each seed the native continuation has this moving-coordinate
representation, starting with all of that seed's retained state in the
chosen units. -/
theorem divisionAdamW_exists_effective_initial {initial : ℝ} (hi : 0 < initial)
    {rate : ℕ → ℝ} (hrate : ∀ t, 0 < rate t) (seed : UInt32) :
    ∃ s : DivisionAdamWState, divisionAdamWRun 2000 seed = some (s.rescale initial) ∧
      (∀ t, 0 < divisionNativeRate initial rate t ∧ divisionNativeRate initial rate t < 100) ∧
      ∀ t, divisionAdamWContinuation (divisionNativeRate initial rate) t seed =
        (divisionAdamWEffectiveRun initial rate s t).map
          (DivisionAdamWState.rescale (divisionDecayScale initial rate t)) := by
  obtain ⟨s, hs⟩ := divisionAdamWContinuation_total (fun _ => 0) 0 seed
  have hstarted : divisionAdamWRun 2000 seed = some ((s.rescale initial⁻¹).rescale initial) := by
    rw [rescale_inverse_then hi.ne']
    exact hs
  exact ⟨s.rescale initial⁻¹, hstarted, divisionNativeRate_pos_lt hi hrate,
    divisionAdamWContinuation_eq_map_effective hi (fun t => (hrate t).le) hstarted⟩

example (s : DivisionAdamWState) :=
  divisionAdamWStep_eq_map_effective (c := 1) (c' := 1 / 2) (by norm_num) (by norm_num)
    50 100 (by norm_num) (by norm_num) 2000 s

example (s : DivisionAdamWState) := divisionAdamW_effective_logits
  (c := Real.sqrt 2) (by positivity) s

example := divisionAdamW_exists_effective_initial (initial := Real.sqrt 2) (by positivity)
  (rate := fun _ => 1) (fun _ => zero_lt_one) 11

example := divisionAdamW_exists_effective_initial (initial := Real.sqrt 2) (by positivity)
  (rate := fun _ => 1) (fun _ => zero_lt_one) 17

end Transformer.Rotate90.CapriMicro
