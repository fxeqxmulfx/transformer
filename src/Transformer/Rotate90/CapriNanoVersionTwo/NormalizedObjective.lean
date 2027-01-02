module

public import Mathlib.Analysis.InnerProductSpace.PiL2
public import Mathlib.Topology.Order.Compact
public import Transformer.Rotate90.CapriNanoVersionTwo.CompactTranslates
public import Transformer.Rotate90.CapriNanoVersionTwo.GroupTranslation

/-!
# A globally Lipschitz gradient after positive-offset group normalization

Source `experiments/capri_nano/global_smoothness.md`, §3.
The parameter norm is Euclidean on all coordinates together. The compact
box used in the proof has one extra reciprocal radius per group.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNanoVersionTwo

open scoped NNReal

/-- Global smoothness note, §3. Each group occupies one row in the
flattened parameter space, including a column of a projection. -/
abbrev RawWeights (ParameterGroup Channel : Type*) :=
  EuclideanSpace ℝ (ParameterGroup × Channel)

/-- Global smoothness note, (7). The direction and inverse radius
can vary independently in the compact box used for the proof. -/
abbrev GroupCoordinates (ParameterGroup Channel : Type*) :=
  (ParameterGroup → Channel → ℝ) × (ParameterGroup → ℝ)

variable {ParameterGroup Channel : Type*} [Fintype ParameterGroup] [Fintype Channel]

/-- Global smoothness note, (7). All normalized groups before the
fixed rescaling of the table. -/
noncomputable def effectiveWeights (offset : ParameterGroup → ℝ)
    (weight : RawWeights ParameterGroup Channel) (group : ParameterGroup) : Channel → ℝ :=
  groupDirection (offset group) (fun index => weight (group, index))

/-- Global smoothness note, (7). Evaluate a translated objective in
compact coordinates. -/
noncomputable def translatedWeights (state : GroupCoordinates ParameterGroup Channel)
    (change : RawWeights ParameterGroup Channel) (group : ParameterGroup) : Channel → ℝ :=
  translatedDirection (state.1 group) (state.2 group) (fun index => change (group, index))

/-- Global smoothness note, §3 after (7). The joint map is smooth at
zero displacement for every point in the enclosing box. -/
theorem translatedWeightsSmooth (state : GroupCoordinates ParameterGroup Channel) :
    ContDiffAt ℝ 2 (Function.uncurry translatedWeights) (state, 0) := by
  let point := (state, (0 : RawWeights ParameterGroup Channel))
  have directions : ContDiffAt ℝ 2
      (fun pair : GroupCoordinates ParameterGroup Channel × RawWeights ParameterGroup Channel =>
        pair.1.1) point := contDiffAt_fst.fst
  have inverses : ContDiffAt ℝ 2
      (fun pair : GroupCoordinates ParameterGroup Channel × RawWeights ParameterGroup Channel =>
        pair.1.2) point := contDiffAt_fst.snd
  apply contDiffAt_pi.mpr
  intro group
  apply contDiffAt_pi.mpr
  intro channel
  refine groupTranslationSmooth
    (point := point) (direction := fun pair => pair.1.1 group)
    (inverse := fun pair => pair.1.2 group)
    (change := fun pair index => pair.2 (group, index))
    (contDiffAt_pi.mp (contDiffAt_pi.mp directions group))
    (contDiffAt_pi.mp inverses group) ?_ ?_ channel
  · intro index
    let projection := PiLp.proj 2 (𝕜 := ℝ)
      (fun _ : ParameterGroup × Channel => ℝ) (group, index)
    exact projection.contDiff.contDiffAt.comp (f := Prod.snd) point contDiffAt_snd
  · intro index
    exact PiLp.zero_apply (fun _ : ParameterGroup × Channel => ℝ) (group, index)

example : ContDiffAt ℝ 2 (Function.uncurry translatedWeights)
    ((0 : GroupCoordinates (Fin 2) (Fin 3)), 0) :=
  translatedWeightsSmooth _

/-- Global smoothness note, (8). No hypothesis on the raw weights,
step size, trajectory, or growth of group radii is required. -/
theorem normalizedObjectiveSmoothness {offset : ParameterGroup → ℝ}
    {effective : (ParameterGroup → Channel → ℝ) → ℝ}
    (positive : ∀ group, 0 < offset group) (smooth : ContDiff ℝ 2 effective) :
    ∃ valueBound : ℝ, ∃ gradientBound smoothnessBound : ℝ≥0,
      (∀ weight, ‖effective (effectiveWeights offset weight)‖ ≤ valueBound) ∧
      (∀ weight, ‖gradient (effective ∘ effectiveWeights offset) weight‖ ≤ gradientBound) ∧
      LipschitzWith smoothnessBound (gradient (effective ∘ effectiveWeights offset)) := by
  let lower : GroupCoordinates ParameterGroup Channel :=
    (fun _ _ => -1, fun _ => 0)
  let upper : GroupCoordinates ParameterGroup Channel :=
    (fun _ _ => 1, fun group => (Real.sqrt (offset group))⁻¹)
  let family := fun state change => effective (translatedWeights state change)
  apply compactTranslateGradient (family := family) (objective := effective ∘ effectiveWeights offset)
    (region := Set.Icc lower upper) isCompact_Icc
  · intro state _
    exact smooth.contDiffAt.comp (f := Function.uncurry translatedWeights)
      (state, 0) (translatedWeightsSmooth state)
  · intro weight
    let row := fun (group : ParameterGroup) (index : Channel) => weight (group, index)
    let state : GroupCoordinates ParameterGroup Channel :=
      (effectiveWeights offset weight, fun group => (groupRadius (offset group) (row group))⁻¹)
    have bounds := fun group => groupCoordinatesBounded (positive group) (row group)
    refine ⟨state, ⟨⟨?_, ?_⟩, ⟨?_, ?_⟩⟩, ?_⟩
    · intro group channel
      exact (abs_le.mp ((bounds group).1 channel)).1
    · intro group
      exact (bounds group).2.1
    · intro group channel
      exact (abs_le.mp ((bounds group).1 channel)).2
    · intro group
      exact (bounds group).2.2
    · funext change
      change effective (translatedWeights state change) = effective (effectiveWeights offset (weight + change))
      congr 1
      funext group
      exact groupTranslationExact (positive group) (row group)
        (fun index => change (group, index))

example :
    let effective := fun direction : Fin 2 → Fin 3 → ℝ => direction 0 1 ^ 2
    let offset := fun _ : Fin 2 => (1 : ℝ)
    ∃ valueBound : ℝ, ∃ gradientBound smoothnessBound : ℝ≥0,
      (∀ weight, ‖effective (effectiveWeights offset weight)‖ ≤ valueBound) ∧
      (∀ weight, ‖gradient (effective ∘ effectiveWeights offset) weight‖ ≤ gradientBound) ∧
      LipschitzWith smoothnessBound (gradient (effective ∘ effectiveWeights offset)) := by
  intro effective offset
  apply normalizedObjectiveSmoothness (effective := effective) (offset := offset) (fun _ => zero_lt_one)
  apply contDiff_iff_contDiffAt.mpr
  intro point
  have identitySmooth : ContDiffAt ℝ 2 (fun direction => direction) point := contDiffAt_id
  exact (contDiffAt_pi.mp (contDiffAt_pi.mp identitySmooth 0) 1).pow 2

end Transformer.Rotate90.CapriNanoVersionTwo
