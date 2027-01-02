module

public import Mathlib.Analysis.Calculus.ContDiff.Comp
public import Mathlib.Analysis.Calculus.Gradient.Basic
public import Mathlib.Analysis.Calculus.MeanValue
public import Mathlib.Analysis.Normed.Group.Bounded

/-!
# Uniform derivative bounds from translated objectives

Source `experiments/capri_nano/global_smoothness.md`, §1.
Represent every translated objective on the same compact parameter set.
Only smoothness at zero displacement is needed. The displacement
derivative of this family represents the translated raw derivative.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNanoVersionTwo

open scoped NNReal

variable {State Parameter Output : Type*}
  [NormedAddCommGroup State] [NormedSpace ℝ State]
  [NormedAddCommGroup Parameter]
  [NormedAddCommGroup Output] [NormedSpace ℝ Output]

section FirstDerivative

variable [NormedSpace ℝ Parameter]

/-- Global smoothness note, §1, (1)–(2). A compact family of smooth translates
bounds both the objective and its raw derivative. -/
theorem compactTranslateBounds {region : Set State} {objective : Parameter → Output}
    {family : State → Parameter → Output}
    (compact : IsCompact region)
    (smooth : ∀ state ∈ region, ContDiffAt ℝ 1 (Function.uncurry family) (state, 0))
    (cover : ∀ weight, ∃ state ∈ region,
      family state = fun change => objective (weight + change)) :
    ∃ valueBound : ℝ, ∃ derivativeBound : ℝ≥0,
      (∀ weight, ‖objective weight‖ ≤ valueBound) ∧
      (∀ weight, ‖fderiv ℝ objective weight‖ ≤ derivativeBound) ∧
      LipschitzWith derivativeBound objective := by
  have continuousValues : ContinuousOn (fun state => family state 0) region := by
    intro state member
    have sectionSmooth : ContDiffAt ℝ 1 (fun point : State => (point, (0 : Parameter))) state :=
      contDiffAt_id.prodMk contDiffAt_const
    exact ((smooth state member).comp state sectionSmooth).continuousAt.continuousWithinAt
  have continuousDerivatives :
      ContinuousOn (fun state => fderiv ℝ (family state) 0) region := by
    intro state member
    have sectionSmooth : ContDiffAt ℝ 0 (fun _ : State => (0 : Parameter)) state :=
      contDiffAt_const
    exact ((smooth state member).fderiv (g := fun _ => (0 : Parameter))
      sectionSmooth (by exact le_refl _)).continuousAt.continuousWithinAt
  obtain ⟨valueBound, values⟩ := compact.exists_bound_of_continuousOn continuousValues
  obtain ⟨bound, derivatives⟩ := compact.exists_bound_of_continuousOn continuousDerivatives
  have bounded : ∀ weight, ‖fderiv ℝ objective weight‖ ≤ bound := by
    intro weight
    obtain ⟨state, member, translate⟩ := cover weight
    have estimate := derivatives state member
    change ‖fderiv ℝ (family state) 0‖ ≤ bound at estimate
    rw [translate, fderiv_comp_add_left, add_zero] at estimate
    exact estimate
  let derivativeBound : ℝ≥0 := ⟨bound, le_trans (norm_nonneg _) (bounded 0)⟩
  refine ⟨valueBound, derivativeBound, ?_, bounded, ?_⟩
  · intro weight
    obtain ⟨state, member, translate⟩ := cover weight
    have estimate := values state member
    change ‖family state 0‖ ≤ valueBound at estimate
    simpa only [translate, add_zero] using estimate
  · apply lipschitzWith_of_nnNorm_fderiv_le (𝕜 := ℝ)
    · intro weight
      obtain ⟨state, member, translate⟩ := cover weight
      have sectionSmooth : ContDiffAt ℝ 1 (fun change : Parameter => (state, change)) 0 :=
        contDiffAt_const.prodMk contDiffAt_id
      have localDerivative : DifferentiableAt ℝ (family state) 0 :=
        ((smooth state member).comp 0 sectionSmooth).differentiableAt one_ne_zero
      rw [translate, differentiableAt_comp_add_left, add_zero] at localDerivative
      exact localDerivative
    · intro weight
      exact NNReal.coe_le_coe.mp (bounded weight)

example : ∃ valueBound : ℝ, ∃ derivativeBound : ℝ≥0,
    (∀ weight : ℝ, ‖(fun _ : ℝ => (3 : ℝ)) weight‖ ≤ valueBound) ∧
    (∀ weight, ‖fderiv ℝ (fun _ : ℝ => (3 : ℝ)) weight‖ ≤ derivativeBound) ∧
    LipschitzWith derivativeBound (fun _ : ℝ => (3 : ℝ)) := by
  exact compactTranslateBounds (family := fun _ _ : ℝ => (3 : ℝ))
    (region := {(0 : ℝ)}) (objective := fun _ => (3 : ℝ)) isCompact_singleton
    (fun _ _ => contDiffAt_const) (fun _ => ⟨0, Set.mem_singleton _, rfl⟩)

end FirstDerivative

section Gradient

variable [InnerProductSpace ℝ Parameter] [CompleteSpace Parameter]

/-- Global smoothness note, §1, (3). Differentiate the translation identity
once and apply (2) again. The Riesz isometry preserves both bounds. -/
theorem compactTranslateGradient {region : Set State} {objective : Parameter → ℝ}
    {family : State → Parameter → ℝ}
    (compact : IsCompact region)
    (smooth : ∀ state ∈ region, ContDiffAt ℝ 2 (Function.uncurry family) (state, 0))
    (cover : ∀ weight, ∃ state ∈ region,
      family state = fun change => objective (weight + change)) :
    ∃ valueBound : ℝ, ∃ gradientBound smoothnessBound : ℝ≥0,
      (∀ weight, ‖objective weight‖ ≤ valueBound) ∧
      (∀ weight, ‖gradient objective weight‖ ≤ gradientBound) ∧
      LipschitzWith smoothnessBound (gradient objective) := by
  obtain ⟨valueBound, gradientBound, values, derivatives, _⟩ :=
    compactTranslateBounds compact (fun state member => (smooth state member).of_le one_le_two) cover
  let derivativeFamily := fun state => fderiv ℝ (family state)
  have joint : ∀ state ∈ region,
      ContDiffAt ℝ 1 (Function.uncurry derivativeFamily) (state, (0 : Parameter)) := by
    intro state member
    let repeated := fun pair : State × Parameter => family pair.1
    have liftSmooth : ContDiffAt ℝ 2
        (fun point : (State × Parameter) × Parameter => (point.1.1, point.2))
        ((state, 0), 0) := contDiffAt_fst.fst.prodMk contDiffAt_snd
    have lifted : ContDiffAt ℝ 2 (Function.uncurry repeated) ((state, 0), 0) :=
      (smooth state member).comp
        (f := fun point : (State × Parameter) × Parameter => (point.1.1, point.2))
        ((state, 0), 0) liftSmooth
    exact lifted.fderiv (g := Prod.snd) contDiffAt_snd (by exact le_refl _)
  have represents : ∀ weight, ∃ state ∈ region,
      derivativeFamily state = fun change => fderiv ℝ objective (weight + change) := by
    intro weight
    obtain ⟨state, member, translate⟩ := cover weight
    refine ⟨state, member, ?_⟩
    funext change
    change fderiv ℝ (family state) change = _
    rw [translate, fderiv_comp_add_left]
  obtain ⟨_, smoothnessBound, _, _, estimate⟩ :=
    compactTranslateBounds (objective := fderiv ℝ objective) compact joint represents
  refine ⟨valueBound, gradientBound, smoothnessBound, values, ?_, ?_⟩
  · intro weight
    rw [gradient, LinearIsometryEquiv.norm_map]
    exact derivatives weight
  · apply LipschitzWith.of_dist_le_mul
    intro left right
    rw [gradient, gradient, LinearIsometryEquiv.dist_map]
    exact estimate.dist_le_mul left right

example : ∃ valueBound : ℝ, ∃ gradientBound smoothnessBound : ℝ≥0,
    (∀ weight : ℝ, ‖(fun _ : ℝ => (3 : ℝ)) weight‖ ≤ valueBound) ∧
    (∀ weight, ‖gradient (fun _ : ℝ => (3 : ℝ)) weight‖ ≤ gradientBound) ∧
    LipschitzWith smoothnessBound (gradient (fun _ : ℝ => (3 : ℝ))) := by
  exact compactTranslateGradient (family := fun _ _ : ℝ => (3 : ℝ))
    (region := {(0 : ℝ)}) (objective := fun _ => (3 : ℝ)) isCompact_singleton
    (fun _ _ => contDiffAt_const) (fun _ => ⟨0, Set.mem_singleton _, rfl⟩)

end Gradient

end Transformer.Rotate90.CapriNanoVersionTwo
