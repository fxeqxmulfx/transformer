module

public import Mathlib.MeasureTheory.Measure.Lebesgue.EqHaar
public import Transformer.Grokking.Protocol.AdamConvergence.RateStep

/-!
# An update of AdamW with its moments is a nonsingular map of the states, at every rate

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `adamw` (the trainer that
`experiments/capri_milli_v3` shares). Gradient descent `x ↦ x - rate · ∇f x` can send a set of
positive measure to a point when `rate · ∇²f` has the eigenvalue `1`, and the theorems on avoided
saddle points assume a small rate for this reason (arXiv:1710.07406, §5.1). AdamW with its moments
does not have the problem. As a map of the states `(x, m, v)` an update is a composition of

* the scaling `(x, m, v) ↦ ((1 - rate · decay) x, β₁ m, β₂ v)`,
* the shear that adds `(1 - β₁) g` to `m` and `(1 - β₂) g²` to `v`, where `g` depends on `x` alone,
* the shear that subtracts the direction from `x`, which depends on the new `m` and `v` alone.

A shear preserves the volume and the scaling multiplies it by a nonzero constant. So the states
that an update sends into a null set form a null set, whatever the rate and the gradient
(`quasiMeasurePreserving_stateStep`).
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open MeasureTheory Measure

variable {ι : Type*} {hyper : Hyper} {decay : ι → ℝ} {field : (ι → ℝ) → ι → ℝ}

/-- Update `step` of AdamW on the triples of parameters, first and second moments. -/
noncomputable def stateStep (hyper : Hyper) (decay : ι → ℝ) (field : (ι → ℝ) → ι → ℝ) (step : ℕ)
    (state : MomentSpace ι) : MomentSpace ι :=
  let first i := hyper.beta1 * state.2.1 i + (1 - hyper.beta1) * field state.1 i
  let second i := hyper.beta2 * state.2.2 i + (1 - hyper.beta2) * field state.1 i ^ 2
  (fun i => (1 - hyper.rateAt step * decay i) * state.1 i - hyper.rateAt step *
      (first i / (1 - hyper.beta1 ^ step) /
        (√(second i) / √(1 - hyper.beta2 ^ step) + hyper.eps)), first, second)

variable [Fintype ι]

instance : (volume : Measure ((ι → ℝ) × (ι → ℝ))).IsAddHaarMeasure :=
  Measure.prod.instIsAddHaarMeasure (volume : Measure (ι → ℝ)) (volume : Measure (ι → ℝ))

instance : (volume : Measure (MomentSpace ι)).IsAddHaarMeasure :=
  Measure.prod.instIsAddHaarMeasure (volume : Measure (ι → ℝ))
    (volume : Measure ((ι → ℝ) × (ι → ℝ)))

/-- A shear of the moments by functions of the parameters preserves the volume. -/
lemma measurePreserving_shear_moments {shift : (ι → ℝ) → (ι → ℝ) × (ι → ℝ)}
    (measurable : Measurable shift) :
    MeasurePreserving (fun state : MomentSpace ι => (state.1, state.2 + shift state.1)) :=
  (MeasurePreserving.id (volume : Measure (ι → ℝ))).skew_product
    (g := fun point (moments : (ι → ℝ) × (ι → ℝ)) => moments + shift point)
    (measurable_snd.add (measurable.comp measurable_fst))
    (Filter.Eventually.of_forall fun point => map_add_right_eq_self volume (shift point))

/-- A shear of the parameters by a function of the moments preserves the volume. -/
lemma measurePreserving_shear_params {shift : (ι → ℝ) × (ι → ℝ) → ι → ℝ}
    (measurable : Measurable shift) :
    MeasurePreserving (fun state : MomentSpace ι => (state.1 + shift state.2, state.2)) := by
  have inner : MeasurePreserving (fun pair : ((ι → ℝ) × (ι → ℝ)) × (ι → ℝ) =>
      (pair.1, pair.2 + shift pair.1)) :=
    (MeasurePreserving.id (volume : Measure ((ι → ℝ) × (ι → ℝ)))).skew_product
      (g := fun moments (point : ι → ℝ) => point + shift moments)
      (measurable_snd.add (measurable.comp measurable_fst))
      (Filter.Eventually.of_forall fun moments => map_add_right_eq_self volume (shift moments))
  exact (measurePreserving_swap (μ := volume) (ν := volume)).comp
    (inner.comp (measurePreserving_swap (μ := volume) (ν := volume)))

/-- The scaling of the parameters by the decay and of the moments by `β₁` and `β₂`. -/
def scaleState (shrink : ι → ℝ) (beta1 beta2 : ℝ) : MomentSpace ι →ₗ[ℝ] MomentSpace ι where
  toFun state := (fun i => shrink i * state.1 i, fun i => beta1 * state.2.1 i,
    fun i => beta2 * state.2.2 i)
  map_add' one two := by
    refine Prod.ext (funext fun i => ?_) (Prod.ext (funext fun i => ?_) (funext fun i => ?_)) <;>
      exact mul_add _ _ _
  map_smul' scalar state := by
    refine Prod.ext (funext fun i => ?_) (Prod.ext (funext fun i => ?_) (funext fun i => ?_)) <;>
      exact mul_left_comm _ _ _

lemma quasiMeasurePreserving_scaleState {shrink : ι → ℝ} {beta1 beta2 : ℝ}
    (shrink_ne : ∀ i, shrink i ≠ 0) (beta1_ne : beta1 ≠ 0) (beta2_ne : beta2 ≠ 0) :
    QuasiMeasurePreserving (scaleState shrink beta1 beta2) volume volume := by
  have injective : Function.Injective (scaleState shrink beta1 beta2) := fun one two same => by
    refine Prod.ext (funext fun i => ?_) (Prod.ext (funext fun i => ?_) (funext fun i => ?_))
    · exact mul_left_cancel₀ (shrink_ne i) (congrFun (congrArg Prod.fst same) i)
    · exact mul_left_cancel₀ beta1_ne (congrFun (congrArg (fun state => state.2.1) same) i)
    · exact mul_left_cancel₀ beta2_ne (congrFun (congrArg (fun state => state.2.2) same) i)
  exact LinearMap.quasiMeasurePreserving volume _
    (LinearEquiv.isUnit_det' (LinearEquiv.ofInjectiveEndo _ injective)).ne_zero

/-- **An update of AdamW is a nonsingular map of the states**: the states that it sends into a null
set form a null set, for every measurable gradient field and every rate with
`rate · decay ≠ 1`. -/
theorem quasiMeasurePreserving_stateStep (beta1_ne : hyper.beta1 ≠ 0) (beta2_ne : hyper.beta2 ≠ 0)
    (measurable : Measurable field) {step : ℕ}
    (shrink_ne : ∀ i, 1 - hyper.rateAt step * decay i ≠ 0) :
    QuasiMeasurePreserving (stateStep hyper decay field step) volume volume := by
  set back : (ι → ℝ) → ι → ℝ := fun point =>
    field fun i => point i / (1 - hyper.rateAt step * decay i) with back_eq
  have back_measurable : Measurable back := measurable.comp
    (Measurable.of_eval fun i => (measurable_pi_apply i).div_const _)
  have entry (i : ι) : Measurable fun point => back point i :=
    (measurable_pi_apply i).comp back_measurable
  have moments : Measurable fun point : ι → ℝ =>
      ((fun i => (1 - hyper.beta1) * back point i, fun i => (1 - hyper.beta2) * back point i ^ 2) :
        (ι → ℝ) × (ι → ℝ)) :=
    (Measurable.of_eval fun i => (entry i).const_mul _).prodMk
      (Measurable.of_eval fun i => ((entry i).pow_const 2).const_mul _)
  have params : Measurable fun pair : (ι → ℝ) × (ι → ℝ) => fun i => -(hyper.rateAt step *
      (pair.1 i / (1 - hyper.beta1 ^ step) /
        (√(pair.2 i) / √(1 - hyper.beta2 ^ step) + hyper.eps))) := by
    refine Measurable.of_eval fun i => ?_
    have first : Measurable fun pair : (ι → ℝ) × (ι → ℝ) => pair.1 i :=
      (measurable_pi_apply i).comp measurable_fst
    have second : Measurable fun pair : (ι → ℝ) × (ι → ℝ) => pair.2 i :=
      (measurable_pi_apply i).comp measurable_snd
    fun_prop
  have whole := (measurePreserving_shear_params params).quasiMeasurePreserving.comp
    ((measurePreserving_shear_moments moments).quasiMeasurePreserving.comp
      (quasiMeasurePreserving_scaleState shrink_ne beta1_ne beta2_ne))
  convert whole using 1
  funext state
  have undo : back (fun i => (1 - hyper.rateAt step * decay i) * state.1 i) = field state.1 :=
    congrArg field (funext fun i => mul_div_cancel_left₀ _ (shrink_ne i))
  have expand : ∀ i, (stateStep hyper decay field step state).1 i = _ :=
    fun i => sub_eq_add_neg _ _
  refine Prod.ext (funext fun i => ?_) (Prod.ext (funext fun i => ?_) (funext fun i => ?_))
  · rw [expand]
    simp only [Function.comp_apply, scaleState, LinearMap.coe_mk, AddHom.coe_mk, undo,
      Prod.fst_add, Prod.snd_add, Pi.add_apply]
  all_goals
    simp only [stateStep, Function.comp_apply, scaleState, LinearMap.coe_mk, AddHom.coe_mk, undo,
      Prod.fst_add, Prod.snd_add, Pi.add_apply]

/-! The witnesses: the constants of the source on one coordinate with the gradient `x`, and update
`12`, the first after the warmup. -/

example := quasiMeasurePreserving_stateStep (hyper := Hyper.source 1) (decay := 1)
  (field := fun point : Unit → ℝ => point) (by norm_num [Hyper.source]) (by norm_num [Hyper.source])
  measurable_id (step := 12) (fun _ => by norm_num [Hyper.source, Hyper.rateAt])

example := measurePreserving_shear_moments (ι := Unit) (shift := fun point => (point, point))
  (measurable_id.prodMk measurable_id)

example := measurePreserving_shear_params (ι := Unit) (shift := fun pair => pair.1) measurable_fst

example := quasiMeasurePreserving_scaleState (ι := Unit) (shrink := 1) (beta1 := 1) (beta2 := 1)
  (fun _ => one_ne_zero) one_ne_zero one_ne_zero

end Transformer.Grokking.Protocol.AdamConvergence
