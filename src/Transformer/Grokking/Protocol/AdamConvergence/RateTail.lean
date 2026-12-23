module

public import Mathlib.MeasureTheory.Function.Jacobian
public import Transformer.Grokking.Protocol.AdamConvergence.RateStay

/-!
# The run of AdamW from any state

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `adamw` (the trainer that
`experiments/capri_milli_v3` shares). `adamTail` continues a run of the partially decayed AdamW
from the state after any update; the run from zero moments is one of these
(`partialAdamRun_add`). In the coordinates `(x, m, √v)` it is `rootTail` (`rootsOf_tail`), and the
states that it sends into a null set form a null set (`quasiMeasurePreserving_tail`).

If the parameters converge to a point with the gradient `g`, the moments converge to `g` and `g²`,
so the states converge to `restState` (`tendsto_rootsOf_tail`). Two lemmas pass between `v` and
`√v`: the square is smooth, so a null set of the states with roots comes from a null set of states
(`volume_rootsOf_preimage`).
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Filter Topology MeasureTheory Measure

variable {ι : Type*} {hyper : Hyper} {decays : ι → Bool} {field : (ι → ℝ) → ι → ℝ}

/-- The parameters, first and second moments of a state, as a triple. -/
def tripleOf (state : AdamState ι) : MomentSpace ι := (state.params, state.first, state.second)

/-- The state with the parameters, first and second moments of a triple. -/
def stateOf (triple : MomentSpace ι) : AdamState ι := ⟨triple.1, triple.2.1, triple.2.2⟩

/-- The triple with the roots of the second moments. -/
noncomputable def rootsOf (triple : MomentSpace ι) : MomentSpace ι :=
  (triple.1, triple.2.1, fun i => √(triple.2.2 i))

/-- **The run from a state**: the state after `count` further updates, when `state` is the state
after update `start`. -/
noncomputable def adamTail (hyper : Hyper) (decays : ι → Bool) (field : (ι → ℝ) → ι → ℝ)
    (start : ℕ) (state : AdamState ι) : ℕ → AdamState ι
  | 0 => state
  | count + 1 => partialAdamStep hyper decays (start + count + 1)
      (field (adamTail hyper decays field start state count).params)
      (adamTail hyper decays field start state count)

/-- **The run from zero moments** continues as the run from its own state. -/
theorem partialAdamRun_add (hyper : Hyper) (decays : ι → Bool) (field : (ι → ℝ) → ι → ℝ)
    (initial : ι → ℝ) (start count : ℕ) :
    partialAdamRun hyper decays field initial (start + count) =
      adamTail hyper decays field start
        (partialAdamRun hyper decays field initial start) count := by
  induction count with
  | zero => rfl
  | succ count previous =>
    rw [← add_assoc, partialAdamRun, previous]
    rfl

lemma tripleOf_partialAdamStep (step : ℕ) (state : AdamState ι) :
    tripleOf (partialAdamStep hyper decays step (field state.params) state) =
      stateStep hyper (coordinateDecay hyper.decay decays) field step (tripleOf state) := by
  refine Prod.ext (funext fun i => ?_) rfl
  rcases decision : decays i <;>
  · simp only [tripleOf, partialAdamStep, adamStep, stateStep, coordinateDecay, decision,
      Hyper.rateAt, ite_true, ite_false, Bool.false_eq_true]
    ring

/-- With nonnegative second moments the update in the roots is `rootStep`. -/
lemma rootsOf_stateStep {decay : ι → ℝ} (step : ℕ) {state : MomentSpace ι}
    (nonneg : ∀ i, 0 ≤ state.2.2 i) :
    rootsOf (stateStep hyper decay field step state) =
      rootStep hyper decay field step (rootsOf state) := by
  have root (i : ι) : rootPart hyper field (rootsOf state) i =
      √(hyper.beta2 * state.2.2 i + (1 - hyper.beta2) * field state.1 i ^ 2) := by
    rw [rootPart, rootsOf, Real.sq_sqrt (nonneg i)]
  refine Prod.ext (funext fun i => ?_) (Prod.ext rfl (funext fun i => (root i).symm))
  simp only [rootStep, root]
  rfl

lemma adamTail_second_nonneg (steady : SteadyHyper hyper) (start : ℕ) {state : AdamState ι}
    (nonneg : ∀ i, 0 ≤ state.second i) (count : ℕ) (i : ι) :
    0 ≤ (adamTail hyper decays field start state count).second i := by
  induction count with
  | zero => exact nonneg i
  | succ count previous =>
    exact add_nonneg (mul_nonneg steady.beta2_pos.le previous)
      (mul_nonneg (by linarith [steady.beta2_lt]) (sq_nonneg _))

/-- **In the roots of the second moments the run is `rootTail`.** -/
theorem rootsOf_tail (steady : SteadyHyper hyper) (start : ℕ) {state : AdamState ι}
    (nonneg : ∀ i, 0 ≤ state.second i) (late count : ℕ) :
    rootTail hyper (coordinateDecay hyper.decay decays) field (start + late)
      (rootsOf (tripleOf (adamTail hyper decays field start state late))) count =
      rootsOf (tripleOf (adamTail hyper decays field start state (late + count))) := by
  induction count with
  | zero => rfl
  | succ count previous =>
    rw [rootTail, previous, ← add_assoc, adamTail, tripleOf_partialAdamStep, rootsOf_stateStep]
    · rw [add_assoc start]
    · exact adamTail_second_nonneg steady start nonneg _

/-- **At a limit of the parameters the state converges to `restState`.** -/
theorem tendsto_rootsOf_tail (steady : SteadyHyper hyper) (continuous : Continuous field)
    (start : ℕ) (state : AdamState ι) {limit : ι → ℝ}
    (tends : Tendsto (fun count => (adamTail hyper decays field start state count).params) atTop
      (𝓝 limit)) :
    Tendsto (fun count => rootsOf (tripleOf (adamTail hyper decays field start state count))) atTop
      (𝓝 (restState field limit)) := by
  have gradients (i : ι) : Tendsto (fun count =>
      field (adamTail hyper decays field start state count).params i) atTop (𝓝 (field limit i)) :=
    (((continuous_apply i).comp continuous).tendsto limit).comp tends
  refine tends.prodMk_nhds ((tendsto_pi_nhds.2 fun i => ?_).prodMk_nhds
    (tendsto_pi_nhds.2 fun i => ?_))
  · exact tendsto_movingAverage steady.beta1_pos.le steady.beta1_lt (fun count => rfl) (gradients i)
  · have second := tendsto_movingAverage steady.beta2_pos.le steady.beta2_lt
      (x := fun count => (adamTail hyper decays field start state count).second i)
      (fun count => rfl) ((gradients i).pow 2)
    have root := second.sqrt
    rwa [Real.sqrt_sq_eq_abs] at root

variable [Fintype ι]

/-- **The states that the run sends into a null set form a null set.** -/
theorem quasiMeasurePreserving_tail (steady : SteadyHyper hyper) (measurable : Measurable field)
    (start count : ℕ) : QuasiMeasurePreserving
      (fun triple : MomentSpace ι =>
        tripleOf (adamTail hyper decays field start (stateOf triple) count)) volume volume := by
  induction count with
  | zero => exact _root_.MeasureTheory.QuasiMeasurePreserving.id _
  | succ count previous =>
    have shrink_ne (i : ι) : 1 - hyper.rateAt (start + count + 1) *
        coordinateDecay hyper.decay decays i ≠ 0 := by
      have small := mul_le_mul (hyper.rateAt_le steady.rate_pos.le (start + count + 1))
        (coordinateDecay_le steady.decay_nonneg decays i)
        (coordinateDecay_nonneg steady.decay_nonneg decays i) steady.rate_pos.le
      linarith [steady.shrinks]
    refine ((quasiMeasurePreserving_stateStep steady.beta1_pos.ne' steady.beta2_pos.ne' measurable
      shrink_ne).comp previous).congr (Eventually.of_forall fun triple => ?_)
    exact (tripleOf_partialAdamStep _ _).symm

/-- **Null sets of states with roots come from null sets of states**: the squares are a smooth
function of the roots. -/
theorem volume_rootsOf_preimage {null : Set (MomentSpace ι)} (zero : volume null = 0) :
    volume {triple : MomentSpace ι | (∀ i, 0 ≤ triple.2.2 i) ∧ rootsOf triple ∈ null} = 0 := by
  have smooth : Differentiable ℝ fun triple : MomentSpace ι =>
      ((triple.1, triple.2.1, fun i => triple.2.2 i ^ 2) : MomentSpace ι) := by
    fun_prop
  refine measure_mono_null (fun triple member => ?_)
    (addHaar_image_eq_zero_of_differentiableOn_of_addHaar_eq_zero volume
      (smooth.differentiableOn (s := null)) zero)
  exact ⟨rootsOf triple, member.2, Prod.ext rfl (Prod.ext rfl (funext fun i =>
    Real.sq_sqrt (member.1 i)))⟩

/-! The witnesses: the constants of the source on one coordinate with the gradient `x`; from the
state zero the run stays at zero. -/

example := partialAdamRun_add (Hyper.source 1) (fun _ : Unit => true) id 1 2 3

example := rootsOf_tail (decays := fun _ : Unit => true) (field := id) steadyHyper_source 2
  (state := ⟨1, 0, 0⟩) (fun _ => le_rfl) 3 4

example : Tendsto (fun count => rootsOf (tripleOf (adamTail (Hyper.source 1) (fun _ : Unit => true)
    (fun _ => 0) 2 ⟨0, 0, 0⟩ count))) atTop (𝓝 (restState (fun _ => 0) 0)) := by
  refine tendsto_rootsOf_tail steadyHyper_source continuous_const 2 _ ?_
  have zero (count : ℕ) : adamTail (Hyper.source 1) (fun _ : Unit => true) (fun _ => 0) 2
      ⟨0, 0, 0⟩ count = ⟨0, 0, 0⟩ := by
    induction count with
    | zero => rfl
    | succ count previous =>
      rw [adamTail, previous]
      simp only [partialAdamStep, adamStep]
      congr 1 <;> (funext index; simp)
  simp [zero]

example := quasiMeasurePreserving_tail (decays := fun _ : Unit => true) (field := id)
  steadyHyper_source measurable_id 2 3

example := volume_rootsOf_preimage (ι := Unit) (null := ∅) measure_empty

example := rootsOf_stateStep (hyper := Hyper.source 1) (field := id) (decay := 1) 2
  (state := ((1 : Unit → ℝ), 0, 1)) fun _ => zero_le_one

example := adamTail_second_nonneg (decays := fun _ : Unit => true) (field := id) steadyHyper_source
  2 (state := ⟨1, 0, 1⟩) (fun _ => zero_le_one) 3 ()

end Transformer.Grokking.Protocol.AdamConvergence
