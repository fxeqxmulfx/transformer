module

public import Transformer.Grokking.Protocol.AdamConvergence.RateAvoid

/-!
# The curvature that a learning rate allows at a rest point, through the weights alone

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `adamw` (the trainer that
`experiments/capri_milli_v3` shares); `review/flat_spectrum.md`, item WD13. A limit of AdamW
balances the decay against the normalized gradient, `decay · x = -g / (|g| + ε)`
(`decay_mul_eq_of_tendsto_tail`). So the scale `|g| + ε` of a coordinate is `ε / (1 - decay |x|)`
there: a rest point has gradients of the size `ε`, and the scales that divide the curvature are
known from the weights.

With `ae_curvature_of_tendsto`: for almost every state, a limit has, for every direction `d`,

`-∑ decay ε / (1 - decay |x|)² · d² ≤ ⟨H d, d⟩ ≤
∑ (2 - rate · decay) (1 + β₁) ε / (rate (1 - β₁) (1 - decay |x|)²) · d²`

(`ae_window_of_tendsto`). In particular each second derivative is at most its own weight
(`ae_second_derivative_le`), and a coordinate without decay has a second derivative of at most
`2 (1 + β₁) ε / (rate (1 - β₁))`.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Filter Topology MeasureTheory

variable {ι : Type*} {hyper : Hyper} {decays : ι → Bool} {field : (ι → ℝ) → ι → ℝ}

/-- **The limit of a run from any state** balances the decay against the normalized gradient. -/
theorem decay_mul_eq_of_tendsto_tail (steady : SteadyHyper hyper) (continuous : Continuous field)
    (start : ℕ) {state : AdamState ι} (nonneg : ∀ i, 0 ≤ state.second i) {limit : ι → ℝ}
    (tends : Tendsto (fun count => (adamTail hyper decays field start state count).params) atTop
      (𝓝 limit)) (i : ι) :
    coordinateDecay hyper.decay decays i * limit i =
      -(field limit i / (|field limit i| + hyper.eps)) := by
  have scale_pos := steady.scale_pos (field limit i)
  set states := fun count => rootsOf (tripleOf (adamTail hyper decays field start state count))
  have rests : Tendsto states atTop (𝓝 (restState field limit)) :=
    tendsto_rootsOf_tail steady continuous start state tends
  have steps : Tendsto (fun count : ℕ => start + count + 1) atTop atTop :=
    tendsto_atTop_mono (fun count => show count ≤ start + count + 1 by omega) tendsto_id
  have first := (tendsto_firstPart (hyper := hyper) continuous limit i).comp rests
  have root := (tendsto_rootPart (hyper := hyper) continuous limit i).comp rests
  have correction := (tendsto_correction steady.beta1_pos.le steady.beta1_lt).comp steps
  have memory := ((tendsto_correction steady.beta2_pos.le steady.beta2_lt).comp steps).sqrt
  rw [Real.sqrt_one] at memory
  have direction := (first.div correction one_ne_zero).div
    ((root.div memory one_ne_zero).add_const hyper.eps) (by simpa using scale_pos.ne')
  have old : Tendsto (fun count => (states count).1 i) atTop (𝓝 (limit i)) :=
    ((continuous_apply i).tendsto limit).comp tends
  have new := (tendsto_add_atTop_iff_nat 1).2 old
  have next := (old.const_mul (1 - hyper.rate * coordinateDecay hyper.decay decays i)).sub
    (direction.const_mul hyper.rate)
  have same : (fun count => (states (count + 1)).1 i) =ᶠ[atTop] fun count =>
      (1 - hyper.rate * coordinateDecay hyper.decay decays i) * (states count).1 i -
        hyper.rate * directionPart hyper field (start + count + 1) (states count) i := by
    filter_upwards [eventually_gt_atTop hyper.warmup] with count late
    have formula := rootsOf_tail (decays := decays) (field := field) steady start nonneg count 1
    rw [rootTail, rootTail] at formula
    rw [show states (count + 1) = _ from formula.symm]
    simp only [rootStep, directionPart]
    rw [Hyper.rateAt_of_lt (by omega : hyper.warmup < start + count + 1 - 1)]
  have unique := tendsto_nhds_unique (new.congr' same) next
  rw [div_one, div_one] at unique
  have product : hyper.rate * (coordinateDecay hyper.decay decays i * limit i +
      field limit i / (|field limit i| + hyper.eps)) = 0 := by linear_combination unique
  linarith [(mul_eq_zero.1 product).resolve_left steady.rate_pos.ne']

/-- **The scale of a coordinate at a rest point** is known from the weight: `|g| + ε` is
`ε / (1 - decay |x|)`, and `decay |x| < 1`. -/
theorem scale_eq_of_rest {eps decay slope coordinate : ℝ} (eps_pos : 0 < eps)
    (decay_nonneg : 0 ≤ decay) (balance : decay * coordinate = -(slope / (|slope| + eps))) :
    decay * |coordinate| < 1 ∧ |slope| + eps = eps / (1 - decay * |coordinate|) := by
  have scale_pos : 0 < |slope| + eps := by positivity
  have size : decay * |coordinate| = |slope| / (|slope| + eps) := by
    have := congrArg abs balance
    rwa [abs_mul, abs_of_nonneg decay_nonneg, abs_neg, abs_div, abs_of_pos scale_pos] at this
  have less : decay * |coordinate| < 1 := by
    rw [size, div_lt_one scale_pos]
    linarith
  refine ⟨less, ?_⟩
  rw [eq_div_iff (by linarith), size]
  field_simp
  ring

variable [Fintype ι]

/-- The second derivative of `ε` times the penalty of item WD17 at the weight `x`:
`decay ε / (1 - decay |x|)²`. -/
noncomputable def penaltyCurvature (eps decay coordinate : ℝ) : ℝ :=
  decay * eps / (1 - decay * |coordinate|) ^ 2

/-- **The curvature that a rate allows at a rest point**, as a function of the constants and of the
weight `x` alone: `(2 - rate · decay) (1 + β₁) ε / (rate (1 - β₁) (1 - decay |x|)²)`. -/
noncomputable def allowedCurvature (hyper : Hyper) (decay coordinate : ℝ) : ℝ :=
  (2 - hyper.rate * decay) * (1 + hyper.beta1) * hyper.eps /
    (hyper.rate * (1 - hyper.beta1) * (1 - decay * |coordinate|) ^ 2)

/-- **A necessary condition on the learning rate.** For almost every state at any update, if the
parameters of the continued run of AdamW converge to `limit`, and the gradient field has there a
strict symmetric derivative `H`, then
`-∑ penaltyCurvature · d² ≤ ⟨H d, d⟩ ≤ ∑ allowedCurvature · d²` for every `d`. -/
theorem ae_window_of_tendsto (steady : SteadyHyper hyper) (continuous : Continuous field)
    (decays : ι → Bool) (start : ℕ) :
    ∀ᵐ triple : MomentSpace ι, (∀ i, 0 ≤ triple.2.2 i) →
      ∀ (limit : ι → ℝ) (derivative : (ι → ℝ) →L[ℝ] ι → ℝ),
      HasStrictFDerivAt field derivative limit →
      (∀ first second : ι → ℝ,
        ∑ i, derivative first i * second i = ∑ i, first i * derivative second i) →
      Tendsto (fun count => (adamTail hyper decays field start (stateOf triple) count).params) atTop
        (𝓝 limit) → ∀ direction : ι → ℝ,
      -∑ i, penaltyCurvature hyper.eps (coordinateDecay hyper.decay decays i) (limit i) *
          direction i ^ 2 ≤ ∑ i, derivative direction i * direction i ∧
      ∑ i, derivative direction i * direction i ≤
        ∑ i, allowedCurvature hyper (coordinateDecay hyper.decay decays i) (limit i) *
          direction i ^ 2 := by
  filter_upwards [ae_curvature_of_tendsto steady continuous decays start] with triple window
    nonneg limit derivative strict symmetric tends direction
  obtain ⟨lower, upper⟩ := window nonneg limit derivative strict symmetric tends direction
  have eps_ne := steady.eps_pos.ne'
  have scales (i : ι) := scale_eq_of_rest steady.eps_pos
    (coordinateDecay_nonneg steady.decay_nonneg decays i)
    (decay_mul_eq_of_tendsto_tail steady continuous start nonneg tends i)
  have rooms (i : ι) : 1 - coordinateDecay hyper.decay decays i * |limit i| ≠ 0 := by
    linarith [(scales i).1]
  refine ⟨(neg_le_neg (Finset.sum_le_sum fun i _ => le_of_eq ?_)).trans lower, upper.trans
    (Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_right ?_ (sq_nonneg _))⟩
  · have room_ne := rooms i
    rw [(scales i).2, penaltyCurvature]
    field_simp
  have room_ne := rooms i
  have shrinks : hyper.rate * coordinateDecay hyper.decay decays i ≤ 2 := by
    have := mul_le_mul_of_nonneg_left (coordinateDecay_le steady.decay_nonneg decays i)
      steady.rate_pos.le
    linarith [steady.shrinks]
  refine (flipWeight_le steady shrinks _).trans (le_of_eq ?_)
  rw [(scales i).2, allowedCurvature]
  field_simp

/-- **Each second derivative of the loss at a rest point is at most its own allowed curvature.** -/
theorem ae_second_derivative_le (steady : SteadyHyper hyper) (continuous : Continuous field)
    (decays : ι → Bool) (start : ℕ) [DecidableEq ι] :
    ∀ᵐ triple : MomentSpace ι, (∀ i, 0 ≤ triple.2.2 i) →
      ∀ (limit : ι → ℝ) (derivative : (ι → ℝ) →L[ℝ] ι → ℝ),
      HasStrictFDerivAt field derivative limit →
      (∀ first second : ι → ℝ,
        ∑ i, derivative first i * second i = ∑ i, first i * derivative second i) →
      Tendsto (fun count => (adamTail hyper decays field start (stateOf triple) count).params) atTop
        (𝓝 limit) → ∀ i, derivative (Pi.single i 1) i ≤
          allowedCurvature hyper (coordinateDecay hyper.decay decays i) (limit i) := by
  filter_upwards [ae_window_of_tendsto steady continuous decays start] with triple window
    nonneg limit derivative strict symmetric tends i
  simpa [Pi.single_apply] using
    (window nonneg limit derivative strict symmetric tends (Pi.single i 1)).2

/-! The witnesses: the constants of the source on one coordinate with the gradient `x`; the state
zero, whose run stays at zero; and `ε = 1`, `decay = 1`, the weight `1/2`, the gradient `-1`. -/

example := decay_mul_eq_of_tendsto_tail (decays := fun _ : Unit => true) (field := fun _ => 0)
  (state := ⟨0, 0, 0⟩) (limit := 0) steadyHyper_source continuous_const 0 (fun _ => le_rfl) (by
    have zero (count : ℕ) : adamTail (Hyper.source 1) (fun _ : Unit => true) (fun _ => 0) 0
        ⟨0, 0, 0⟩ count = ⟨0, 0, 0⟩ := by
      induction count with
      | zero => rfl
      | succ count previous =>
        rw [adamTail, previous]
        simp only [partialAdamStep, adamStep]
        congr 1 <;> (funext index; simp)
    simp [zero]) ()

example := scale_eq_of_rest (eps := 1) (decay := 1) (slope := -1) (coordinate := 1 / 2) one_pos
  zero_le_one (by norm_num)

example := ae_window_of_tendsto (field := fun point : Fin 2 → ℝ => point) steadyHyper_source
  continuous_id (fun index => index = 0) 3

example := ae_second_derivative_le (field := fun point : Fin 2 → ℝ => point) steadyHyper_source
  continuous_id (fun index => index = 0) 3

end Transformer.Grokking.Protocol.AdamConvergence
