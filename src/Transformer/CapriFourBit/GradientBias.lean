module

public import Mathlib.MeasureTheory.Function.ConditionalExpectation.Basic
public import Mathlib.MeasureTheory.Integral.Bochner.ContinuousLinearMap
public import Mathlib.Tactic.Module

/-!
# From local conditional means to a full backward pass

Field Notes, *Capri Four-Bit Training*, “Where does the bias enter a deep
network?” Fix the weights, batch and forward pass. The state can contain
all live activation derivatives and the accumulated parameter derivatives,
with unused slots zeroed. Number the reverse operations from the loss.
Fixed forward data make the ideal backward rules linear in this state.
The two chains may start at different loss derivatives and use different
linear maps, including the effects of changed nonlinear activations.

The final three results concern the independent full-gradient correction.
They do not require ideal rounding probabilities in the quantized pass.
-/

@[expose] public section

namespace Transformer.CapriFourBit

open MeasureTheory

variable {State : Type*} [NormedAddCommGroup State] [NormedSpace ℝ State]

/-- Deterministic reverse accumulation, either on the saved forward values
or on the full-precision forward values. -/
noncomputable def reverseState (step : ℕ → State →L[ℝ] State) (initial : State) : ℕ → State
  | 0 => initial
  | index + 1 => step index (reverseState step initial index)

/-- Amplify the earlier error by the saved map's operator norm, then add the
change of this map on the reference trajectory. -/
noncomputable def biasBound (saved reference : ℕ → State →L[ℝ] State)
    (decodedStart referenceStart : State) : ℕ → ℝ
  | 0 => ‖decodedStart - referenceStart‖
  | index + 1 =>
      ‖saved index‖ * biasBound saved reference decodedStart referenceStart index +
        ‖(saved index - reference index) (reverseState reference referenceStart index)‖

/-- Field Notes, “Where does the bias enter a deep network?” A deterministic
bound for arbitrary depth, including drift of the initial loss derivative. -/
theorem reverseState_sub_le (saved reference : ℕ → State →L[ℝ] State)
    (decodedStart referenceStart : State) (depth : ℕ) :
    ‖reverseState saved decodedStart depth - reverseState reference referenceStart depth‖ ≤
      biasBound saved reference decodedStart referenceStart depth := by
  induction depth with
  | zero => exact le_rfl
  | succ index previous =>
    let decoded := reverseState saved decodedStart index
    let original := reverseState reference referenceStart index
    have difference : saved index decoded - reference index original =
        saved index (decoded - original) + (saved index - reference index) original := by
      rw [map_sub]
      change _ = _ + (saved index original - reference index original)
      abel
    rw [reverseState, reverseState, biasBound, difference]
    exact (norm_add_le _ _).trans (add_le_add ((ContinuousLinearMap.le_opNorm _ _).trans
      (mul_le_mul_of_nonneg_left previous (norm_nonneg _))) le_rfl)

section Expectations

variable {Sample : Type*} [events : MeasurableSpace Sample]
  {probability : Measure Sample} [IsProbabilityMeasure probability]
  [CompleteSpace State]

/-- Field Notes, “Where does the bias enter a deep network?” Conditional
means compose on a fixed forward pass. The incoming state can depend on
all previous backward draws. Each step can use its own conditioning data. -/
theorem mean_reverseState (saved : ℕ → State →L[ℝ] State)
    (trajectory : ℕ → Sample → State) (depth : ℕ)
    (finite : ∀ index ≤ depth, Integrable (trajectory index) probability)
    (conditional : ∀ index < depth, ∃ history : MeasurableSpace Sample, history ≤ events ∧
      probability[trajectory (index + 1) | history] =ᵐ[probability]
        fun sample => saved index (trajectory index sample)) :
    (∫ sample, trajectory depth sample ∂probability) =
      reverseState saved (∫ sample, trajectory 0 sample ∂probability) depth := by
  induction depth with
  | zero => rfl
  | succ index previous =>
    have commute := (saved index).integral_comp_comm (finite index (Nat.le_succ index))
    obtain ⟨history, included, step⟩ := conditional index (Nat.lt_succ_self index)
    rw [← integral_condExp included, integral_congr_ae step, commute, reverseState]
    rw [previous (fun earlier bound => finite earlier (by omega))
      (fun earlier bound => conditional earlier (Nat.lt_succ_of_lt bound))]

/-- Field Notes, “Where does the bias enter a deep network?” Project the
state onto all parameter slots. When the reference chain is ordinary
backpropagation the subtracted vector is the original batch gradient. -/
theorem mean_gradient_bias_le {Parameters : Type*}
    [NormedAddCommGroup Parameters] [NormedSpace ℝ Parameters] [CompleteSpace Parameters]
    (readout : State →L[ℝ] Parameters) (saved reference : ℕ → State →L[ℝ] State)
    (referenceStart : State) (trajectory : ℕ → Sample → State) (depth : ℕ)
    (finite : ∀ index ≤ depth, Integrable (trajectory index) probability)
    (conditional : ∀ index < depth, ∃ history : MeasurableSpace Sample, history ≤ events ∧
      probability[trajectory (index + 1) | history] =ᵐ[probability]
        fun sample => saved index (trajectory index sample)) :
    ‖(∫ sample, readout (trajectory depth sample) ∂probability) -
        readout (reverseState reference referenceStart depth)‖ ≤
      ‖readout‖ * biasBound saved reference (∫ sample, trajectory 0 sample ∂probability)
        referenceStart depth := by
  rw [readout.integral_comp_comm (finite depth le_rfl),
    mean_reverseState saved trajectory depth finite conditional, ← map_sub]
  exact (readout.le_opNorm _).trans (mul_le_mul_of_nonneg_left
    (reverseState_sub_le _ _ _ _ _) (norm_nonneg _))

/-- One nonzero constant trajectory satisfies both sets of hypotheses at
every depth. The reference starts at a different derivative. -/
example (probability : Measure Sample) [IsProbabilityMeasure probability] (depth : ℕ) :
    let identity := ContinuousLinearMap.id ℝ ℝ
    let trajectory := fun (_ : ℕ) (_ : Sample) => (4 : ℝ)
    ‖(∫ sample, identity (trajectory depth sample) ∂probability) -
        identity (reverseState (fun _ => identity) (9 / 2) depth)‖ ≤
      ‖identity‖ * biasBound (fun _ => identity) (fun _ => identity)
        (∫ sample, trajectory 0 sample ∂probability) (9 / 2) depth := by
  intro identity trajectory
  apply mean_gradient_bias_le
  · exact fun _ _ => integrable_const _
  · intro index _
    refine ⟨events, le_rfl, ?_⟩
    rw [show trajectory (index + 1) = (fun _ => 4) from rfl, condExp_const le_rfl]
    exact Filter.EventuallyEq.rfl

/-- Field Notes, “What can one extra bit fix?” Average the two branch
expectations with a fresh fair bit. Both branches use exactly the same
weights and batch. The reference can be the true gradient. -/
theorem replay_mean (quantized : Sample → State) (reference : State)
    (finite : Integrable quantized probability) :
    (1 / 2 : ℝ) • ((∫ sample, quantized sample ∂probability) +
      ∫ sample, (2 : ℝ) • reference - quantized sample ∂probability) = reference := by
  rw [integral_sub (integrable_const _) finite, integral_const, probReal_univ, one_smul]
  module

example (probability : Measure Sample) [IsProbabilityMeasure probability] :
    (1 / 2 : ℝ) • ((∫ _ : Sample, (4 : ℝ) ∂probability) +
      ∫ _ : Sample, (2 : ℝ) • (9 / 2 : ℝ) - 4 ∂probability) = 9 / 2 :=
  replay_mean _ _ (integrable_const _)

end Expectations

/-- Field Notes, “What can one extra bit fix?” The squared error around
the reference is identical on either branch, even when the mean changes. -/
theorem replay_squared_error (quantized reference : State) :
    ‖((2 : ℝ) • reference - quantized) - reference‖ ^ 2 = ‖quantized - reference‖ ^ 2 := by
  rw [show (2 : ℝ) • reference - quantized - reference = reference - quantized by module,
    norm_sub_rev]

/-- Field Notes, “What can one extra bit fix?” The computed reflection
can be inexact. Its residual contributes half its norm to the bound, in
addition to the error of the full-precision reference itself. -/
theorem replay_bias_le (quantized reference reflected target : State) :
    ‖(1 / 2 : ℝ) • (quantized + reflected) - target‖ ≤
      ‖reference - target‖ + ‖reflected - ((2 : ℝ) • reference - quantized)‖ / 2 := by
  have difference : (1 / 2 : ℝ) • (quantized + reflected) - target =
      (reference - target) +
        (1 / 2 : ℝ) • (reflected - ((2 : ℝ) • reference - quantized)) := by module
  rw [difference]
  refine (norm_add_le _ _).trans ?_
  rw [norm_smul, Real.norm_of_nonneg (by norm_num : (0 : ℝ) ≤ 1 / 2)]
  exact le_of_eq (by ring)

end Transformer.CapriFourBit
