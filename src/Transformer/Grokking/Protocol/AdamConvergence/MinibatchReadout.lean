module

public import Transformer.Grokking.Protocol.ReadoutGradient
public import Transformer.Landscape.Neural.Residual

/-!
# The gradient of a sample's loss at a row of a normalized readout

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`: the logit of a class is
the product of the last state with the RMS-normalized row of the class, and the loss is the
cross-entropy. `MinibatchThreeStates` uses the derivative here for samples with a common
gradient, such as those at a limit of a minibatch run (`MinibatchSamples`).

Let a sample with the state `x` and the answer `t` not read the row `T` of the class `c` anywhere
but in the readout. The derivative of its loss along the entries of `T` is

    (probability of c - [c = t]) · J x,   J x = x / s - ⟨x, T⟩ T / (n s³),   s = √(ε + ‖T‖² / n),

(`hasDerivAt_readoutLoss`), and `J` is injective because `ε > 0`
(`eq_zero_of_readoutSlope_eq_zero`).
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Transformer.Landscape.Neural (crossEntropy meanSquare rmsNorm rmsNorm_radicand_pos tiedReadout)
open Transformer.Grokking.Geometry (probability)

variable {channel : Type*} [Fintype channel]

/-- The derivative of `⟨state, rmsNorm ε row⟩` in the entries of `row`. -/
noncomputable def readoutSlope (epsilon : ℝ) (state row : channel → ℝ) (entry : channel) : ℝ :=
  state entry / √(epsilon + meanSquare row) - (∑ other, state other * row other) * row entry /
    (Fintype.card channel * √(epsilon + meanSquare row) ^ 3)

/-- The slope is linear in the state. -/
lemma readoutSlope_combination (epsilon left right : ℝ) (first second row : channel → ℝ)
    (entry : channel) : readoutSlope epsilon (fun other =>
      left * first other + right * second other) row entry =
    left * readoutSlope epsilon first row entry +
        right * readoutSlope epsilon second row entry := by
  have pairing : ∑ other, (left * first other + right * second other) * row other =
      left * (∑ other, first other * row other) + right * ∑ other, second other * row other := by
    simp only [add_mul, Finset.sum_add_distrib, Finset.mul_sum, mul_assoc]
  rw [readoutSlope, pairing, readoutSlope, readoutSlope]
  ring

/-- **The slope determines the state**, because `ε > 0`. -/
theorem eq_zero_of_readoutSlope_eq_zero {epsilon : ℝ} (epsilon_pos : 0 < epsilon)
    {state row : channel → ℝ} (vanishes : ∀ entry, readoutSlope epsilon state row entry = 0)
    (entry : channel) : state entry = 0 := by
  have card_pos : (0 : ℝ) < Fintype.card channel :=
    Nat.cast_pos.2 (Fintype.card_pos_iff.2 ⟨entry⟩)
  have radicand := rmsNorm_radicand_pos epsilon_pos row
  have root_pos : 0 < √(epsilon + meanSquare row) := Real.sqrt_pos.2 radicand
  have square : √(epsilon + meanSquare row) ^ 2 = epsilon + meanSquare row :=
    Real.sq_sqrt radicand.le
  have size : ∑ other, row other ^ 2 = Fintype.card channel * meanSquare row := by
    rw [meanSquare, mul_div_cancel₀ _ card_pos.ne']
  simp only [readoutSlope] at vanishes
  generalize √(epsilon + meanSquare row) = root at *
  have scaled : ∀ entry, state entry * (Fintype.card channel * root ^ 2) =
      (∑ other, state other * row other) * row entry := fun entry => by
    have zero := vanishes entry
    rw [sub_eq_zero, div_eq_div_iff root_pos.ne' (by positivity)] at zero
    refine mul_right_cancel₀ root_pos.ne' ?_
    linarith
  have pairing : (∑ other, state other * row other) * (Fintype.card channel * epsilon) = 0 := by
    have summed : ∑ entry, state entry * (Fintype.card channel * root ^ 2) * row entry =
        ∑ entry, (∑ other, state other * row other) * row entry * row entry :=
      Finset.sum_congr rfl fun entry _ => by rw [scaled]
    have left : ∑ entry, state entry * (Fintype.card channel * root ^ 2) * row entry =
        (∑ other, state other * row other) * (Fintype.card channel * root ^ 2) := by
      rw [Finset.sum_mul]
      exact Finset.sum_congr rfl fun entry _ => by ring
    have right : ∑ entry, (∑ other, state other * row other) * row entry * row entry =
        (∑ other, state other * row other) * (Fintype.card channel * meanSquare row) := by
      rw [← size, Finset.mul_sum]
      exact Finset.sum_congr rfl fun entry _ => by ring
    rw [left, right, square] at summed
    linarith
  have zero := (mul_eq_zero.1 pairing).resolve_right (by positivity)
  have equation := scaled entry
  rw [zero, zero_mul] at equation
  exact (mul_eq_zero.1 equation).resolve_right (by positivity)

variable {category : Type*} [Fintype category] [DecidableEq category] [DecidableEq channel]

/-- **The derivative of the loss of a sample along an entry of the row of a class**, when the state
of the sample does not move: the probability of the class, less `1` at the answer, times the slope
of the logit. -/
theorem hasDerivAt_readoutLoss {epsilon : ℝ} (epsilon_pos : 0 < epsilon)
    (table : category → channel → ℝ) (state : channel → ℝ) (target name : category)
    (entry : channel) :
    HasDerivAt (fun value => crossEntropy (tiedReadout (fun other => rmsNorm epsilon
        (if other = name then Function.update (table name) entry value else table other)) state)
          target)
      ((probability (tiedReadout (fun other => rmsNorm epsilon (table other)) state) name -
        if name = target then 1 else 0) * readoutSlope epsilon state (table name) entry)
      (table name entry) := by
  let logit := fun value => ∑ other, state other *
    rmsNorm epsilon (Function.update (table name) entry value) other
  let logits := tiedReadout (fun other => rmsNorm epsilon (table other)) state
  have here : logit (table name entry) = logits name := by
    simp only [logit, logits, tiedReadout, Function.update_eq_self]
  have radicand := rmsNorm_radicand_pos epsilon_pos (table name)
  have moving : ∀ other, HasDerivAt (fun value => Function.update (table name) entry value other)
      (if other = entry then 1 else 0) (table name entry) := fun other => by
    rcases eq_or_ne other entry with rfl | different
    · simpa using hasDerivAt_id' (table name other)
    · simpa [different] using hasDerivAt_const (table name entry) (table name other)
  have square : HasDerivAt (fun value =>
      epsilon + meanSquare (Function.update (table name) entry value))
      (2 * table name entry / Fintype.card channel) (table name entry) := by
    refine (((HasDerivAt.fun_sum fun other (_ : other ∈ Finset.univ) =>
      (moving other).fun_pow 2).div_const _).const_add epsilon).congr_deriv ?_
    simp [Function.update_eq_self]
  have numerator : HasDerivAt (fun value =>
      ∑ other, state other * Function.update (table name) entry value other) (state entry)
      (table name entry) := by
    refine (HasDerivAt.fun_sum fun other (_ : other ∈ Finset.univ) =>
      (moving other).const_mul (state other)).congr_deriv ?_
    simp
  have quotient : HasDerivAt logit (readoutSlope epsilon state (table name) entry)
      (table name entry) := by
    have root_pos : 0 < √(epsilon + meanSquare (table name)) := Real.sqrt_pos.2 radicand
    have same : logit = fun value => (∑ other, state other *
        Function.update (table name) entry value other) /
          √(epsilon + meanSquare (Function.update (table name) entry value)) :=
    funext fun value => by
      simp only [logit, rmsNorm, Finset.sum_div, mul_div_assoc]
    rw [same]
    refine (numerator.fun_div (square.sqrt (by simpa using radicand.ne'))
      (by simpa using root_pos.ne')).congr_deriv ?_
    simp only [Function.update_eq_self, readoutSlope]
    field_simp
  have outer := hasDerivAt_crossEntropy_coordinate logits target name 1 (logits name)
  rw [← here] at outer
  refine ((outer.comp (table name entry) quotient).congr_of_eventuallyEq
    (Filter.Eventually.of_forall fun value => ?_)).congr_deriv (by rw [one_mul])
  refine congrArg (crossEntropy · target) (funext fun other => ?_)
  rcases eq_or_ne other name with rfl | different
  · rw [ite_eq_left rfl, mul_one, here, add_sub_cancel]
    simp only [tiedReadout, ite_true, logit]
  · rw [ite_eq_right different, add_zero]
    simp only [tiedReadout, different, ite_false, logits]

/-! The witnesses: two channels and three classes with the rows `(1, 0)`, `(0, 1)`, `(1, 1)`. -/

example (entry : Fin 2) := eq_zero_of_readoutSlope_eq_zero (epsilon := 1) one_pos (state := 0)
  (row := ![1, 0]) (fun entry => by simp [readoutSlope]) entry

example := hasDerivAt_readoutLoss (epsilon := 1) one_pos ![![1, 0], ![0, 1], ![(1 : ℝ), 1]] ![2, 3]
  0 1 (0 : Fin 2)

end Transformer.Grokking.Protocol.AdamConvergence
