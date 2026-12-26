module

public import Transformer.TwoBases.SelfFound.DescentStop
public import Transformer.TwoBases.SelfFound.SpeedCertificate
public import Transformer.TwoBases.SelfFound.SpeedLateLeft
public import Transformer.TwoBases.SelfFound.TrainingRule

/-!
# All units of a layer cross, when they are trained equally long

Source: the question whether product units find the two bases of `a / b + c` by themselves, here how
many steps are needed, for the layers of `DescentLayer`.

`layer_late`: let the runs of all units on the exact residuals converge to single characters, as
`ae_layer_by_every_rate` proves for almost every start. Let now every unit take the same number
`step` of steps, with features that become exact faster than `1 / step`. Then every unit has a
crossing, a number of steps that does not grow with `step`, after which the error is below the error
without the unit by the amount that `EnoughSteps` asks for. And what the layer leaves of the labels
goes to zero faster than `1 / step`.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix Filter Topology
open scoped ComplexConjugate RealInnerProductSpace

variable {featureMass mass : ℝ} {width : ℕ}

variable {A B D I : Type*} [Fintype A] [Fintype B] [Fintype D] [Fintype I] [DecidableEq A]
  [DecidableEq I] {wave : I → B → ℂ} {part : I → Matrix A A ℂ} {features : D → A → ℂ}
  {other : ℕ → D → A → ℂ} {gap : ℕ → ℝ} {number : Fin width → ℕ}
  {start : Fin width → ProductUnit A B A}

/-- What is left before unit `i`, when all units take `step` steps. -/
noncomputable def leftAfter {A B C D : Type*} [Fintype A] [Fintype B] [Fintype C] [Fintype D]
    (other : ℕ → D → A → ℂ) (labels : D → B → C → ℂ) (number : Fin width → ℕ)
    (start : Fin width → ProductUnit A B C) (i : Fin (width + 1)) (step : ℕ) : D → B → C → ℂ :=
  leftOnData (other step) labels (descendFor number (fun _ => step) start) i

/-- The conclusion of `ae_layer_by_every_rate` on the runs of all units. -/
structure Settled (features : D → A → ℂ) (wave : I → B → ℂ) (labels : D → B → A → ℂ)
    (number : Fin width → ℕ) (start : Fin width → ProductUnit A B A) : Prop where
  /-- Every run converges to the unit of the layer. -/
  tends : ∀ j, Tendsto (runOnData features labels number start j) atTop
    (𝓝 (trainedOnData features labels (descendToTheEnd number start) j))
  /-- The unit has a single character of what the units before it leave. -/
  single : ∀ j, ∃ rest, IsParts rest ∧ leftOnData features labels (descendToTheEnd number start)
    j.castSucc = formData features wave rest ∧
      ∃ i, SingleWave wave rest i (trainedOnData features labels (descendToTheEnd number start) j)

/-- **All units of a layer cross**, and what the layer leaves goes to zero fast. -/
theorem layer_late (settled : Settled features wave (formData features wave part) number start)
    (parts : IsParts part) (waves : IsOrthogonal wave mass)
    (orthogonal : IsOrthogonal (fun i d => features d i) featureMass)
    (numbers : LayerNumbers featureMass mass) (dimensions : ∑ i, (part i).trace = width)
    (small : ∀ j, 64 * featureMass * (totalSize (start j) + 5) ^ 2 ≤ number j + 1)
    (features_near : ∀ᶠ step in atTop, featureSize (other step - features) ≤ gap step)
    (gap_small : Tendsto (fun step : ℕ => step * gap step) atTop (𝓝 0)) :
    (∃ crossing : Fin width → ℕ, ∀ᶠ step in atTop, ∀ j,
      dataError (other step) (leftAfter other (formData features wave part) number start j.castSucc
        step) (stoppedRun (other step) (formData features wave part) number (fun _ => step) start j
          (crossing j)) + 2 / 5 * (featureMass * mass) ≤
        dataError (other step) (leftAfter other (formData features wave part) number start
          j.castSucc step) 0) ∧
      Tendsto (fun step : ℕ => step * ‖tensorOf (leftAfter other (formData features wave part)
        number start (Fin.last width) step)‖) atTop (𝓝 0) := by
  set labels := formData features wave part with labels_eq
  set limit := descendToTheEnd (D := D) number start with limit_eq
  have table_eq {rest rest' : I → Matrix A A ℂ}
      (h : formData features wave rest = formData features wave rest') : rest = rest' := by
    rw [← normalized_partOf waves orthogonal rest, ← normalized_partOf waves orthogonal rest', h]
  have rate_pos (j : Fin width) : 0 < 1 / ((number j : ℝ) + 1) := by positivity
  have rate_small (j : Fin width) :
      64 * featureMass * (totalSize (start j) + 5) ^ 2 * (1 / ((number j : ℝ) + 1)) ≤ 1 := by
    rw [mul_one_div]
    exact div_le_one_of_le₀ (small j) (by positivity)
  have run_eq (j : Fin width) {now : I → Matrix A A ℂ}
      (form : formData features wave now = leftOnData features labels limit j.castSucc) :
      Tendsto (fun step => (dataDescend (1 / ((number j : ℝ) + 1)) features
        (formData features wave now))^[step] (start j)) atTop
          (𝓝 (trainedOnData features labels limit j)) := by
    rw [form]
    exact settled.tends j
  have single (j : Fin width) {now : I → Matrix A A ℂ}
      (form : formData features wave now = leftOnData features labels limit j.castSucc) :
      ∃ i, SingleWave wave now i (trainedOnData features labels limit j) := by
    obtain ⟨rest, -, own, found⟩ := settled.single j
    rwa [table_eq (form.trans own)]
  have all (i : Fin (width + 1)) : ∃ now rest error, IsParts now ∧
      formData features wave now = leftOnData features labels limit i ∧
        IsLate features wave now other (leftAfter other labels number start i) rest gap error ∧
          ∀ᶠ step in atTop, ∑ j, (rest step j).trace = width - (i : ℕ) := by
    induction i using Fin.induction with
    | zero =>
      refine ⟨part, fun _ => part, fun _ => 0, parts, rfl,
        ⟨features_near.mono fun step h => ⟨parts, h, ?_⟩, gap_small, by simp,
          tendsto_const_nhds⟩, Eventually.of_forall fun _ => by simpa using dimensions⟩
      change ‖tensorOf (labels - formData features wave part)‖ ≤ 0
      rw [← labels_eq, sub_self]
      exact norm_le_zero_iff.mpr rfl
    | succ j ih =>
      obtain ⟨now, rest, error, nowParts, form, late, count⟩ := ih
      obtain ⟨i, own⟩ := single j form
      obtain ⟨rest', error', late', count'⟩ := late.next waves orthogonal numbers (rate_pos j)
        (rate_small j) nowParts own (run_eq j form)
      refine ⟨takeOut now i (trainedOnData features labels limit j).1, rest', error',
        nowParts.takeOut own.within own.nonzero, ?_, late', ?_⟩
      · rw [leftOnData_succ, ← form, ← formData_sub_contribution waves orthogonal own,
          scaled_eq_self (critical_of_tendsto (rate_pos j).ne' (run_eq j form))
            (own.writes waves orthogonal)]
      · filter_upwards [count, count'] with step count count'
        rw [count', count, Fin.val_succ, Fin.val_castSucc]
        push_cast
        ring
  constructor
  · have each (j : Fin width) : ∃ crossing : ℕ, ∀ᶠ step in atTop,
        dataError (other step) (leftAfter other labels number start j.castSucc step)
          (stoppedRun (other step) labels number (fun _ => step) start j crossing) +
            2 / 5 * (featureMass * mass) ≤
          dataError (other step) (leftAfter other labels number start j.castSucc step) 0 := by
      obtain ⟨now, rest, error, nowParts, form, late, -⟩ := all j.castSucc
      obtain ⟨i, own⟩ := single j form
      exact late.crosses nowParts waves orthogonal (rate_pos j) own (run_eq j form)
    choose crossing good using each
    exact ⟨crossing, eventually_all.mpr good⟩
  · obtain ⟨now, rest, error, -, -, late, count⟩ := all (Fin.last width)
    refine squeeze_zero' (Eventually.of_forall fun step => by positivity) ?_ late.error_small
    filter_upwards [late.near, count] with step near count
    have empty : rest step = 0 :=
      near.1.eq_zero_of_sum_trace (by rw [count, Fin.val_last, sub_self])
    have zero : formData features wave (0 : I → Matrix A A ℂ) = 0 := by
      funext d b c
      simp [formData, formTable]
    have h := near.2.residual
    rw [empty, zero, sub_zero] at h
    exact mul_le_mul_of_nonneg_left h (Nat.cast_nonneg step)

end Transformer.TwoBases.SelfFound
