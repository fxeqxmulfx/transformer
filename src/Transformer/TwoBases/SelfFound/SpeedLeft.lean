module

public import Transformer.TwoBases.SelfFound.SpeedCertificate

/-!
# What a layer leaves whose units have all had enough steps

Source: the question whether product units find the two bases of `a / b + c` by themselves, here how
many steps are needed, for the layers of `DescentLayer` with `descendFor`.

`norm_leftOnData_le`: the labels are a table with as many dimensions as there are units, and the
features are near orthogonal ones. When every unit has had enough steps (`EnoughSteps`), the layer
leaves at most `growthOf reach ^ width` times what the features were wrong by, `reach ^ 3` times,
plus the small rest that the steps of one unit leave.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix
open scoped ComplexConjugate RealInnerProductSpace

variable {featureMass mass total gap : ℝ} {width : ℕ}

variable {A B D I : Type*} [Fintype A] [Fintype B] [Fintype D] [Fintype I] [DecidableEq A]
  [DecidableEq I] {wave : I → B → ℂ} {part : I → Matrix A A ℂ} {features other : D → A → ℂ}
  {number crossing stop : Fin width → ℕ} {start : Fin width → ProductUnit A B A}

/-- The number that the slack of a layer begins with: what the features are wrong by, and the rest
that the steps of one unit leave. -/
noncomputable def beginOf (gap reach : ℝ) : ℝ := gap * reach ^ 3 + 1 / growthOf reach ^ 196

/-- Before every unit the residual is near a table of the form of the labels. -/
lemma leftOnData_near
    (enough : EnoughSteps featureMass mass total other (formData features wave part) number crossing
      stop start) (parts : IsParts part) (waves : IsOrthogonal wave mass)
    (orthogonal : IsOrthogonal (fun i d => features d i) featureMass)
    (numbers : LayerNumbers featureMass mass) (total_nonneg : 0 ≤ total)
    (dimensions : ∑ i, (part i).trace = width) (gap_nonneg : 0 ≤ gap)
    (features_near : featureSize (other - features) ≤ gap)
    (small : growthOf (reachOf total 5) ^ width * beginOf gap (reachOf total 5) *
      reachOf total 5 ^ 3 ≤ 1) (j : Fin (width + 1)) :
    ∃ rest error, IsParts rest ∧ ∑ i, (rest i).trace = width - (j : ℕ) ∧ 0 ≤ error ∧
      IsNear features other (formData features wave rest)
        (leftOnData other (formData features wave part) (descendFor number stop start) j) gap
          error ∧
      slackOf gap error (reachOf total 5) + 1 / growthOf (reachOf total 5) ^ 196 ≤
        growthOf (reachOf total 5) ^ (j : ℕ) * beginOf gap (reachOf total 5) := by
  obtain ⟨large, -⟩ := growth_facts total_nonneg
  obtain ⟨-, positive, -⟩ := reach_facts total_nonneg
  have begin_nonneg : 0 ≤ beginOf gap (reachOf total 5) := by
    unfold beginOf
    positivity
  induction j using Fin.induction with
  | zero =>
    refine ⟨part, 0, parts, by simpa using dimensions, le_rfl, ⟨features_near, ?_⟩, ?_⟩
    · change ‖tensorOf (formData features wave part - formData features wave part)‖ ≤ 0
      rw [sub_self]
      exact norm_le_zero_iff.mpr rfl
    · rw [slackOf, beginOf, Fin.val_zero, pow_zero, one_mul, zero_add]
  | succ j ih =>
    obtain ⟨rest, error, restParts, count, error_nonneg, near, slack_le⟩ := ih
    have slight : IsSlight gap error (reachOf total 5) := by
      refine ⟨gap_nonneg, error_nonneg, le_trans ?_ small⟩
      refine mul_le_mul_of_nonneg_right ?_ (by positivity)
      have wider := mul_le_mul_of_nonneg_right (pow_le_pow_right₀ (by linarith)
        j.castSucc.is_le : growthOf (reachOf total 5) ^ (j.castSucc : ℕ) ≤ _) begin_nonneg
      have : 0 ≤ 1 / growthOf (reachOf total 5) ^ 196 := by positivity
      linarith
    obtain ⟨i, function, error', within, nonzero, error_nonneg', near', next⟩ :=
      enough.next restParts waves orthogonal numbers total_nonneg j near slight
    refine ⟨takeOut rest i function, error', restParts.takeOut within nonzero, ?_, error_nonneg',
      near', ?_⟩
    · rw [sum_trace_takeOut _ _ nonzero, count, Fin.val_succ, Fin.val_castSucc]
      push_cast
      ring
    · refine (next.trans (mul_le_mul_of_nonneg_left slack_le (by linarith))).trans_eq ?_
      rw [Fin.val_succ, Fin.val_castSucc]
      ring

/-- **A layer whose units have all had enough steps leaves almost nothing of the labels.** -/
theorem norm_leftOnData_le
    (enough : EnoughSteps featureMass mass total other (formData features wave part) number crossing
      stop start) (parts : IsParts part) (waves : IsOrthogonal wave mass)
    (orthogonal : IsOrthogonal (fun i d => features d i) featureMass)
    (numbers : LayerNumbers featureMass mass) (total_nonneg : 0 ≤ total)
    (dimensions : ∑ i, (part i).trace = width) (gap_nonneg : 0 ≤ gap)
    (features_near : featureSize (other - features) ≤ gap)
    (small : growthOf (reachOf total 5) ^ width * beginOf gap (reachOf total 5) *
      reachOf total 5 ^ 3 ≤ 1) :
    ‖tensorOf (leftOnData other (formData features wave part) (descendFor number stop start)
      (Fin.last width))‖ ≤ growthOf (reachOf total 5) ^ width * beginOf gap (reachOf total 5) := by
  obtain ⟨large, -⟩ := growth_facts total_nonneg
  obtain ⟨-, positive, -⟩ := reach_facts total_nonneg
  obtain ⟨rest, error, restParts, count, error_nonneg, near, slack_le⟩ :=
    leftOnData_near enough parts waves orthogonal numbers total_nonneg dimensions gap_nonneg
      features_near small (Fin.last width)
  have empty : rest = 0 := restParts.eq_zero_of_sum_trace (by rw [count, Fin.val_last, sub_self])
  have zero : formData features wave (0 : I → Matrix A A ℂ) = 0 := by
    funext d b c
    simp [formData, formTable]
  have h := near.residual
  rw [empty, zero, sub_zero] at h
  rw [Fin.val_last, slackOf] at slack_le
  have one : 0 ≤ gap * reachOf total 5 ^ 3 := by positivity
  have two : 0 ≤ 1 / growthOf (reachOf total 5) ^ 196 := by positivity
  linarith

end Transformer.TwoBases.SelfFound
