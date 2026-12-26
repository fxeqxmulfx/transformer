module

public import Transformer.TwoBases.SelfFound.SpeedDrift
public import Transformer.TwoBases.SelfFound.SpeedEnd
public import Transformer.TwoBases.SelfFound.SpeedStage

/-!
# One unit that is trained as long as the units before it

Source: the question whether product units find the two bases of `a / b + c` by themselves, here how
many steps are needed. All units of a layer take the same number `step` of steps, and `step` grows.
Then the residual that a unit gets changes with `step`.

`IsLate` says what is needed of such residuals: they converge, and `step` times their distance from
a table of characters goes to zero. The factor `step` is there because the unit moves in every step
a little for as long as its residual is wrong. This file is about the unit whose residuals are
late.

* `IsLate.exists_small`: for every bound there is one number of steps after which the unit misses
  less than that, for all large `step`.
* `IsLate.crosses`: so the error is far enough below the error without the unit after a number of
  steps that does not depend on `step`.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix Filter Topology
open scoped ComplexConjugate RealInnerProductSpace

variable {featureMass mass : ℝ}

variable {A B D I : Type*} [Fintype A] [Fintype B] [Fintype D] [Fintype I] [DecidableEq A]
  [DecidableEq I] {wave : I → B → ℂ} {part : I → Matrix A A ℂ} {features : D → A → ℂ}
  {other : ℕ → D → A → ℂ} {residual : ℕ → D → B → A → ℂ} {rest : ℕ → I → Matrix A A ℂ}
  {gap error : ℕ → ℝ} {number : ℕ} {start limit : ProductUnit A B A}

/-- **Residuals that come from longer and longer training**: `residual step` and the features
`other step` belong to `step` steps of all units before. -/
structure IsLate (features : D → A → ℂ) (wave : I → B → ℂ) (part : I → Matrix A A ℂ)
    (other : ℕ → D → A → ℂ) (residual : ℕ → D → B → A → ℂ) (rest : ℕ → I → Matrix A A ℂ)
    (gap error : ℕ → ℝ) : Prop where
  /-- They are near tables of the form of the labels. -/
  near : ∀ᶠ step in atTop, IsParts (rest step) ∧
    IsNear features (other step) (formData features wave (rest step)) (residual step) (gap step)
      (error step)
  /-- The features are, even after a multiplication with `step`. -/
  gap_small : Tendsto (fun step : ℕ => step * gap step) atTop (𝓝 0)
  /-- And so are the residuals. -/
  error_small : Tendsto (fun step : ℕ => step * error step) atTop (𝓝 0)
  /-- The residuals converge. -/
  tends : Tendsto residual atTop (𝓝 (formData features wave part))

namespace IsLate

variable (late : IsLate features wave part other residual rest gap error)

include late

omit [DecidableEq A] in
lemma gap_nonneg : ∀ᶠ step in atTop, 0 ≤ gap step :=
  late.near.mono fun _ h => (featureSize_nonneg _).trans h.2.features

omit [DecidableEq A] in
lemma error_nonneg : ∀ᶠ step in atTop, 0 ≤ error step :=
  late.near.mono fun _ h => (norm_nonneg _).trans h.2.residual

omit [DecidableEq A] in
lemma tends_features : Tendsto other atTop (𝓝 features) :=
  tendsto_of_featureSize (tendsto_of_mul late.gap_nonneg late.gap_small)
    (late.near.mono fun _ h => h.2.features)

omit [DecidableEq A] in
lemma tends_rest : Tendsto (fun step => formData features wave (rest step)) atTop
    (𝓝 (formData features wave part)) :=
  tendsto_of_norm_tensorOf late.tends (tendsto_of_mul late.error_nonneg late.error_small)
    (late.near.mono fun _ h => h.2.residual)

omit [DecidableEq A] in
/-- After a fixed number of steps the unit is where it would be for the limits. -/
lemma tends_run (rate : ℝ) (start : ProductUnit A B A) (few : ℕ) :
    Tendsto (fun step => (dataDescend rate (other step) (residual step))^[few] start) atTop
      (𝓝 ((dataDescend rate features (formData features wave part))^[few] start)) :=
  tendsto_run late.tends_features late.tends rate start few

variable (parts : IsParts part) (waves : IsOrthogonal wave mass)
  (orthogonal : IsOrthogonal (fun i d => features d i) featureMass) {rate : ℝ}
  (rate_pos : 0 < rate) {i : I} (single : SingleWave wave part i limit)
  (tends : Tendsto (fun step => (dataDescend rate features (formData features wave part))^[step]
    start) atTop (𝓝 limit))

include parts waves orthogonal rate_pos single tends

omit late in
/-- What the limit of the runs has won. -/
lemma errorGain_limit :
    errorGain features (formData features wave part) limit = -(featureMass * mass / 2) := by
  have zero := missing_eq_zero waves orthogonal parts single
    (critical_of_tendsto rate_pos.ne' tends)
  have h := missing_eq_error (wave := wave) (part := part) (mass := mass) orthogonal limit
  rw [zero, mul_zero] at h
  linarith

/-- **After one number of steps less than any given bound is missing**, however long the units
before were trained, and the run for the limits has come near its end. -/
lemma exists_small {bound : ℝ} (bound_pos : 0 < bound) {close : Set (ProductUnit A B A)}
    (close_mem : close ∈ 𝓝 limit) : ∃ few : ℕ,
      (dataDescend rate features (formData features wave part))^[few] start ∈ close ∧
      ∀ᶠ step in atTop, featureMass * missing wave (rest step) mass
        ((dataDescend rate (other step) (residual step))^[few] start) < bound ∧
        errorGain (other step) (residual step)
          ((dataDescend rate (other step) (residual step))^[few] start) <
            -(featureMass * mass / 2) + bound := by
  have goal := errorGain_limit parts waves orthogonal rate_pos single tends
  have along : Tendsto (fun few => errorGain features (formData features wave part)
      ((dataDescend rate features (formData features wave part))^[few] start)) atTop
        (𝓝 (-(featureMass * mass / 2))) := by
    rw [← goal]
    exact tendsto_errorGain tendsto_const_nhds tendsto_const_nhds tends
  obtain ⟨few, less, inside⟩ := ((along.eventually_lt_const
    (show -(featureMass * mass / 2) < -(featureMass * mass / 2) + bound by linarith)).and
      (tends.eventually_mem close_mem)).exists
  refine ⟨few, inside, ?_⟩
  have run := late.tends_run rate start few
  have own := (tendsto_errorGain tendsto_const_nhds late.tends_rest run).eventually_lt_const less
  have actual := (tendsto_errorGain late.tends_features late.tends run).eventually_lt_const less
  filter_upwards [own, actual] with step own actual
  refine ⟨?_, actual⟩
  rw [missing_eq_error (mass := mass) orthogonal]
  linarith

/-- **The unit crosses after a number of steps that does not grow** with the length of the training.
-/
lemma crosses : ∃ crossing : ℕ, ∀ᶠ step in atTop,
    dataError (other step) (residual step)
      ((dataDescend rate (other step) (residual step))^[crossing] start) +
        2 / 5 * (featureMass * mass) ≤ dataError (other step) (residual step) 0 := by
  have product := mul_pos orthogonal.mass_pos waves.mass_pos
  obtain ⟨crossing, -, all⟩ := late.exists_small parts waves orthogonal rate_pos single tends
    (bound := featureMass * mass / 10) (by positivity) univ_mem
  refine ⟨crossing, all.mono fun step h => ?_⟩
  have := h.2
  rw [errorGain] at this
  linarith

end IsLate

end Transformer.TwoBases.SelfFound
