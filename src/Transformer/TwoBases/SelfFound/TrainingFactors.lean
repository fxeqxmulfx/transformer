module

public import Mathlib.NumberTheory.Real.GoldenRatio
public import Transformer.TwoBases.SelfFound.TrainingRound

/-!
# The run of one unit in the coordinates of the characters

Source: the question whether product units find the two bases of `a / b + c` by themselves, for the
rule `alternation` of `TrainingDefs` on a table of `TrainingForm`.

Every character has a `standing` at the start of a unit: the size of its component in the function
of the first input, times its amount in the function of the second input to the power of the golden
ratio. The character with the highest standing will win (`TrainingLimit`). Here `iterate_alternate`
writes the unit after any number of rounds through the recurrence `growth`, and
`tendsto_normalized` prepares the limit.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix Filter Topology
open scoped ComplexConjugate

variable {A B I : Type*} [Fintype A] [Fintype B] [Fintype I] [DecidableEq I]
  {wave : I → B → ℂ} {part : I → Matrix A A ℂ} {mass gain : ℝ}

/-- How far ahead a character is at the start of a unit. -/
noncomputable def standing (wave : I → B → ℂ) (part : I → Matrix A A ℂ) (unit : ProductUnit A B A)
    (i : I) : ℝ :=
  size (part i *ᵥ unit.1) * ‖amount wave unit.2.1 i‖ ^ Real.goldenRatio

/-- In the diagonal table a unit that answers at one place is ahead at this place. -/
lemma ahead_diagonal {J : Type*} [Fintype J] [DecidableEq J] (leader : J) :
    diagonalPart leader *ᵥ (diagonalUnit leader).1 ≠ 0 ∧
      amount diagonalWave (diagonalUnit leader).2.1 leader ≠ 0 ∧
      ∀ i ≠ leader, standing diagonalWave diagonalPart (diagonalUnit leader) i <
        standing diagonalWave diagonalPart (diagonalUnit leader) leader := by
  have part_eq (i : J) : diagonalPart i *ᵥ (diagonalUnit leader).1 =
      if i = leader then (diagonalUnit leader).1 else 0 := by
    conv_lhs => rw [← (singleWave_diagonal leader).within, mulVec_mulVec, isParts_diagonal.product]
    split_ifs with h
    · rw [h, (singleWave_diagonal leader).within]
    · exact zero_mulVec _
  have nonzero := (singleWave_diagonal leader).nonzero
  have amount_ne : amount diagonalWave (diagonalUnit leader).2.1 leader ≠ 0 := by
    simp [amount, diagonalWave, diagonalUnit, Pi.single_apply]
  refine ⟨by rwa [part_eq, ite_eq_left rfl], amount_ne, fun i hi => ?_⟩
  have zero : size (0 : J → ℂ) = 0 := (size_eq_zero_iff _).mpr rfl
  simp only [standing, part_eq, ite_eq_right hi, ite_true, zero, zero_mul]
  exact mul_pos (size_pos nonzero) (Real.rpow_pos_of_pos (norm_pos_iff.mpr amount_ne) _)

/-- The factors of all characters after a number of rounds. -/
noncomputable def factors (wave : I → B → ℂ) (part : I → Matrix A A ℂ) (start : ProductUnit A B A)
    (round : ℕ) (i : I) : ℝ × ℝ :=
  growth (size (part i *ᵥ start.1)) ‖amount wave start.2.1 i‖ round

lemma growth_pos {first second : ℝ} (first_pos : 0 < first) (second_pos : 0 < second) (round : ℕ) :
    0 < (growth first second round).1 ∧ 0 < (growth first second round).2 := by
  induction round with
  | zero => simp [growth]
  | succ round ih =>
    have := ih.1
    have := ih.2
    simp only [growth]
    constructor <;> positivity

omit [Fintype I] [DecidableEq I] in
lemma factors_pos {start : ProductUnit A B A} {leader : I}
    (left_ne : part leader *ᵥ start.1 ≠ 0)
    (right_ne : amount wave start.2.1 leader ≠ 0) (time : ℕ) :
    0 < (factors wave part start time leader).1 ∧ 0 < (factors wave part start time leader).2 :=
  growth_pos (size_pos left_ne) (norm_pos_iff.mpr right_ne) time

/-- **The run is the recurrence `growth` in every character apart.** -/
lemma iterate_alternate (parts : IsParts part) (waves : IsOrthogonal wave mass)
    (gain_pos : 0 < gain) {start : ProductUnit A B A} {leader : I}
    (left_ne : part leader *ᵥ start.1 ≠ 0) (right_ne : amount wave start.2.1 leader ≠ 0)
    (round : ℕ) :
    let run := fun time => (alternate ((gain : ℂ) • formTable wave part))^[time] start
    let next := nextUnit wave (fun i => part i *ᵥ start.1) (amount wave start.2.1)
      (factors wave part start round)
    run (round + 1) = (normalized next.1, normalized next.2.1, normalized next.2.2) ∧
      next.1 ≠ 0 ∧ next.2.1 ≠ 0 ∧ next.2.2 ≠ 0 := by
  intro run next
  have directions := parts.mulVec_component start.1
  have pos := factors_pos left_ne right_ne
  have all (time : ℕ) : HasFactors wave part (fun i => part i *ᵥ start.1) (amount wave start.2.1)
      (factors wave part start time) (run time) := by
    induction time with
    | zero => exact ⟨⟨1, one_pos, by simp [factors, growth, run]⟩,
        ⟨1, one_pos, by simp [factors, growth, run]⟩⟩
    | succ time ih =>
      have h := (alternate_eq parts waves gain_pos directions ih left_ne right_ne (pos time).1.ne'
        (pos time).2.ne').2.1
      rwa [← Function.iterate_succ_apply' (alternate _)] at h
  have h := alternate_eq parts waves gain_pos directions (all round) left_ne right_ne
    (pos round).1.ne' (pos round).2.ne'
  exact ⟨(Function.iterate_succ_apply' _ _ _).trans h.1, h.2.2⟩

/-- Five rounds on a unit of the diagonal table that answers at one place. -/
example := iterate_alternate isParts_diagonal isOrthogonal_diagonal one_pos
  (ahead_diagonal (0 : Fin 2)).1 (ahead_diagonal (0 : Fin 2)).2.1 5

omit [Fintype B] [Fintype I] [DecidableEq I] in
lemma continuous_size : Continuous (size : (A → ℂ) → ℝ) := by
  unfold size
  fun_prop

omit [Fintype B] [Fintype I] [DecidableEq I] in
lemma continuousAt_normalized {function : A → ℂ} (nonzero : function ≠ 0) :
    ContinuousAt normalized function := by
  have h : ((size function : ℝ) : ℂ) ≠ 0 := Complex.ofReal_ne_zero.mpr (size_pos nonzero).ne'
  exact ((Complex.continuous_ofReal.comp continuous_size).continuousAt.inv₀ h).smul continuousAt_id

omit [Fintype B] [Fintype I] [DecidableEq I] in
lemma tendsto_normalized {function relative : ℕ → A → ℂ} {scale : ℕ → ℝ} {limit : A → ℂ}
    (scale_pos : ∀ time, 0 < scale time)
    (scales : ∀ time, function time = (scale time : ℂ) • relative time)
    (relative_tendsto : Tendsto relative atTop (𝓝 limit)) (limit_ne : limit ≠ 0) :
    Tendsto (fun time => normalized (function time)) atTop (𝓝 (normalized limit)) := by
  refine ((continuousAt_normalized limit_ne).tendsto.comp relative_tendsto).congr fun time => ?_
  rw [Function.comp_apply, scales, normalized_smul (scale_pos time)]

omit [Fintype B] [Fintype I] [DecidableEq I] in
lemma normalized_ne_zero {function : A → ℂ} (nonzero : function ≠ 0) : normalized function ≠ 0 :=
  smul_ne_zero (inv_ne_zero (Complex.ofReal_ne_zero.mpr (size_pos nonzero).ne')) nonzero

end Transformer.TwoBases.SelfFound
