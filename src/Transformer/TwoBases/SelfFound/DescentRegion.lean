module

public import Transformer.TwoBases.SelfFound.DescentSizes
public import Transformer.TwoBases.SelfFound.DynamicsDescent

/-!
# A run of gradient descent on one unit stays bounded, on any table

Source: the question whether product units find the two bases of `a / b + c` by themselves, for the
rule `descend` of `TrainingDescent` on any table. `DynamicsDrift` and `DynamicsDescent` have the
same for the labels of one group.

No weight decay is used. The loss bounds the product of the three squared sizes, and the training
hardly moves their differences. Three numbers with a bounded product and bounded differences are
bounded (`isCompact_evenRegion`). A step moves a difference by at most twice the rate times the fall
of the loss, and the loss can fall only by a bounded amount in all (`run_stays_even`).
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open scoped ComplexConjugate
open Transformer.Landscape.SaddleAvoidance

variable {A B C : Type*} [Fintype A] [Fintype B] [Fintype C]

/-- The weights whose loss is at most `level` and whose squared sizes are at most `width` apart. -/
def evenRegion (table : A → B → C → ℂ) (level width : ℝ) : Set (UnitWeights A B C) :=
  {weights | tableLoss table weights ≤ level ∧ ∀ role other,
    |roleSize (unitOf weights) role - roleSize (unitOf weights) other| ≤ width}

/-- The loss bounds the product of the three squared sizes. -/
lemma sizes_le_squaredError (table : A → B → C → ℂ) (unit : ProductUnit A B C) :
    size unit.1 ^ 2 * size unit.2.1 ^ 2 * size unit.2.2 ^ 2 ≤
      4 * squaredError table unit + 4 * squaredError table 0 := by
  have none := squaredError_eq (0 : A → B → C → ℂ) unit
  have empty : squaredError (0 : A → B → C → ℂ) 0 = 0 := by simp [squaredError]
  have silent : correlation (0 : A → B → C → ℂ) unit = 0 := by simp [correlation]
  have bound : squaredError (0 : A → B → C → ℂ) unit ≤
      2 * squaredError table unit + 2 * squaredError table 0 := by
    simp only [squaredError, mul_sum, ← sum_add_distrib]
    refine sum_le_sum fun a _ => sum_le_sum fun b _ => sum_le_sum fun c _ => ?_
    have triangle := norm_add_le (unit.1 a * unit.2.1 b * unit.2.2 c - table a b c) (table a b c)
    simp only [sub_add_cancel, Pi.zero_apply, sub_zero, zero_mul, Prod.fst_zero, Prod.snd_zero,
      zero_sub, norm_neg] at triangle ⊢
    nlinarith [sq_nonneg (‖unit.1 a * unit.2.1 b * unit.2.2 c - table a b c‖ - ‖table a b c‖),
      norm_nonneg (unit.1 a * unit.2.1 b * unit.2.2 c), norm_nonneg (table a b c),
      norm_nonneg (unit.1 a * unit.2.1 b * unit.2.2 c - table a b c)]
  linarith

/-- **Weights with a bounded loss and bounded differences of the sizes form a compact set.** -/
theorem isCompact_evenRegion (table : A → B → C → ℂ) (level width : ℝ) :
    IsCompact (evenRegion table level width) := by
  have closed : IsClosed (evenRegion table level width) := by
    have loss : IsClosed {weights : UnitWeights A B C | tableLoss table weights ≤ level} :=
      isClosed_le ((analyticOnNhd_tableLoss table).contDiff (n := 1)).continuous continuous_const
    have sizes : IsClosed (⋂ role, ⋂ other, {weights : UnitWeights A B C |
        |roleSize (unitOf weights) role - roleSize (unitOf weights) other| ≤ width}) :=
      isClosed_iInter fun role => isClosed_iInter fun other => isClosed_le
        (((continuous_roleSize role).comp unitOf.continuous).sub
          ((continuous_roleSize other).comp unitOf.continuous)).abs continuous_const
    convert loss.inter sizes using 1
    ext weights
    simp [evenRegion]
  refine Metric.isCompact_of_isClosed_isBounded closed ?_
  rw [isBounded_iff_forall_norm_le]
  refine ⟨3 * (|width| + (4 * |level| + 4 * squaredError table 0) + 1) + 1,
    fun weights inside => ?_⟩
  set bound := 4 * |level| + 4 * squaredError table 0 with hbound
  have bound_nonneg : 0 ≤ bound := by
    have := squaredError_nonneg table 0
    positivity
  have product := sizes_le_squaredError table (unitOf weights)
  have low : squaredError table (unitOf weights) ≤ |level| := inside.1.trans (le_abs_self level)
  have small (role : Fin 3) : roleSize (unitOf weights) role ≤ |width| + bound + 1 := by
    by_contra large
    push Not at large
    have all (other : Fin 3) : bound + 1 < roleSize (unitOf weights) other := by
      have h := (le_abs_self _).trans ((inside.2 role other).trans (le_abs_self width))
      linarith
    have first := all 0
    have second := all 1
    have third := all 2
    simp only [roleSize, Matrix.cons_val_zero, Matrix.cons_val_one,
      Matrix.cons_val] at first second third
    have two : bound + 1 ≤ size (unitOf weights).1 ^ 2 * size (unitOf weights).2.1 ^ 2 := by
      nlinarith
    nlinarith
  have total := norm_sq_eq_roleSize weights
  rw [Fin.sum_univ_three] at total
  have first := small 0
  have second := small 1
  have third := small 2
  nlinarith [norm_nonneg weights, abs_nonneg width]

/-- **A run from a ball stays in a compact region**: the loss falls at every step, and what the
differences of the sizes move is paid for by the loss, upwards and downwards. -/
lemma run_stays_even {table : A → B → C → ℂ} {level width rate : ℝ} (rate_pos : 0 < rate)
    (rate_level : rate * (2 * level) ≤ 1)
    (lowers : ∀ weights ∈ evenRegion table level (width + 1),
      tableLoss table (gradientStep (tableLoss table) rate weights) ≤
        tableLoss table weights - rate / 2 * ‖gradient (tableLoss table) weights‖ ^ 2)
    {start : UnitWeights A B C} (low : tableLoss table start ≤ level)
    (even : ∀ role other, |roleSize (unitOf start) role - roleSize (unitOf start) other| ≤ width)
    (step : ℕ) :
    let now := (gradientStep (tableLoss table) rate)^[step] start
    now ∈ evenRegion table level (width + 1) ∧
      tableLoss table now ≤ tableLoss table start ∧ ∀ role other,
        |roleSize (unitOf now) role - roleSize (unitOf now) other| +
            2 * rate * tableLoss table now ≤
          |roleSize (unitOf start) role - roleSize (unitOf start) other| +
            2 * rate * tableLoss table start ∧
        |roleSize (unitOf start) role - roleSize (unitOf start) other| -
            2 * rate * tableLoss table start ≤
          |roleSize (unitOf now) role - roleSize (unitOf now) other| -
            2 * rate * tableLoss table now := by
  have region (weights : UnitWeights A B C)
      (lower : tableLoss table weights ≤ tableLoss table start)
      (near : ∀ role other, |roleSize (unitOf weights) role - roleSize (unitOf weights) other| +
        2 * rate * tableLoss table weights ≤
          |roleSize (unitOf start) role - roleSize (unitOf start) other| +
            2 * rate * tableLoss table start) :
      weights ∈ evenRegion table level (width + 1) := by
    refine ⟨lower.trans low, fun role other => ?_⟩
    have nonneg : 0 ≤ tableLoss table weights := squaredError_nonneg _ _
    have h := near role other
    have start_even := even role other
    nlinarith [mul_le_mul_of_nonneg_left low rate_pos.le, mul_nonneg rate_pos.le nonneg]
  induction step with
  | zero => exact ⟨region start le_rfl fun _ _ => le_rfl, le_rfl, fun _ _ => ⟨le_rfl, le_rfl⟩⟩
  | succ step ih =>
    obtain ⟨inside, lower, near⟩ := ih
    rw [Function.iterate_succ_apply']
    set weights := (gradientStep (tableLoss table) rate)^[step] start
    have falls := lowers weights inside
    have lower' : tableLoss table (gradientStep (tableLoss table) rate weights) ≤
        tableLoss table start := by
      nlinarith [mul_nonneg rate_pos.le (sq_nonneg ‖gradient (tableLoss table) weights‖)]
    have moves (role other : Fin 3) := abs_sub_roleSize_descend rate table weights role other
    simp only [← unitOf_gradientStep] at moves
    have up (role other : Fin 3) := abs_sub_step (factor := 1) rate_pos (by simp)
      (by simpa only [one_mul] using moves role other) falls
    refine ⟨region _ lower' fun role other => (up role other).trans (near role other).1, lower',
      fun role other => ⟨(up role other).trans (near role other).1,
        (near role other).2.trans ?_⟩⟩
    have h := abs_sub_step (factor := 1) (lossBefore := tableLoss table weights) rate_pos
      (by simp) (by rw [one_mul, abs_sub_comm]; exact moves role other) falls
    linarith

end Transformer.TwoBases.SelfFound
