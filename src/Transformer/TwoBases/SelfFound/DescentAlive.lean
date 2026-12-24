module

public import Transformer.TwoBases.SelfFound.DescentSaddle
public import Transformer.TwoBases.SelfFound.DynamicsRotation

/-!
# No function of a unit dies out in the training, on any table

Source: the question whether product units find the two bases of `a / b + c` by themselves, for the
rule `descend` of `TrainingDescent` on any table.

* `turnWeights` turns the three functions of a unit by one place. It keeps distances and the loss,
  so what is proved for the last function holds for all three.
* `FallingRun.functions_ne_zero`: let a run of gradient descent converge to a critical point that is
  no strict saddle, let the three squared sizes have different limits, and let every function read
  the table all along (`ReadsTable`). Then no function of the limit is zero. Only one could be, for
  the sizes are different. By `FallingRun.reads_of_fades` the other two would still read the table,
  and by `isStrictSaddle_of_reads` the limit would be a strict saddle.

`DescentTable` shows that almost every run reads the table all along.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter Topology MeasureTheory
open scoped ComplexConjugate
open Transformer.Landscape.SaddleAvoidance

variable {A B C : Type*}

/-- The places of the weights, turned by one function. -/
def turnPlace : A ⊕ B ⊕ C ≃ B ⊕ C ⊕ A where
  toFun := Sum.elim (fun a => .inr (.inr a)) (Sum.elim .inl fun c => .inr (.inl c))
  invFun := Sum.elim (fun b => .inr (.inl b)) (Sum.elim (fun c => .inr (.inr c)) .inl)
  left_inv place := by rcases place with a | b | c <;> rfl
  right_inv place := by rcases place with b | c | a <;> rfl

variable [Fintype A] [Fintype B] [Fintype C]

/-- The weights with the three functions turned by one place. -/
noncomputable def turnWeights : UnitWeights A B C ≃ₗᵢ[ℝ] UnitWeights B C A :=
  LinearIsometryEquiv.piLpCongrLeft 2 ℝ ℂ turnPlace

lemma unitOf_turnWeights (weights : UnitWeights A B C) :
    unitOf (turnWeights weights) = turnUnit (unitOf weights) := rfl

lemma tableLoss_turnWeights (table : A → B → C → ℂ) (weights : UnitWeights A B C) :
    tableLoss table weights = 0 + tableLoss (turnTable table) (turnWeights weights) := by
  rw [zero_add, tableLoss, tableLoss, unitOf_turnWeights, squaredError_turnUnit]

/-- Every function of the unit reads something of the table. -/
def ReadsTable (table : A → B → C → ℂ) (unit : ProductUnit A B C) : Prop :=
  readLeft table unit.1 ≠ 0 ∧ readLeft (turnTable table) unit.2.1 ≠ 0 ∧
    readLeft (turnTable (turnTable table)) unit.2.2 ≠ 0

lemma roleSize_turnWeights (weights : UnitWeights A B C) (role : Fin 3) :
    roleSize (unitOf (turnWeights weights)) role = roleSize (unitOf weights) (role + 1) := by
  rw [unitOf_turnWeights]
  match role with
  | 0 => rfl
  | 1 => rfl
  | 2 => rfl

/-- Turning keeps critical points, strict saddles and different sizes. -/
lemma turn_critical {table : A → B → C → ℂ} {limit : UnitWeights A B C}
    (critical : gradient (tableLoss table) limit = 0)
    (saddle : ¬ IsStrictSaddle (tableLoss table) limit)
    (different : Function.Injective (roleSize (unitOf limit))) :
    gradient (tableLoss (turnTable table)) (turnWeights limit) = 0 ∧
      ¬ IsStrictSaddle (tableLoss (turnTable table)) (turnWeights limit) ∧
        Function.Injective (roleSize (unitOf (turnWeights limit))) := by
  have smooth := (analyticOnNhd_tableLoss (turnTable table)).contDiff (n := 2)
  refine ⟨(gradient_rotation_eq_zero_iff (smooth.differentiable two_ne_zero)
    (tableLoss_turnWeights table) limit).mp critical,
    fun strict => saddle (isStrictSaddle_rotation smooth (tableLoss_turnWeights table) strict),
    fun role other same => ?_⟩
  rw [roleSize_turnWeights, roleSize_turnWeights] at same
  exact add_right_cancel (different same)

namespace FallingRun

variable {rate : ℝ} {table : A → B → C → ℂ} {run : ℕ → ProductUnit A B C}

lemma turn (falling : FallingRun rate table run) :
    FallingRun rate (turnTable table) fun round => turnUnit (run round) where
  step round := by
    rw [falling.step]
    exact (iterate_descend_turnUnit rate table (run round) 1).symm
  falls round := by
    have sizes : ∑ role, roleSize (unitGradient (turnTable table) (turnUnit (run round))) role =
        ∑ role, roleSize (unitGradient table (run round)) role := by
      rw [unitGradient_turnUnit, Fin.sum_univ_three, Fin.sum_univ_three]
      simp only [roleSize, turnUnit, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]
      ring
    rw [squaredError_turnUnit, squaredError_turnUnit, sizes]
    exact falling.falls round

/-- The last function of the limit is not zero. -/
lemma last_ne_zero (falling : FallingRun rate table run) (rate_pos : 0 < rate)
    {limit : UnitWeights A B C} (tends : Tendsto run atTop (𝓝 (unitOf limit)))
    (critical : gradient (tableLoss table) limit = 0)
    (saddle : ¬ IsStrictSaddle (tableLoss table) limit)
    (different : Function.Injective (roleSize (unitOf limit)))
    (reads : ∀ round, readLeft table (run round).1 ≠ 0) : (unitOf limit).2.2 ≠ 0 := by
  intro last
  have none : roleSize (unitOf limit) 2 = 0 := by simp [roleSize, last, size]
  have first : (unitOf limit).1 ≠ 0 := fun zero => absurd (different
    (show roleSize (unitOf limit) 0 = roleSize (unitOf limit) 2 by
      rw [none]; simp [roleSize, zero, size])) (by decide)
  have second : (unitOf limit).2.1 ≠ 0 := fun zero => absurd (different
    (show roleSize (unitOf limit) 1 = roleSize (unitOf limit) 2 by
      rw [none]; simp [roleSize, zero, size])) (by decide)
  exact saddle (isStrictSaddle_of_reads critical last
    (falling.reads_of_fades rate_pos tends first second last reads))

/-- **No function of a unit dies out.** -/
theorem functions_ne_zero (falling : FallingRun rate table run) (rate_pos : 0 < rate)
    {limit : UnitWeights A B C} (tends : Tendsto run atTop (𝓝 (unitOf limit)))
    (critical : gradient (tableLoss table) limit = 0)
    (saddle : ¬ IsStrictSaddle (tableLoss table) limit)
    (different : Function.Injective (roleSize (unitOf limit)))
    (reads : ∀ round, ReadsTable table (run round)) :
    (unitOf limit).1 ≠ 0 ∧ (unitOf limit).2.1 ≠ 0 ∧ (unitOf limit).2.2 ≠ 0 := by
  obtain ⟨criticalOnce, saddleOnce, differentOnce⟩ := turn_critical critical saddle different
  obtain ⟨criticalTwice, saddleTwice, differentTwice⟩ :=
    turn_critical criticalOnce saddleOnce differentOnce
  have tendsOnce : Tendsto (fun round => turnUnit (run round)) atTop
      (𝓝 (unitOf (turnWeights limit))) := (continuous_turnUnit.tendsto _).comp tends
  have tendsTwice : Tendsto (fun round => turnUnit (turnUnit (run round))) atTop
      (𝓝 (unitOf (turnWeights (turnWeights limit)))) :=
    (continuous_turnUnit.tendsto _).comp tendsOnce
  have one := falling.turn.last_ne_zero rate_pos tendsOnce criticalOnce saddleOnce differentOnce
    fun round => (reads round).2.1
  have two := falling.turn.turn.last_ne_zero rate_pos tendsTwice criticalTwice saddleTwice
    differentTwice fun round => (reads round).2.2
  exact ⟨one, two, falling.last_ne_zero rate_pos tends critical saddle different
    fun round => (reads round).1⟩

/-- A run that stands still at a unit that reproduces the table. -/
example := functions_ne_zero (rate := 1) (table := fun _ _ _ : Fin 1 => 1)
  (run := fun _ => (1, 2, fun _ => 1 / 2)) (limit := unitOf.symm (1, 2, fun _ => 1 / 2))
  ⟨fun _ => by
      norm_num [descend, pullLeft, pullRight, pullAnswer, size, Prod.ext_iff, funext_iff,
        Complex.conj_ofNat],
    fun _ => by norm_num [unitGradient, roleSize, pullLeft, pullRight, pullAnswer, size,
      Fin.sum_univ_three, Complex.conj_ofNat]⟩ one_pos (by simp)
  (critical_of_fits (by simp [squaredError])).1 (critical_of_fits (by simp [squaredError])).2
  (by norm_num [Function.Injective, Fin.forall_fin_succ, roleSize, size])
  fun _ => by simp [ReadsTable, readLeft, turnTable, funext_iff]

end FallingRun

end Transformer.TwoBases.SelfFound
