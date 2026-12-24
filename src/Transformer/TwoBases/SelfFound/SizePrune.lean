module

public import Transformer.TwoBases.SelfFound.SizeUnits

/-!
# A layer of least weight decay has no half-dead units

Source: the question whether weight decay makes product units find their bases by themselves. A unit
with one function equal to zero writes nothing. Setting its other two functions to zero as well
leaves the table alone and takes their squares off the weight decay. So in a layer that no such
change makes cheaper, a unit is either zero in all three functions or in none.

* `prune` sets the units that write nothing to zero, `unitTable_prune` says that the table stays.
* `alive_or_zero`: when pruning saves nothing, each unit is wholly zero or nowhere zero.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

variable {A B C k : Type*} (left : k → A → ℂ) (right : k → B → ℂ) (out : k → C → ℂ)

/-- A unit that writes something: none of its three functions is zero. -/
def Alive (j : k) : Prop := left j ≠ 0 ∧ right j ≠ 0 ∧ out j ≠ 0

open Classical in
/-- One of the three functions of each unit, set to zero where the unit writes nothing. -/
noncomputable def prune {D : Type*} (function : k → D → ℂ) (j : k) : D → ℂ :=
  if Alive left right out j then function j else 0

variable [Fintype k]

/-- Pruning leaves the table alone. -/
lemma unitTable_prune : unitTable (prune left right out left) (prune left right out right)
    (prune left right out out) = unitTable left right out := by
  ext inputs answer
  simp only [unitTable, Matrix.of_apply]
  refine Finset.sum_congr rfl fun j _ => ?_
  by_cases h : Alive left right out j
  · simp [prune, h]
  · have hzero : left j = 0 ∨ right j = 0 ∨ out j = 0 := by
      by_contra! hne
      exact h hne
    simp only [prune, h, ite_false, Pi.zero_apply, zero_mul]
    rcases hzero with hzero | hzero | hzero <;> simp [hzero]

variable [Fintype A] [Fintype B] [Fintype C]

/-- What pruning takes off the weight decay. -/
lemma weightDecay_sub_prune : weightDecay left right out -
    weightDecay (prune left right out left) (prune left right out right)
      (prune left right out out) =
    ∑ j, open Classical in if Alive left right out j then 0 else
      size (left j) ^ 2 + size (right j) ^ 2 + size (out j) ^ 2 := by
  classical
  rw [weightDecay, weightDecay, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun j _ => ?_
  by_cases h : Alive left right out j <;> simp [prune, h, size]

/-- Pruning never adds weight decay. -/
lemma weightDecay_prune_le : weightDecay (prune left right out left) (prune left right out right)
    (prune left right out out) ≤ weightDecay left right out := by
  classical
  rw [← sub_nonneg, weightDecay_sub_prune]
  exact Finset.sum_nonneg fun j _ => by split_ifs <;> positivity

variable {left right out}

/-- **When pruning saves nothing, each unit is wholly zero or nowhere zero.** -/
theorem alive_or_zero (cheapest : weightDecay left right out ≤
    weightDecay (prune left right out left) (prune left right out right)
      (prune left right out out)) (j : k) :
    Alive left right out j ∨ (left j = 0 ∧ right j = 0 ∧ out j = 0) := by
  classical
  have hsum := weightDecay_sub_prune left right out
  have hterm : ∀ j, 0 ≤ if Alive left right out j then 0 else
      size (left j) ^ 2 + size (right j) ^ 2 + size (out j) ^ 2 := fun j => by
    split_ifs <;> positivity
  have hzero := (Finset.sum_eq_zero_iff_of_nonneg fun j _ => hterm j).mp
    (le_antisymm (hsum ▸ sub_nonpos.mpr cheapest) (Finset.sum_nonneg fun j _ => hterm j)) j
    (Finset.mem_univ j)
  by_cases h : Alive left right out j
  · exact .inl h
  · rw [ite_eq_right h] at hzero
    refine .inr ⟨?_, ?_, ?_⟩ <;>
    · by_contra hne
      have := pow_pos ((zero_le_size _).lt_of_ne (size_ne_zero.mpr hne).symm) 2
      nlinarith [sq_nonneg (size (left j)), sq_nonneg (size (right j)), sq_nonneg (size (out j))]

/-- One unit of three ones is alive, so pruning takes nothing off. -/
example := alive_or_zero (left := fun (_ : Fin 1) (_ : Unit) => 1) (right := fun _ (_ : Unit) => 1)
  (out := fun _ (_ : Unit) => 1) (by simp [prune, Alive, funext_iff, weightDecay]) 0

end Transformer.TwoBases.SelfFound
