module

public import Transformer.TwoBases.SelfFound.JointTable

/-!
# The scores of one wave with a table of the denominators

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`.

* `strength`: the product of the six scales of `tableNetwork`.
* `jointScores_tableNetwork`: the scores of this network are one wave of `a / b + c - candidate`,
  times `strength` and `(√97)⁻¹ ^ 3`, for `b` in `living`, and `0` for all other denominators.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter Topology
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97

variable {k l : Type*} {living : Finset (ZMod 97)ˣ}

variable (wave : AddChar (ZMod 97) ℂ) (place : living ↪ k) (unit : l) (first second : Fin 3 → ℂ)

/-- The product of the six scales. -/
def strength (first second : Fin 3 → ℂ) : ℂ :=
  second 0 * first 2 * first 0 * first 1 * second 1 * second 2

lemma bond_table (b : living) :
    bond place unit (tableNetwork wave place unit first second) b = second 0 * first 2 := by
  simp [bond, reads_table, writes_table]

lemma livingRead_table (pair : Pair) :
    livingRead place unit (tableNetwork wave place unit first second) pair =
      if pair.2 ∈ living then second 0 * first 2 * first 0 * first 1 *
        (((√97 : ℝ) : ℂ)⁻¹ * wave (pair.1 / (pair.2 : ZMod 97))) else 0 := by
  simp only [livingRead, bond_table, numerators_table, denominators_table, mul_ite, mul_zero]
  split_ifs with h
  · rw [Fintype.sum_eq_single ⟨pair.2, h⟩ fun b hb =>
      ite_eq_right fun same => hb (Subtype.ext same)]
    simp only [ite_true]
    ring
  · exact sum_eq_zero fun b _ => ite_eq_right fun same : (b : (ZMod 97)ˣ) = pair.2 =>
      h (same ▸ b.2)

variable [Fintype k] [Fintype l]

lemma size_eq_zero_of_forall {A : Type*} [Fintype A] {function : A → ℂ} (h : ∀ x, function x = 0) :
    size function = 0 := by simp [size, h]

variable {place unit} in
lemma restSquares_eq_zero {weights : AllWeights k l}
    (firstIdle : ∀ j ∉ Set.range place, ∀ index, weights (.inl (j, index)) = 0)
    (secondIdle : ∀ u ≠ unit, ∀ index, weights (.inr (u, index)) = 0) :
    restSquares place unit weights = 0 := by
  classical
  rw [restSquares, sum_eq_zero, sum_eq_zero, add_zero]
  · intro u hu
    have h := secondIdle u (mem_filter.mp hu).2
    have h₁ := size_eq_zero_of_forall (function := reads _ u) fun x => h (.inl x)
    have h₂ := size_eq_zero_of_forall (function := summands _ u) fun x => h (.inr (.inl x))
    have h₃ := size_eq_zero_of_forall (function := outs _ u) fun x => h (.inr (.inr x))
    rw [secondSquares, h₁, h₂, h₃]
    norm_num
  · intro j hj
    have h := firstIdle j (mem_filter.mp hj).2
    have h₁ := size_eq_zero_of_forall (function := numerators _ j) fun x => h (.inl x)
    have h₂ := size_eq_zero_of_forall (function := denominators _ j) fun x => h (.inr (.inl x))
    have h₃ := size_eq_zero_of_forall (function := writes _ j) fun x => h (.inr (.inr x))
    rw [firstSquares, h₁, h₂, h₃]
    norm_num

lemma restSquares_table :
    restSquares place unit (tableNetwork wave place unit first second) = 0 :=
  restSquares_eq_zero (fun _ outside => first_table_eq_zero wave place unit first second outside)
    fun _ outside => second_table_eq_zero wave place unit first second outside

variable {place unit} in
/-- When only the chosen units have weights, the scores are what they compute. -/
lemma jointScores_eq_living {weights : AllWeights k l} (quiet : restSquares place unit weights = 0)
    (question : Question) (candidate : ZMod 97) :
    jointScores weights question candidate = livingRead place unit weights question.1 *
      summands weights unit question.2 * outs weights unit candidate := by
  have h := norm_jointScores_sub_le place unit
    (fun index => PiLp.norm_apply_le weights index) question candidate
  rw [quiet, Real.sqrt_zero, zero_pow three_ne_zero, mul_zero, mul_zero] at h
  exact sub_eq_zero.mp (norm_eq_zero.mp (le_antisymm h (norm_nonneg _)))

/-- **The scores**: one wave of the distance to the right answer, for the denominators in the table
only. -/
theorem jointScores_tableNetwork (question : Question) (candidate : ZMod 97) :
    jointScores (tableNetwork wave place unit first second) question candidate =
      if question.1.2 ∈ living then strength first second *
        (((√97 : ℝ) : ℂ)⁻¹ ^ 3 * wave (answer question - candidate)) else 0 := by
  rw [jointScores_eq_living (restSquares_table wave place unit first second), livingRead_table,
    summands_table, outs_table]
  split_ifs with h
  · rw [answer, strength, sub_eq_add_neg, AddChar.map_add_eq_mul, AddChar.map_add_eq_mul,
      AddChar.map_neg_eq_conj]
    ring
  · simp

end Transformer.TwoBases.SelfFound
