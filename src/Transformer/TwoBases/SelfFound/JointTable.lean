module

public import Transformer.TwoBases.SelfFound.JointRest
public import Transformer.TwoBases.SelfFound.JointPartner

/-!
# One wave and a table of the denominators

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`.

`tableNetwork` has one unit of the second layer, with one additive wave in `c` and in the answer,
and one unit of the first layer for each `b` in `living`. This unit answers to the denominator `b`
alone, so it is a line of a lookup table, and it gives the wave of `a / b`. All other units have no
weights. The six scales are free. No unit of the first layer has a Dirichlet character
(`IsOneWaveTable.no_character` in `JointOneWave`).

This file has its weights and their sizes. `JointTableScores` has its scores, `JointTableLoss` its
loss.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter Topology
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97

variable {k l : Type*} {living : Finset (ZMod 97)ˣ}

open scoped Classical in
/-- The weights of the network with one wave and a table of the denominators, with the scales
`first` for the three functions of each unit of the first layer and `second` for those of the unit
of the second. -/
noncomputable def tableWeight (wave : AddChar (ZMod 97) ℂ) (place : living ↪ k) (unit : l)
    (first second : Fin 3 → ℂ) :
    k × (ZMod 97 ⊕ (ZMod 97)ˣ ⊕ ZMod 97) ⊕ l × (ZMod 97 ⊕ ZMod 97 ⊕ ZMod 97) → ℂ
  | .inl (j, .inl a) => ∑ b, if place b = j then
      first 0 * (((√97 : ℝ) : ℂ)⁻¹ * wave (a / ((b : (ZMod 97)ˣ) : ZMod 97))) else 0
  | .inl (j, .inr (.inl b')) => ∑ b, if place b = j then
      if (b : (ZMod 97)ˣ) = b' then first 1 else 0 else 0
  | .inl (j, .inr (.inr channel)) => ∑ b, if place b = j then
      if channel = 0 then first 2 else 0 else 0
  | .inr (u, .inl channel) => if u = unit then if channel = 0 then second 0 else 0 else 0
  | .inr (u, .inr (.inl c)) => if u = unit then second 1 * (((√97 : ℝ) : ℂ)⁻¹ * wave c) else 0
  | .inr (u, .inr (.inr candidate)) =>
      if u = unit then second 2 * (((√97 : ℝ) : ℂ)⁻¹ * conj (wave candidate)) else 0

/-- The network with one wave and a table of the denominators in `living`. -/
noncomputable def tableNetwork (wave : AddChar (ZMod 97) ℂ) (place : living ↪ k) (unit : l)
    (first second : Fin 3 → ℂ) : AllWeights k l :=
  WithLp.toLp 2 (tableWeight wave place unit first second)

variable (wave : AddChar (ZMod 97) ℂ) (place : living ↪ k) (unit : l) (first second : Fin 3 → ℂ)

section Values

lemma numerators_table (b : living) (a : ZMod 97) :
    numerators (tableNetwork wave place unit first second) (place b) a =
      first 0 * (((√97 : ℝ) : ℂ)⁻¹ * wave (a / ((b : (ZMod 97)ˣ) : ZMod 97))) := by
  simp [numerators, tableNetwork, tableWeight]

lemma denominators_table (b : living) (b' : (ZMod 97)ˣ) :
    denominators (tableNetwork wave place unit first second) (place b) b' =
      if (b : (ZMod 97)ˣ) = b' then first 1 else 0 := by
  simp [denominators, tableNetwork, tableWeight]

lemma writes_table (b : living) (channel : ZMod 97) :
    writes (tableNetwork wave place unit first second) (place b) channel =
      if channel = 0 then first 2 else 0 := by
  simp [writes, tableNetwork, tableWeight]

lemma reads_table (channel : ZMod 97) :
    reads (tableNetwork wave place unit first second) unit channel =
      if channel = 0 then second 0 else 0 := by
  simp [reads, tableNetwork, tableWeight]

lemma summands_table (c : ZMod 97) : summands (tableNetwork wave place unit first second) unit c =
    second 1 * (((√97 : ℝ) : ℂ)⁻¹ * wave c) := by
  simp [summands, tableNetwork, tableWeight]

lemma outs_table (candidate : ZMod 97) :
    outs (tableNetwork wave place unit first second) unit candidate =
      second 2 * (((√97 : ℝ) : ℂ)⁻¹ * conj (wave candidate)) := by
  simp [outs, tableNetwork, tableWeight]

lemma first_table_eq_zero {j : k} (outside : j ∉ Set.range place) (index) :
    tableNetwork wave place unit first second (.inl (j, index)) = 0 := by
  have h (b : living) : place b ≠ j := fun same => outside ⟨b, same⟩
  rcases index with a | b | channel <;> simp [tableNetwork, tableWeight, h]

lemma second_table_eq_zero {u : l} (outside : u ≠ unit) (index) :
    tableNetwork wave place unit first second (.inr (u, index)) = 0 := by
  rcases index with a | b | channel <;> simp [tableNetwork, tableWeight, outside]

end Values

section Sizes

lemma size_unimodular (scale : ℂ) (function : ZMod 97 → ℂ) (unimodular : ∀ x, ‖function x‖ = 1) :
    size (fun x => scale * (((√97 : ℝ) : ℂ)⁻¹ * function x)) ^ 2 = ‖scale‖ ^ 2 := by
  rw [size_sq_mul, size_sq_mul, norm_sq_inv_sqrt (by norm_num), size_sq_eq_sum]
  simp [unimodular]

lemma size_single {A : Type*} [Fintype A] [DecidableEq A] (scale : ℂ) (point : A) :
    size (fun x => if x = point then scale else 0) ^ 2 = ‖scale‖ ^ 2 := by
  rw [size_sq_eq_sum]
  simp [apply_ite]

lemma size_numerators_table (b : living) :
    size (numerators (tableNetwork wave place unit first second) (place b)) ^ 2 =
      ‖first 0‖ ^ 2 := by
  rw [funext (numerators_table wave place unit first second b)]
  exact size_unimodular _ _ fun _ => AddChar.norm_apply _ _

lemma size_denominators_table (b : living) :
    size (denominators (tableNetwork wave place unit first second) (place b)) ^ 2 =
      ‖first 1‖ ^ 2 := by
  rw [funext (denominators_table wave place unit first second b)]
  simp only [eq_comm (a := (b : (ZMod 97)ˣ))]
  exact size_single _ _

lemma size_writes_table (b : living) :
    size (writes (tableNetwork wave place unit first second) (place b)) ^ 2 = ‖first 2‖ ^ 2 := by
  rw [funext (writes_table wave place unit first second b)]
  exact size_single _ _

lemma size_reads_table :
    size (reads (tableNetwork wave place unit first second) unit) ^ 2 = ‖second 0‖ ^ 2 := by
  rw [funext (reads_table wave place unit first second)]
  exact size_single _ _

lemma size_summands_table :
    size (summands (tableNetwork wave place unit first second) unit) ^ 2 = ‖second 1‖ ^ 2 := by
  rw [funext (summands_table wave place unit first second)]
  exact size_unimodular _ _ fun _ => AddChar.norm_apply _ _

lemma size_outs_table :
    size (outs (tableNetwork wave place unit first second) unit) ^ 2 = ‖second 2‖ ^ 2 := by
  rw [funext (outs_table wave place unit first second)]
  exact size_unimodular _ _ fun _ => by rw [RCLike.norm_conj, AddChar.norm_apply]

lemma firstSquares_table (b : living) :
    firstSquares (tableNetwork wave place unit first second) (place b) =
      ‖first 0‖ ^ 2 + ‖first 1‖ ^ 2 + ‖first 2‖ ^ 2 := by
  rw [firstSquares, size_numerators_table, size_denominators_table, size_writes_table]

lemma secondSquares_table :
    secondSquares (tableNetwork wave place unit first second) unit =
      ‖second 0‖ ^ 2 + ‖second 1‖ ^ 2 + ‖second 2‖ ^ 2 := by
  rw [secondSquares, size_reads_table, size_summands_table, size_outs_table]

end Sizes

end Transformer.TwoBases.SelfFound
