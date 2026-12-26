module

public import Transformer.TwoBases.SelfFound.EndsLines
public import Transformer.TwoBases.SelfFound.EndsRest

/-!
# The network whose first layer serves several waves

Source: the question below which loss a run on `a / b + c` modulo 97 must end with Dirichlet
characters (`EndsMain`), for the training of all units at once in `TrainingJoint`.

* `sharedNetwork`: for each of several additive waves one unit of the second layer, and for each of
  `96` lines of the denominator (`SharedLines`) one unit of the first layer, which serves all of
  these waves.
* `layerRead_shared`, `heightAt_shared`: what the units of the second layer read and have.
* `sharedRest_network`: with matching scales the network is at rest in the sense of `SharedRest`.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97

variable {k l : Type*} {waves : Finset (ZMod 97)ˣ} (place : (ZMod 97)ˣ ↪ k) (reader : waves ↪ l)
  (line turn : (ZMod 97)ˣ → (ZMod 97)ˣ → ℂ) (first second : ℝ)

/-- What a unit of the first layer writes: into the channel of each wave the constant by which this
wave turns its line. -/
noncomputable def turnWrite (waves : Finset (ZMod 97)ˣ) (turn : (ZMod 97)ˣ → (ZMod 97)ˣ → ℂ)
    (i : (ZMod 97)ˣ) (channel : ZMod 97) : ℂ :=
  ∑ r : waves, if ((r : (ZMod 97)ˣ) : ZMod 97) = channel then conj (turn i r) else 0

open scoped Classical in
/-- **Several waves and one first layer for all of them.** Each function of a unit of the first
layer has the size `first`, and each function of a unit of the second the size `second`. -/
noncomputable def sharedNetwork : AllWeights k l := WithLp.toLp 2 fun
  | .inl (j, .inl a) =>
      ∑ i, if place i = j then (first : ℂ) * partner ZMod.stdAddChar (line i) a else 0
  | .inl (j, .inr (.inl b)) => ∑ i, if place i = j then (first : ℂ) * line i b else 0
  | .inl (j, .inr (.inr channel)) => ∑ i, if place i = j then
      (first : ℂ) * (((√waves.card : ℝ) : ℂ)⁻¹ * turnWrite waves turn i channel) else 0
  | .inr (u, .inl channel) => ∑ r, if reader r = u then
      (if ((r : (ZMod 97)ˣ) : ZMod 97) = channel then (second : ℂ) else 0) else 0
  | .inr (u, .inr (.inl c)) => ∑ r : waves, if reader r = u then
      (second : ℂ) * (((√97 : ℝ) : ℂ)⁻¹ * waveAt r c) else 0
  | .inr (u, .inr (.inr q)) => ∑ r : waves, if reader r = u then
      (second : ℂ) * (((√97 : ℝ) : ℂ)⁻¹ * conj (waveAt r q)) else 0

local notation "network" => sharedNetwork place reader line turn first second

lemma numerators_shared (i : (ZMod 97)ˣ) (a : ZMod 97) : numerators network (place i) a =
    (first : ℂ) * partner ZMod.stdAddChar (line i) a := by
  classical
  simp only [numerators, sharedNetwork, place.injective.eq_iff, sum_ite_eq', mem_univ, ite_true]

lemma denominators_shared (i b : (ZMod 97)ˣ) :
    denominators network (place i) b = (first : ℂ) * line i b := by
  classical
  simp only [denominators, sharedNetwork, place.injective.eq_iff, sum_ite_eq', mem_univ, ite_true]

lemma writes_shared (i : (ZMod 97)ˣ) (channel : ZMod 97) : writes network (place i) channel =
    (first : ℂ) * (((√waves.card : ℝ) : ℂ)⁻¹ * turnWrite waves turn i channel) := by
  classical
  simp only [writes, sharedNetwork, place.injective.eq_iff, sum_ite_eq', mem_univ, ite_true]

lemma reads_shared (r : waves) (channel : ZMod 97) : reads network (reader r) channel =
    if ((r : (ZMod 97)ˣ) : ZMod 97) = channel then (second : ℂ) else 0 := by
  classical
  simp only [reads, sharedNetwork, reader.injective.eq_iff, sum_ite_eq', mem_univ, ite_true]

lemma summands_shared (r : waves) (c : ZMod 97) :
    summands network (reader r) c = (second : ℂ) * (((√97 : ℝ) : ℂ)⁻¹ * waveAt r c) := by
  classical
  simp only [summands, sharedNetwork, reader.injective.eq_iff, sum_ite_eq', mem_univ, ite_true]

lemma outs_shared (r : waves) (q : ZMod 97) :
    outs network (reader r) q = (second : ℂ) * (((√97 : ℝ) : ℂ)⁻¹ * conj (waveAt r q)) := by
  classical
  simp only [outs, sharedNetwork, reader.injective.eq_iff, sum_ite_eq', mem_univ, ite_true]

lemma first_shared_eq_zero {j : k} (outside : j ∉ Set.range place) (index) :
    network (.inl (j, index)) = 0 := by
  classical
  have none (i) : place i ≠ j := fun same => outside ⟨i, same⟩
  rcases index with a | b | channel <;>
    simp only [sharedNetwork, none, ite_false, sum_const_zero]

lemma second_shared_eq_zero {u : l} (outside : u ∉ Set.range reader) (index) :
    network (.inr (u, index)) = 0 := by
  classical
  have none (r) : reader r ≠ u := fun same => outside ⟨r, same⟩
  rcases index with channel | c | q <;>
    simp only [sharedNetwork, none, ite_false, sum_const_zero]

lemma turnWrite_at (i : (ZMod 97)ˣ) (r : waves) :
    turnWrite waves turn i ((r : (ZMod 97)ˣ) : ZMod 97) = conj (turn i r) := by
  simp only [turnWrite, Units.val_inj, Subtype.coe_inj, sum_ite_eq', mem_univ, ite_true]

variable [Fintype k] {line turn}

/-- **Each unit of the second layer reads its wave of the quotient.** -/
lemma layerRead_shared (lines : SharedLines waves line turn) (r : waves) (pair : Pair) :
    layerRead network (reader r) pair = (second : ℂ) * (first : ℂ) ^ 3 *
      (((√waves.card : ℝ) : ℂ)⁻¹ * ((√97 : ℝ) : ℂ)⁻¹) *
        waveAt r (pair.1 / (pair.2 : ZMod 97)) := by
  simp only [layerRead, reads_shared, ite_mul, zero_mul, sum_ite_eq, mem_univ, ite_true]
  have used : ∑ j, numerators network j pair.1 * denominators network j pair.2 *
      writes network j ((r : (ZMod 97)ˣ) : ZMod 97) =
        ∑ i, numerators network (place i) pair.1 * denominators network (place i) pair.2 *
          writes network (place i) ((r : (ZMod 97)ˣ) : ZMod 97) :=
    (Fintype.sum_of_injective place place.injective _ _ (fun j outside => by
      rw [numerators, first_shared_eq_zero place reader line turn first second outside, zero_mul,
        zero_mul]) fun _ => rfl).symm
  rw [used]
  simp only [numerators_shared, denominators_shared, writes_shared, turnWrite_at]
  have key := lines.sum_partner r.2 pair.1 pair.2
  calc _ = (second : ℂ) * (first : ℂ) ^ 3 * ((√waves.card : ℝ) : ℂ)⁻¹ *
        ∑ i, conj (turn i r) * partner ZMod.stdAddChar (line i) pair.1 * line i pair.2 := by
        rw [mul_sum, mul_sum]
        exact sum_congr rfl fun i _ => by ring
    _ = _ := by rw [key]; ring

end Transformer.TwoBases.SelfFound
