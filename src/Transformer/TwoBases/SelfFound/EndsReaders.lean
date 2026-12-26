module

public import Transformer.TwoBases.SelfFound.EndsCost

/-!
# The readers of several waves, and what they miss

Source: the question below which loss a run on `a / b + c` modulo 97 must end with Dirichlet
characters (`EndsMain`), for the training of all units at once in `TrainingJoint`.

Give each of several additive waves one unit of the second layer, its reader.

* `heightAt`, `taken`: how much of its wave a reader has, and what it adds to this wave.
* `missed`: what the network misses of a wave when each reader keeps to its own.
* `le_sum_missed`: a wave without a reader is missed whole, and one with a reader by its table.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97

variable {k l : Type*} [Fintype k] {waves : Finset (ZMod 97)ˣ} (reader : waves ↪ l)

/-- How much of its own wave a reader has, in the summand and in the answer together. -/
noncomputable def heightAt (weights : AllWeights k l) (r : waves) : ℂ :=
  pull (waveAt r) (summands weights (reader r)) (outs weights (reader r))

/-- What a reader adds to its own wave. -/
noncomputable def taken (weights : AllWeights k l) (r : waves) (pair : Pair) : ℂ :=
  heightAt reader weights r * layerRead weights (reader r) pair

open scoped Classical in
/-- What the network misses of a wave when each reader keeps to its own. -/
noncomputable def missed (weights : AllWeights k l) (wave : AddChar (ZMod 97) ℂ) (pair : Pair) :
    ℂ :=
  ∑ r : waves, (if waveAt r = wave then taken reader weights r pair else 0) -
    wave (pair.1 / (pair.2 : ZMod 97))

/-- What is missed of the wave of a reader. -/
lemma missed_waveAt (weights : AllWeights k l) (r : waves) (pair : Pair) :
    missed reader weights (waveAt r) pair =
      taken reader weights r pair - waveAt r (pair.1 / (pair.2 : ZMod 97)) := by
  classical
  simp only [missed, waveAt_injective.eq_iff, Subtype.coe_inj, sum_ite_eq', mem_univ, ite_true]

/-- A wave without a reader is missed whole. -/
lemma missed_of_no_reader (weights : AllWeights k l) {wave : AddChar (ZMod 97) ℂ}
    (outside : ∀ r : waves, waveAt r ≠ wave) (pair : Pair) :
    missed reader weights wave pair = -wave (pair.1 / (pair.2 : ZMod 97)) := by
  simp only [missed, outside, ite_false, sum_const_zero, zero_sub]

/-- **All that is missed**, from below: the waves without a reader whole, the others by their
tables. -/
lemma le_sum_missed (weights : AllWeights k l) :
    9312 * (97 - waves.card : ℝ) + 97 * ∑ r : waves,
      frobeniusSq (1 - waveTable r (taken reader weights r)) ≤
        ∑ wave : AddChar (ZMod 97) ℂ, ∑ pair : Pair, ‖missed reader weights wave pair‖ ^ 2 := by
  classical
  let own : waves ↪ AddChar (ZMod 97) ℂ :=
    ⟨fun r => waveAt r, fun _ _ same => Subtype.ext (waveAt_injective same)⟩
  have inside : 97 * ∑ r : waves, frobeniusSq (1 - waveTable r (taken reader weights r)) ≤
      ∑ wave ∈ univ.map own, ∑ pair : Pair, ‖missed reader weights wave pair‖ ^ 2 := by
    rw [sum_map, mul_sum]
    refine sum_le_sum fun r _ => (frobeniusSq_waveTable_le (r : (ZMod 97)ˣ) _).trans_eq ?_
    exact sum_congr rfl fun pair _ => by
      rw [show own r = waveAt r from rfl, missed_waveAt]
  have outside : ∑ wave ∈ (univ.map own)ᶜ, ∑ pair : Pair, ‖missed reader weights wave pair‖ ^ 2 =
      9312 * (97 - waves.card : ℝ) := by
    have each (wave) (member : wave ∈ (univ.map own)ᶜ) :
        ∑ pair : Pair, ‖missed reader weights wave pair‖ ^ 2 = 9312 := by
      have none (r : waves) : waveAt r ≠ wave := fun same =>
        mem_compl.mp member (mem_map.mpr ⟨r, mem_univ r, same⟩)
      simp only [missed_of_no_reader reader weights none, norm_neg, AddChar.norm_apply, one_pow,
        sum_const, card_univ, nsmul_eq_mul, mul_one]
      rw [Fintype.card_prod, ZMod.card, card_nonzero]
      norm_num
    rw [sum_congr rfl each, sum_const, card_compl, card_map, card_univ, Fintype.card_coe,
      AddChar.card_eq, ZMod.card, nsmul_eq_mul, Nat.cast_sub]
    · push_cast
      ring
    · have := card_le_univ waves
      rw [card_nonzero] at this
      omega
  rw [← sum_add_sum_compl (univ.map own)]
  linarith

end Transformer.TwoBases.SelfFound
