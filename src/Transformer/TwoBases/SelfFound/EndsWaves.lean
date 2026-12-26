module

public import Transformer.TwoBases.SelfFound.EndsReaders

/-!
# Readers that keep to their waves

Source: the question below which loss a run on `a / b + c` modulo 97 must end with Dirichlet
characters (`EndsMain`), for the training of all units at once in `TrainingJoint`.

* `le_jointLoss_of_waves`: what a reader has of another wave costs more weight decay than it can
  win, as long as what it reads has little to do with what is missed there (`aside`). So the loss is
  at least what it would be if each reader kept to its wave.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97

variable {k l : Type*} [Fintype k] [Fintype l] {waves : Finset (ZMod 97)ˣ} (reader : waves ↪ l)

/-- **Readers that keep to their waves.** If only the readers of the second layer have weights, and
each reads little of what is missed at other waves, the loss is at least that of the waves apart
plus the weight decay of the first layer and of the readers, with the readers at their own waves
only. -/
theorem le_jointLoss_of_waves {decay : ℝ} (decay_nonneg : 0 ≤ decay) {weights : AllWeights k l}
    (idle : ∀ u ∉ Set.range reader, ∀ index, weights (.inr (u, index)) = 0)
    (aside : ∀ (r : waves) (wave : AddChar (ZMod 97) ℂ), waveAt r ≠ wave →
      ‖∑ pair : Pair, conj (missed reader weights wave pair) *
        layerRead weights (reader r) pair‖ ≤ decay) :
    4656 * (97 - waves.card : ℝ) + 97 / 2 * ∑ r : waves,
        frobeniusSq (1 - waveTable r (taken reader weights r)) +
      decay / 2 * (∑ j, firstSquares weights j + ∑ r : waves,
        (size (reads weights (reader r)) ^ 2 + 2 * ‖heightAt reader weights r‖)) ≤
      jointLoss decay weights := by
  classical
  let amount (r : waves) (wave : AddChar (ZMod 97) ℂ) : ℂ :=
    pull wave (summands weights (reader r)) (outs weights (reader r))
  let stray (r : waves) (wave : AddChar (ZMod 97) ℂ) : ℝ :=
    if waveAt r = wave then 0 else ‖amount r wave‖
  have split (wave : AddChar (ZMod 97) ℂ) (pair : Pair) :
      ∑ unit, layerRead weights unit pair * pull wave (summands weights unit) (outs weights unit) -
        wave (pair.1 / (pair.2 : ZMod 97)) = missed reader weights wave pair +
      ∑ r : waves, if waveAt r = wave then 0 else
        layerRead weights (reader r) pair * amount r wave := by
    have chosen : ∑ unit, layerRead weights unit pair *
        pull wave (summands weights unit) (outs weights unit) =
          ∑ r : waves, layerRead weights (reader r) pair * amount r wave := by
      rw [← sum_map univ reader fun unit => layerRead weights unit pair *
        pull wave (summands weights unit) (outs weights unit)]
      refine (sum_subset (subset_univ _) fun unit _ outside => ?_).symm
      have none : unit ∉ Set.range reader := fun ⟨r, same⟩ =>
        outside (mem_map.mpr ⟨r, mem_univ r, same⟩)
      have zero : ∀ c, summands weights unit c = 0 := fun c => idle unit none _
      simp [pull, zero]
    rw [chosen, missed, sub_add_eq_add_sub, ← sum_add_distrib]
    congr 1
    refine sum_congr rfl fun r _ => ?_
    split_ifs with own
    · rw [taken, heightAt, own, add_zero, mul_comm]
    · rw [zero_add]
  have each (wave : AddChar (ZMod 97) ℂ) : ∑ pair : Pair, ‖missed reader weights wave pair‖ ^ 2 -
      2 * (decay * ∑ r, stray r wave) ≤ ∑ pair : Pair, ‖∑ unit, layerRead weights unit pair *
        pull wave (summands weights unit) (outs weights unit) -
          wave (pair.1 / (pair.2 : ZMod 97))‖ ^ 2 := by
    simp only [split]
    have square (x y : ℂ) : ‖x‖ ^ 2 + 2 * (conj x * y).re ≤ ‖x + y‖ ^ 2 := by
      have h := Complex.normSq_add x y
      simp only [← Complex.normSq_eq_norm_sq]
      have cross : (x * conj y).re = (conj x * y).re := by
        simp only [Complex.mul_re, Complex.conj_re, Complex.conj_im]; ring
      rw [cross] at h
      linarith [Complex.normSq_nonneg y]
    have cross : -(decay * ∑ r, stray r wave) ≤ ∑ pair : Pair,
        (conj (missed reader weights wave pair) * ∑ r : waves, if waveAt r = wave then 0 else
          layerRead weights (reader r) pair * amount r wave).re := by
      rw [← Complex.re_sum]
      simp only [mul_sum]
      rw [sum_comm, Complex.re_sum, ← sum_neg_distrib]
      refine sum_le_sum fun r _ => ?_
      by_cases own : waveAt r = wave
      · simp [stray, own]
      · simp only [stray, own, ite_false]
        have regroup : ∑ pair : Pair, conj (missed reader weights wave pair) *
            (layerRead weights (reader r) pair * amount r wave) =
              (∑ pair : Pair, conj (missed reader weights wave pair) *
                layerRead weights (reader r) pair) * amount r wave := by
          rw [sum_mul]
          exact sum_congr rfl fun pair _ => (mul_assoc _ _ _).symm
        rw [regroup]
        refine neg_le_of_neg_le ((neg_le_abs _).trans ((Complex.abs_re_le_norm _).trans ?_))
        rw [norm_mul]
        exact mul_le_mul_of_nonneg_right (aside r wave own) (norm_nonneg _)
    refine le_trans ?_ (sum_le_sum fun pair _ => square _ _)
    rw [sum_add_distrib, ← mul_sum]
    linarith
  have strays : ∑ wave : AddChar (ZMod 97) ℂ, ∑ r, stray r wave ≤ ∑ r : waves,
      (size (summands weights (reader r)) * size (outs weights (reader r)) -
        ‖heightAt reader weights r‖) := by
    rw [sum_comm]
    refine sum_le_sum fun r _ => ?_
    have all := sum_norm_pull_le (summands weights (reader r)) (outs weights (reader r))
    have parts : ∑ wave, stray r wave + ‖heightAt reader weights r‖ =
        ∑ wave : AddChar (ZMod 97) ℂ, ‖amount r wave‖ := by
      rw [← sum_erase_add univ _ (mem_univ (waveAt (r : (ZMod 97)ˣ))),
        ← sum_erase_add univ (fun wave => ‖amount r wave‖) (mem_univ (waveAt (r : (ZMod 97)ˣ)))]
      simp only [stray, ite_true, add_zero]
      congr 1
      exact sum_congr rfl fun wave member => ite_eq_right (ne_of_mem_erase member).symm
    linarith
  have decays : ∑ r : waves, secondSquares weights (reader r) ≤
      ∑ unit, secondSquares weights unit := by
    rw [← sum_map univ reader fun unit => secondSquares weights unit]
    exact sum_le_sum_of_subset_of_nonneg (subset_univ _) fun _ _ _ => secondSquares_nonneg _ _
  have readers : ∑ r : waves, (size (reads weights (reader r)) ^ 2 + 2 *
      (size (summands weights (reader r)) * size (outs weights (reader r)))) ≤
        ∑ r : waves, secondSquares weights (reader r) := sum_le_sum fun r _ => by
    rw [secondSquares]
    nlinarith [sq_nonneg (size (summands weights (reader r)) - size (outs weights (reader r)))]
  have error := le_jointError weights
  have waveBound := sum_le_sum fun wave (_ : wave ∈ univ) => each wave
  rw [sum_sub_distrib, ← mul_sum, ← mul_sum] at waveBound
  have tables := le_sum_missed reader weights
  have strayBound := mul_le_mul_of_nonneg_left strays decay_nonneg
  have decayBound := mul_le_mul_of_nonneg_left (readers.trans decays) (by linarith : 0 ≤ decay / 2)
  rw [jointLoss, norm_sq_weights]
  simp only [sum_sub_distrib, sum_add_distrib, ← mul_sum] at strayBound decayBound ⊢
  linarith

/-- One reader and a network without weights: the bound is the loss `451632` itself. -/
example := le_jointLoss_of_waves (k := Fin 97) (waves := {1}) (Function.Embedding.refl _)
  zero_le_one (weights := 0) (fun _ _ _ => rfl)
  fun r wave _ => by simp [layerRead, numerators]

end Transformer.TwoBases.SelfFound
