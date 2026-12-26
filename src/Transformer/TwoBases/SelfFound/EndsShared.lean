module

public import Transformer.TwoBases.SelfFound.EndsNetwork
public import Transformer.TwoBases.SelfFound.EndsSquares

/-!
# The network whose first layer serves several waves is at rest

Source: the question below which loss a run on `a / b + c` modulo 97 must end with Dirichlet
characters (`EndsMain`), for the training of all units at once in `TrainingJoint`.

* `taken_shared`: each reader takes the same share `depth ^ 3` of its wave.
* `sharedRest_network`: so the network is at rest in the sense of `SharedRest`.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97

variable {k l : Type*} [Fintype k] {waves : Finset (ZMod 97)ˣ} (place : (ZMod 97)ˣ ↪ k)
  (reader : waves ↪ l) {line turn : (ZMod 97)ˣ → (ZMod 97)ˣ → ℂ} {first second depth : ℝ}

local notation "network" => sharedNetwork place reader line turn first second

omit [Fintype k] in
/-- What a reader has of its wave. -/
lemma heightAt_shared (r : waves) : heightAt reader network r = ((second ^ 2 : ℝ) : ℂ) := by
  have unimodular (c : ZMod 97) : waveAt r c * conj (waveAt r c) = 1 := by
    rw [Complex.mul_conj', AddChar.norm_apply]; norm_num
  have summand : ∑ c, (second : ℂ) * (((√97 : ℝ) : ℂ)⁻¹ * waveAt r c) * conj (waveAt r c) =
      (second : ℂ) * ((√97 : ℝ) : ℂ)⁻¹ * 97 := by
    have term (c : ZMod 97) : (second : ℂ) * (((√97 : ℝ) : ℂ)⁻¹ * waveAt r c) *
        conj (waveAt r c) = (second : ℂ) * ((√97 : ℝ) : ℂ)⁻¹ := by
      linear_combination (second : ℂ) * ((√97 : ℝ) : ℂ)⁻¹ * unimodular c
    simp only [term, sum_const, card_univ, ZMod.card, nsmul_eq_mul]
    push_cast
    ring
  have out : ∑ q, (second : ℂ) * (((√97 : ℝ) : ℂ)⁻¹ * conj (waveAt r q)) * waveAt r q =
      (second : ℂ) * ((√97 : ℝ) : ℂ)⁻¹ * 97 := by
    rw [← summand]
    exact sum_congr rfl fun q _ => by ring
  have root : ((√97 : ℝ) : ℂ)⁻¹ * ((√97 : ℝ) : ℂ)⁻¹ * 97 = 1 := by
    rw [← sqrt_ninety_seven_sq]
    field_simp [sqrt_ninety_seven_ne]
  simp only [heightAt, pull, summands_shared, outs_shared, summand, out]
  push_cast
  linear_combination (second : ℂ) ^ 2 * root

/-- **Each reader takes the same share of its wave.** -/
lemma taken_shared (lines : SharedLines waves line turn) [Nonempty waves]
    (fits : (first * second) ^ 3 = depth ^ 3 * √(97 * waves.card)) (r : waves) (pair : Pair) :
    taken reader network r pair =
      ((depth ^ 3 : ℝ) : ℂ) * waveAt r (pair.1 / (pair.2 : ZMod 97)) := by
  have card_ne : √(waves.card : ℝ) ≠ 0 := (Real.sqrt_pos.mpr card_waves_pos).ne'
  have root_ne : √(97 : ℝ) ≠ 0 := by positivity
  have scale : second ^ 2 * (second * first ^ 3 * ((√waves.card)⁻¹ * (√97)⁻¹)) = depth ^ 3 := by
    rw [Real.sqrt_mul (by norm_num)] at fits
    field_simp
    linear_combination fits
  rw [taken, heightAt_shared, layerRead_shared place reader first second lines, ← scale]
  push_cast
  ring

/-- **The network is at rest.** -/
theorem sharedRest_network (lines : SharedLines waves line turn) [Nonempty waves]
    (second_pos : 0 < second)
    (fits : (first * second) ^ 3 = depth ^ 3 * √(97 * waves.card)) :
    SharedRest reader depth (second ^ 2) network where
  table r := by
    ext b b'
    simp only [tableAt, waveTable, Matrix.of_apply, Matrix.smul_apply, Matrix.one_apply,
      taken_shared place reader lines fits, smul_eq_mul]
    have term (a : ZMod 97) : conj (waveAt r (a / (b : ZMod 97))) * (((depth ^ 3 : ℝ) : ℂ) *
        waveAt r (a / (b' : ZMod 97))) = ((depth ^ 3 : ℝ) : ℂ) *
          (conj (waveAt r (a / (b : ZMod 97))) * waveAt r (a / (b' : ZMod 97))) := by ring
    simp only [term, ← mul_sum, sum_wave_quotients (waveAt_ne _)]
    split_ifs
    · ring
    · ring
  strength r := by
    have reading : size (reads network (reader r)) = second := by
      rw [← sq_eq_sq₀ (zero_le_size _) second_pos.le, size_sq_eq_sum]
      simp only [reads_shared, apply_ite norm, Complex.norm_real, Real.norm_eq_abs, norm_zero,
        ite_pow, sq_abs, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, sum_ite_eq,
        mem_univ, ite_true]
    have whole : second ^ 2 * second = second ^ 3 := by ring
    rw [strengthAt, heightAt_shared, reading, Complex.norm_real,
      Real.norm_of_nonneg (sq_nonneg second), whole, ← Real.rpow_natCast, ← Real.rpow_natCast,
      ← Real.rpow_mul second_pos.le]
    norm_num
  aside r wave differs := by
    have mixed (scale : ℂ) (h : ∀ pair, missed reader network wave pair =
        scale * wave (pair.1 / (pair.2 : ZMod 97))) :
        ∑ pair : Pair, conj (missed reader network wave pair) *
          layerRead network (reader r) pair = 0 := by
      simp only [h, layerRead_shared place reader first second lines]
      set height := (second : ℂ) * (first : ℂ) ^ 3 *
        (((√waves.card : ℝ) : ℂ)⁻¹ * ((√97 : ℝ) : ℂ)⁻¹)
      calc _ = conj scale * height * ∑ pair : Pair, conj (wave (pair.1 / (pair.2 : ZMod 97))) *
            waveAt r (pair.1 / (pair.2 : ZMod 97)) := by
            rw [mul_sum]
            exact sum_congr rfl fun pair _ => by rw [map_mul]; ring
        _ = 0 := by rw [sum_pair_waves, ite_eq_right (Ne.symm differs), mul_zero]
    by_cases owned : ∃ other : waves, waveAt other = wave
    · obtain ⟨other, rfl⟩ := owned
      refine mixed (((depth ^ 3 : ℝ) : ℂ) - 1) fun pair => ?_
      rw [missed_waveAt, taken_shared place reader lines fits]
      ring
    · refine mixed (-1) fun pair => ?_
      rw [missed_of_no_reader reader _ fun other same => owned ⟨other, same⟩]
      ring

/-- The wave `ψ` with the `96` characters and all six sizes equal to `1`. -/
example := sharedRest_network (waves := {1}) (Function.Embedding.refl _) (Function.Embedding.refl _)
  (sharedLines_characters {1}) (first := 1) (second := 1) (depth := (√97)⁻¹ ^ (1 / 3 : ℝ)) one_pos
  (by
    have root : √(97 : ℝ) ≠ 0 := by positivity
    rw [← Real.rpow_natCast ((√97)⁻¹ ^ (1 / 3 : ℝ)), ← Real.rpow_mul (by positivity)]
    norm_num [root])

end Transformer.TwoBases.SelfFound
