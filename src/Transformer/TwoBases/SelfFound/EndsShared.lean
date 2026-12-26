module

public import Transformer.TwoBases.SelfFound.EndsLead
public import Transformer.TwoBases.SelfFound.EndsNetwork

/-!
# The network whose first layer serves several waves has the same table at each of them

Source: the question below which loss a run on `a / b + c` modulo 97 must end with Dirichlet
characters (`EndsMain`), for the training of all units at once in `TrainingJoint`.

* `taken_shared`: each reader takes the same share `depth ^ 3` of its wave.
* `evenTables_network`: so the network has even tables (`EvenTables`).
* `exists_evenTables`: one such network, with all that the bounds of `EndsNear` and `EndsRest` ask
  for.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Topology
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum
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

/-- **The table of each wave is the same multiple of the identity.** That the gradient is zero is
not said here, and holds at matching sizes only. -/
theorem evenTables_network (lines : SharedLines waves line turn) [Nonempty waves]
    (second_pos : 0 < second)
    (fits : (first * second) ^ 3 = depth ^ 3 * √(97 * waves.card)) :
    EvenTables reader depth (second ^ 2) network where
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
example := evenTables_network (waves := {1}) (Function.Embedding.refl _) (Function.Embedding.refl _)
  (sharedLines_characters {1}) (first := 1) (second := 1) (depth := (√97)⁻¹ ^ (1 / 3 : ℝ)) one_pos
  (by
    have root : √(97 : ℝ) ≠ 0 := by positivity
    rw [← Real.rpow_natCast ((√97)⁻¹ ^ (1 / 3 : ℝ)), ← Real.rpow_mul (by positivity)]
    norm_num [root])

/-- The wave `ψ` with the `96` characters at the sizes of `exists_rest_scales`, for the weight decay
`1`: a network that `eventually_le_jointLoss` and `le_jointLoss_of_near` apply to. -/
lemma exists_evenTables : ∃ (depth height root : ℝ) (point : AllWeights (ZMod 97)ˣ (ZMod 97)ˣ),
    0 < depth ∧ 0 < height ∧ 5 < 6 * depth ^ 3 ∧ depth ^ 3 < 1 ∧
    root ^ 6 = 97 * ({1} : Finset (ZMod 97)ˣ).card ∧
    1 * (√(864 * ({1} : Finset (ZMod 97)ˣ).card) * root) =
      9312 * ({1} : Finset (ZMod 97)ˣ).card * (3 * (depth ^ 2 * (1 - depth ^ 3))) ∧
    1 * height = 9312 * (depth ^ 3 * (1 - depth ^ 3)) ∧
    EvenTables (Function.Embedding.subtype (· ∈ ({1} : Finset (ZMod 97)ˣ))) depth height point ∧
    ∀ u ∉ Set.range (Function.Embedding.subtype (· ∈ ({1} : Finset (ZMod 97)ˣ))), ∀ index,
      point (.inr (u, index)) = 0 := by
  have count_pos := card_waves_pos (waves := {1})
  obtain ⟨root, root_pos, root_eq⟩ := exists_root count_pos
  have pressure := pressure_le (most := 65) count_pos root_eq (by norm_num)
    (by rw [card_singleton]; norm_num)
  obtain ⟨depth, first, second, depth_pos, -, second_pos, deep, shallow, rests, product, -, pace⟩ :=
    exists_rest_scales count_pos one_pos root_pos
      (by rw [one_mul]; exact pressure.trans_lt (by rw [card_singleton]; norm_num))
  exact ⟨depth, second ^ 2, root, _, depth_pos, pow_pos second_pos 2, five_lt_cube deep, shallow,
    root_eq, rests, pace, evenTables_network (Function.Embedding.refl _) _
      (sharedLines_characters {1}) second_pos (cube_of_product root_pos root_eq product),
    fun _ outside index => second_shared_eq_zero _ _ _ _ first second outside index⟩

/-- No weights near this network, with one unit in the second layer, have a loss below the bound. -/
example : ∃ (depth : ℝ) (point : AllWeights (ZMod 97)ˣ (ZMod 97)ˣ), ∀ᶠ weights in 𝓝 point,
    (∀ u ∉ Set.range (Function.Embedding.subtype (· ∈ ({1} : Finset (ZMod 97)ˣ))), ∀ index,
      weights (.inr (u, index)) = 0) →
    451632 + 9312 * ({1} : Finset (ZMod 97)ˣ).card * well 1 depth depth ≤ jointLoss 1 weights := by
  obtain ⟨depth, height, root, point, depth_pos, height_pos, deep, shallow, root_eq, rests, pace,
    tables, -⟩ := exists_evenTables
  exact ⟨depth, point, eventually_le_jointLoss _ depth_pos height_pos one_pos deep shallow root_eq
    rests pace tables⟩

/-- The network itself meets the hypotheses of `le_jointLoss_of_near`. -/
example : ∃ (depth : ℝ) (point : AllWeights (ZMod 97)ˣ (ZMod 97)ˣ),
    451632 + 9312 * ({1} : Finset (ZMod 97)ˣ).card * well 1 depth depth ≤ jointLoss 1 point := by
  obtain ⟨depth, height, root, point, depth_pos, height_pos, deep, shallow, root_eq, rests, pace,
    tables, idle⟩ := exists_evenTables
  have diagonal := tables.meanDiagonal_eq height_pos
  have h := le_jointLoss_of_near _ zero_le_one root_eq rests idle
    (fun r wave differs => by rw [tables.aside r wave differs, norm_zero]; exact zero_le_one)
    (tables.strengthAt_pos height_pos)
    (fun r => by rw [tables.evenShare_eq height_pos]; norm_num)
    (by rw [diagonal]; exact pow_pos depth_pos 3)
    (by rw [tables.unevenness_eq depth_pos height_pos]; simp [frobeniusSq])
    (tables.near_lt depth_pos height_pos deep shallow pace).le
    (tables.steep_lt depth_pos height_pos deep rests).le
  rw [tables.levelAt_eq depth_pos height_pos] at h
  exact ⟨depth, point, h⟩

end Transformer.TwoBases.SelfFound
