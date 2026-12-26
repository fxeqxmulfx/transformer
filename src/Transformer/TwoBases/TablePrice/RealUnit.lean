module

public import Transformer.TwoBases.TablePrice.RealShares

/-!
# What a real unit gets out of weighed pairs

Source: `experiments/capri_milli_convergence/task.md`, hypothesis E; a tool of `RecordedReal.lean`.
Take the character of which the two functions of a real unit share the most. Near it the extra
weights give little, and the more the two functions have of other characters the less the mean
weight gives. `spent` adds up the bounds of `RealShares.lean` for a unit that has `along` of the
character and `apart` of the rest, `along ^ 2 + apart ^ 2 = 1`.

* `HasRoom`: these bounds leave room below `bound ^ 2`, an inequality for two numbers.
* `spent_mono`: they grow with what the two functions share.
* `sum_share_le`: how much two functions share of the characters other than one and its opposite.

If there is room, a real unit gives the answers at most `bound` times its sizes
(`size_centered_meeting_le` in `RealBound.lean`).
-/

@[expose] public section

namespace Transformer.TwoBases.TablePrice

open Finset
open Transformer.TwoBases.SelfFound

/-- **The bounds for a unit with `along` of one character and `apart` of the rest**, added up, for a
group of `card` elements. `near` is what the character itself gives. -/
noncomputable def spent (card mean norm wave overlap near along apart : ℝ) : ℝ :=
  mean ^ 2 * card / 2 * along ^ 4 + 2 * mean * along ^ 2 * near +
    (mean ^ 2 * card / 2 - mean * norm) * (min (along ^ 2) (apart ^ 2) * apart ^ 2) +
    2 * mean * norm * apart ^ 2 +
    (wave / √card * along ^ 2 + 2 * (√2 / √card * norm) * (along * apart) +
      overlap * apart ^ 2) ^ 2

/-- **The bounds leave room below `bound ^ 2`**, whatever a unit has of one character. Either of two
bounds may be taken for what the character itself gives. -/
def HasRoom (card mean norm wave overlap bound : ℝ) : Prop :=
  ∀ along apart : ℝ, 0 ≤ along → 0 ≤ apart → along ^ 2 + apart ^ 2 = 1 →
    spent card mean norm wave overlap (√2 * wave * (along * apart) + norm * apart ^ 2)
        along apart ≤ bound ^ 2 ∨
      spent card mean norm wave overlap (norm * (1 - along ^ 2 / 2)) along apart ≤ bound ^ 2

/-- **From two functions to one.** `shared` and `apart` are what they share of the character and of
the rest, and `across` what one has of the one and the other of the other. -/
lemma exists_along {first first_rest second second_rest : ℝ} (first_nonneg : 0 ≤ first)
    (first_rest_nonneg : 0 ≤ first_rest) (second_nonneg : 0 ≤ second)
    (second_rest_nonneg : 0 ≤ second_rest) (first_sq : first ^ 2 + first_rest ^ 2 = 1)
    (second_sq : second ^ 2 + second_rest ^ 2 = 1) :
    ∃ along apart : ℝ, 0 ≤ along ∧ 0 ≤ apart ∧ along ^ 2 + apart ^ 2 = 1 ∧
      first * second ≤ along ^ 2 ∧ first_rest * second_rest ≤ apart ^ 2 ∧
        first * second_rest + first_rest * second = 2 * (along * apart) := by
  set shared := first * second
  set rest := first_rest * second_rest
  have sum_le : shared + rest ≤ 1 := by
    nlinarith [sq_nonneg (first - second), sq_nonneg (first_rest - second_rest)]
  have shared_nonneg : 0 ≤ shared := mul_nonneg first_nonneg second_nonneg
  have rest_nonneg : 0 ≤ rest := mul_nonneg first_rest_nonneg second_rest_nonneg
  have along_nonneg : 0 ≤ (1 + shared - rest) / 2 := by linarith
  have apart_nonneg : 0 ≤ (1 - shared + rest) / 2 := by linarith
  refine ⟨√((1 + shared - rest) / 2), √((1 - shared + rest) / 2), Real.sqrt_nonneg _,
    Real.sqrt_nonneg _, ?_, ?_, ?_, ?_⟩
  · rw [Real.sq_sqrt along_nonneg, Real.sq_sqrt apart_nonneg]
    ring
  · rw [Real.sq_sqrt along_nonneg]
    linarith
  · rw [Real.sq_sqrt apart_nonneg]
    linarith
  · have across_nonneg : 0 ≤ first * second_rest + first_rest * second := by positivity
    have twice_nonneg : 0 ≤
        2 * (√((1 + shared - rest) / 2) * √((1 - shared + rest) / 2)) := by positivity
    rw [← sq_eq_sq₀ across_nonneg twice_nonneg, mul_pow, mul_pow, Real.sq_sqrt along_nonneg,
      Real.sq_sqrt apart_nonneg]
    have expand : (first * second_rest + first_rest * second) ^ 2 + (shared - rest) ^ 2 =
        (first ^ 2 + first_rest ^ 2) * (second ^ 2 + second_rest ^ 2) := by ring
    rw [first_sq, second_sq] at expand
    linarith

/-- **The bounds grow with what the two functions share.** -/
lemma spent_mono {card mean norm wave overlap near near' shared rest across along apart : ℝ}
    (mean_nonneg : 0 ≤ mean) (norm_nonneg : 0 ≤ norm) (wave_nonneg : 0 ≤ wave)
    (overlap_nonneg : 0 ≤ overlap) (light : 2 * norm ≤ mean * card)
    (shared_nonneg : 0 ≤ shared) (rest_nonneg : 0 ≤ rest) (across_nonneg : 0 ≤ across)
    (shared_le : shared ≤ along ^ 2) (rest_le : rest ≤ apart ^ 2)
    (across_eq : across = 2 * (along * apart)) (near_le : shared * near ≤ along ^ 2 * near') :
    mean ^ 2 * card / 2 * shared ^ 2 + 2 * mean * (shared * near) +
      (mean ^ 2 * card / 2 - mean * norm) * (min shared rest * rest) + 2 * mean * norm * rest +
      (wave / √card * shared + √2 / √card * norm * across + overlap * rest) ^ 2 ≤
        spent card mean norm wave overlap near' along apart := by
  have card_sq : 0 ≤ mean ^ 2 * card / 2 - mean * norm := by nlinarith
  have whole : 0 ≤ mean ^ 2 * card / 2 := by nlinarith [mul_nonneg mean_nonneg norm_nonneg]
  have least : min shared rest * rest ≤ min (along ^ 2) (apart ^ 2) * apart ^ 2 :=
    mul_le_mul (min_le_min shared_le rest_le) rest_le rest_nonneg (by positivity)
  have last : wave / √card * shared + √2 / √card * norm * across + overlap * rest ≤
      wave / √card * along ^ 2 + 2 * (√2 / √card * norm) * (along * apart) +
        overlap * apart ^ 2 := by
    rw [across_eq]
    have first := mul_le_mul_of_nonneg_left shared_le
      (div_nonneg wave_nonneg (Real.sqrt_nonneg card))
    have second := mul_le_mul_of_nonneg_left rest_le overlap_nonneg
    linarith
  have last_nonneg : 0 ≤ wave / √card * shared + √2 / √card * norm * across + overlap * rest := by
    positivity
  have squares : shared ^ 2 ≤ along ^ 4 := by
    calc shared ^ 2 ≤ (along ^ 2) ^ 2 := pow_le_pow_left₀ shared_nonneg shared_le 2
      _ = along ^ 4 := by ring
  rw [spent]
  have first := mul_le_mul_of_nonneg_left squares whole
  have second := mul_le_mul_of_nonneg_left near_le (mul_nonneg zero_le_two mean_nonneg)
  have third := mul_le_mul_of_nonneg_left least card_sq
  have fourth := mul_le_mul_of_nonneg_left rest_le
    (mul_nonneg (mul_nonneg zero_le_two mean_nonneg) norm_nonneg)
  have fifth := pow_le_pow_left₀ last_nonneg last 2
  linarith

variable {G : Type*} [AddCommGroup G] [Fintype G]

/-- What is left of a function has the transforms of the function at all other characters. -/
lemma transform_beside (function : G → ℂ) {character other : AddChar G ℂ}
    (first : other ≠ character) (second : other ≠ -character) :
    transform (beside function character) other = transform function other := by
  classical
  rw [beside, transform_across, ite_eq_right second, transform_across, ite_eq_right first]

open Classical in
/-- **What two functions share of the other characters** is at most the product of the sizes of what
is left of them. -/
lemma sum_share_le (left right : G → ℂ) (character : AddChar G ℂ) :
    ∑ other ∈ univ.filter (fun other => other ≠ character ∧ other ≠ -character),
      share left right other ≤ size (beside left character) * size (beside right character) := by
  have card_pos : (0 : ℝ) < Fintype.card G := by exact_mod_cast Fintype.card_pos
  calc _ = ∑ other ∈ univ.filter (fun other => other ≠ character ∧ other ≠ -character),
        share (beside left character) (beside right character) other :=
        sum_congr rfl fun other member => by
          obtain ⟨-, first, second⟩ := mem_filter.mp member
          rw [share, share, transform_beside _ first second, transform_beside _ first second]
    _ ≤ ∑ other, share (beside left character) (beside right character) other :=
        sum_le_univ_sum_of_nonneg fun other => share_nonneg _ _ other
    _ ≤ _ := by
        simp only [share, ← sum_div]
        rw [div_le_iff₀ card_pos, mul_comm]
        exact sum_norm_mul_transform_le _ _

end Transformer.TwoBases.TablePrice
