module

public import Transformer.CapriMilli.Wide.GrowthStages

/-!
# A much wider Capri-Milli: the number of blocks

`blockBound channels classes gap` is the number `2 * ((4 * channels + log (2 * classes)) / gap) ^ 2`
rounded up. The term `4 * channels` bounds the largest lead of a wrong class at the start: the
stream before the first write has mean square at most `4` and every row of the table at most `1`
(`start_deficit_le`). From this number of blocks on, stages that are each within `1 / (4 blocks)` of
the best write end with a loss below `log 2` (`direction_stages_suffice`), so with the right answer
(`score_lt_of_crossEntropy_lt_log_two`).

`target_stages_suffice` is target T9c of `WideTargets.lean`: the case in which the row of the right
class itself is the write to compare with.
-/

@[expose] public section

open Transformer.Landscape.Neural (crossEntropy meanSquare)

namespace Transformer.CapriMilli.Wide

variable {channel category : Type*} [Fintype channel] [Fintype category]

/-- The number of blocks from which on nearly best stages answer right, for a stream of `channels`
channels, `classes` classes and a table whose rows are separated by `gap`. -/
noncomputable def blockBound (channels classes : ℕ) (gap : ℝ) : ℕ :=
  ⌈2 * ((4 * channels + Real.log (2 * classes)) / gap) ^ 2⌉₊

/-- The sum of the squares of a row is its mean square times the number of channels. -/
theorem sum_sq_eq_meanSquare_mul (channels : 0 < Fintype.card channel) (row : channel → ℝ) :
    ∑ index, row index ^ 2 = meanSquare row * Fintype.card channel :=
  (div_mul_cancel₀ _ (by exact_mod_cast channels.ne')).symm

/-- A stream of mean square at most `4` and rows of mean square at most `1`: no class leads another
by more than `4 * channels`. -/
theorem start_deficit_le (channels : 0 < Fintype.card channel) {base first second : channel → ℝ}
    (base_le : meanSquare base ≤ 4) (first_le : meanSquare first ≤ 1)
    (second_le : meanSquare second ≤ 1) :
    ∑ index, base index * first index - ∑ index, base index * second index ≤
      4 * Fintype.card channel := by
  have count_pos : (0 : ℝ) < Fintype.card channel := by exact_mod_cast channels
  calc _ = ∑ index, (base index * first index - base index * second index) :=
        (Finset.sum_sub_distrib _ _).symm
    _ ≤ ∑ index, (base index ^ 2 / 2 + first index ^ 2 + second index ^ 2) :=
        Finset.sum_le_sum fun index _ => by
          nlinarith [sq_nonneg (base index / 2 - first index),
            sq_nonneg (base index / 2 + second index)]
    _ = (meanSquare base / 2 + meanSquare first + meanSquare second) * Fintype.card channel := by
        rw [Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.sum_div,
          sum_sq_eq_meanSquare_mul channels, sum_sq_eq_meanSquare_mul channels,
          sum_sq_eq_meanSquare_mul channels]
        ring
    _ ≤ 4 * Fintype.card channel := mul_le_mul_of_nonneg_right (by linarith) count_pos.le

/-- From `blockBound` on, the steps add up to enough. -/
theorem enough_of_blockBound_le (channels : 0 < Fintype.card channel) [Nonempty category] {gap : ℝ}
    (gap_pos : 0 < gap) {blocks : ℕ}
    (many : blockBound (Fintype.card channel) (Fintype.card category) gap ≤ blocks) :
    0 < blocks ∧ 4 * (Fintype.card channel : ℝ) + Real.log (2 * Fintype.card category) ≤
      √(blocks / 2) * gap := by
  have count_pos : (0 : ℝ) < Fintype.card channel := by exact_mod_cast channels
  have classes : (1 : ℝ) ≤ Fintype.card category := by exact_mod_cast Fintype.card_pos
  have log_nonneg : 0 ≤ Real.log (2 * Fintype.card category) := Real.log_nonneg (by linarith)
  have ratio_pos : 0 < (4 * (Fintype.card channel : ℝ) + Real.log (2 * Fintype.card category)) /
      gap := by positivity
  have large := Nat.ceil_le.1 many
  refine ⟨?_, (div_le_iff₀ gap_pos).1 (Real.le_sqrt_of_sq_le (by linarith))⟩
  exact_mod_cast (show (0 : ℝ) < 2 * _ by positivity).trans_le large

/-- **Enough nearly best stages answer right, for any separating direction.** `direction` is some
row of mean square at most `1` whose product with the row of the right class exceeds its products
with the other rows by `gap`. For every number of blocks from `blockBound` on, with writes of scale
`1 / √(2 blocks)` of which each is within `1 / (4 blocks)` of the best at its stage, the loss ends
below `log 2`. -/
theorem direction_stages_suffice (channels : 0 < Fintype.card channel) {gap : ℝ}
    (gap_pos : 0 < gap) {blocks : ℕ}
    (many : blockBound (Fintype.card channel) (Fintype.card category) gap ≤ blocks)
    {rows : category → channel → ℝ} {target : category} {base writes : ℕ → channel → ℝ}
    {direction : channel → ℝ} (rows_le : ∀ answer, meanSquare (rows answer) ≤ 1)
    (direction_le : meanSquare direction ≤ 1)
    (separates : ∀ answer ≠ target,
      gap ≤ ∑ index, direction index * (rows target index - rows answer index))
    (base_le : meanSquare (base 0) ≤ 4)
    (adds : ∀ stage index, base (stage + 1) index =
      base stage index + 1 / √(2 * blocks) * writes stage index)
    (near : ∀ stage < blocks, ∀ write : channel → ℝ, meanSquare write ≤ 1 →
      crossEntropy (scoresAfter (1 / √(2 * blocks)) rows (base stage) (writes stage)) target ≤
        crossEntropy (scoresAfter (1 / √(2 * blocks)) rows (base stage) write) target +
          1 / (4 * blocks)) :
    crossEntropy (fun answer => ∑ index, base blocks index * rows answer index) target <
      Real.log 2 := by
  have : Nonempty category := ⟨target⟩
  obtain ⟨positive, enough⟩ := enough_of_blockBound_le (category := category) channels gap_pos many
  have cast_pos : (0 : ℝ) < blocks := by exact_mod_cast positive
  refine stages_loss_lt gap_pos.le (by positivity) (Eq.le ?_) separates
    (fun answer => start_deficit_le channels base_le (rows_le answer) (rows_le target)) enough adds
    fun stage before => near stage before direction direction_le
  field_simp

/-- **T9c, enough stages give the right answer.** If the row of the right class stands out from the
others by `gap`, then for every large number of blocks, writes of scale `1 / √(2 blocks)` that are
each nearly the best at their stage end with a loss below `log 2`, so with the right answer.

The number of blocks is `blockBound`, and the tolerance is `1 / (4 blocks)`. The comparison write is
the row of the right class. The bound of the writes is not used.

The hypothesis `gap ≤ ∑ rows target * (rows target - rows answer)` fails for a table of the network
with positive probability, whatever `gap > 0` is: see `GrowthParallel.lean`. For the network use
`direction_stages_suffice`. With at least `97` channels almost every table has some `gap > 0` for
which its hypothesis holds, and this gap depends on the table (`ae_exists_separated` in
`GrowthRows.lean`). One gap serves all tables outside a set of any chosen probability above `0`
(`exists_gap_initialLaw`). By hand: no gap serves almost every table, because two rows of the start
can be as close as one likes with positive probability. -/
theorem target_stages_suffice (channels : 0 < Fintype.card channel) {gap : ℝ} (gap_pos : 0 < gap) :
    ∃ blockBound : ℕ, ∀ blocks ≥ blockBound, ∃ tolerance > 0,
      ∀ (rows : category → channel → ℝ) (target : category) (base : ℕ → channel → ℝ)
        (writes : ℕ → channel → ℝ),
      (∀ answer, meanSquare (rows answer) ≤ 1) →
      (∀ answer ≠ target,
        gap ≤ ∑ index, rows target index * (rows target index - rows answer index)) →
      meanSquare (base 0) ≤ 4 → (∀ stage, meanSquare (writes stage) ≤ 1) →
      (∀ stage index, base (stage + 1) index =
        base stage index + 1 / √(2 * blocks) * writes stage index) →
      (∀ stage < blocks, ∀ write : channel → ℝ, meanSquare write ≤ 1 →
        crossEntropy (scoresAfter (1 / √(2 * blocks)) rows (base stage) (writes stage)) target ≤
          crossEntropy (scoresAfter (1 / √(2 * blocks)) rows (base stage) write) target +
            tolerance) →
      crossEntropy (fun answer => ∑ index, base blocks index * rows answer index) target <
        Real.log 2 := by
  rcases isEmpty_or_nonempty category with none | some
  · exact ⟨0, fun _ _ => ⟨1, one_pos, fun _ target => none.elim target⟩⟩
  refine ⟨blockBound (Fintype.card channel) (Fintype.card category) gap, fun blocks many =>
    ⟨1 / (4 * blocks), ?_, ?_⟩⟩
  · have positive : (0 : ℝ) < blocks := by
      exact_mod_cast (enough_of_blockBound_le (category := category) channels gap_pos many).1
    positivity
  · intro rows target base writes rows_le separates base_le _ adds near
    exact direction_stages_suffice channels gap_pos many rows_le (rows_le target) separates base_le
      adds near

/-! The witnesses: `twoRows` and `risingStream`, whose stages write the best row `1`. -/

/-- In one channel the write `1` is the best of mean square at most `1` for the class of the row
`1`. -/
theorem crossEntropy_one_le {scale : ℝ} (scale_nonneg : 0 ≤ scale) (base : Fin 1 → ℝ)
    {write : Fin 1 → ℝ} (write_le : meanSquare write ≤ 1) :
    crossEntropy (scoresAfter scale twoRows base fun _ => 1) 0 ≤
      crossEntropy (scoresAfter scale twoRows base write) 0 := by
  have small : write 0 ≤ 1 := by
    simp only [meanSquare, Fin.sum_univ_one, Fintype.card_fin, Nat.cast_one, div_one] at write_le
    nlinarith [sq_nonneg (write 0 - 1)]
  rw [← Real.exp_le_exp, exp_crossEntropy, exp_crossEntropy]
  refine Finset.sum_le_sum fun answer _ => Real.exp_le_exp.2 ?_
  rw [scoresAfter_sub, scoresAfter_sub]
  refine sub_le_sub_left (mul_le_mul_of_nonneg_left ?_ scale_nonneg) _
  fin_cases answer <;> norm_num [twoRows]; linarith

example := sum_sq_eq_meanSquare_mul (channel := Fin 2) two_pos ![3, 4]

example := start_deficit_le (channel := Fin 1) (base := fun _ => 2) (first := twoRows 1)
  (second := twoRows 0) one_pos (by norm_num [meanSquare]) (by norm_num [meanSquare, twoRows])
  (by norm_num [meanSquare, twoRows])

example := enough_of_blockBound_le (channel := Fin 1) (category := Fin 2) one_pos
  (two_pos (α := ℝ)) le_rfl

example := (fun (blocks : ℕ)
    (many : blockBound (Fintype.card (Fin 1)) (Fintype.card (Fin 2)) 2 ≤ blocks) =>
  direction_stages_suffice (rows := twoRows) (target := 0) one_pos two_pos many
    (base := risingStream (1 / √(2 * blocks))) (writes := fun _ _ => 1)
    (fun answer => by fin_cases answer <;> norm_num [meanSquare, twoRows])
    (by norm_num [meanSquare]) twoRows_separate (by norm_num [meanSquare, risingStream])
    (risingStream_succ _) fun _ _ _ write_le => (crossEntropy_one_le (by positivity) _
      write_le).trans (le_add_of_nonneg_right (by positivity))) _ le_rfl

example := target_stages_suffice (channel := Fin 1) (category := Fin 2) one_pos
  (two_pos (α := ℝ))

end Transformer.CapriMilli.Wide
