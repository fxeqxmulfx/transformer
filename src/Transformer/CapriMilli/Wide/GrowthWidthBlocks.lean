module

public import Transformer.CapriMilli.Wide.GrowthExists
public import Transformer.CapriMilli.Wide.GrowthWidth

/-!
# A much wider Capri-Milli: 1800 blocks for a balanced table of any width

The table and the start are those of `experiments/capri_milli_v2/capri_milli_v2.cu`, `initial`, on a
network of `experiments/capri_milli_v3/capri_milli_v3.cu` with one pass. On a balanced table of `n`
channels, with the unit `keptSize * n` of `GrowthWidth.lean`,

* the gap is at least `3 / 4` of the unit (`Balanced.separated`);
* at the row of a token plus one scaled write no class leads another by more than `16` units
  (`Balanced.start_behind_le`);
* `log (2 classes)` is assumed to be at most `6` units, which is so for `97` classes and the
  variance `1 / n` at every `n ≥ 97` (`log_classes_le`).

A block adds `1 / √(2 blocks)` times a write, so all of them add up to `√(blocks / 2)` gaps. From
`1800` blocks on this is at least `30 * 3 / 4 = 22.5` units, more than `16 + 6`
(`Balanced.stages_loss_lt`). The number `1800` comes from these rough bounds. It is not the least
one: at `128` channels `27` blocks do (`GrowthBlocks.lean`). A block counts here as one stage with
one write, so this is the network only if `Out` is zero in every block after the first.
-/

@[expose] public section

open Transformer.Capri (rowEps)
open Transformer.Landscape.Neural (crossEntropy meanSquare rmsNorm)

namespace Transformer.CapriMilli.Wide

variable {category channel : Type*} [Fintype channel] {eps variance : ℝ}
  {raw : category → channel → ℝ}

/-- At the row of a token and one scaled write no class leads another by more than `16` units. -/
theorem Balanced.start_behind_le
    (balanced : Balanced (1 / 4 * variance) (4 * variance) (1 / 256) raw)
    (channels : 0 < Fintype.card channel) (eps_pos : 0 < eps) (variance_pos : 0 < variance)
    {scale : ℝ} (scale_nonneg : 0 ≤ scale) (scale_le : scale ≤ 1) {token : category}
    {first base : channel → ℝ} (first_le : meanSquare first ≤ 1)
    (start : ∀ index, base index = rmsNorm eps (raw token) index + scale * first index)
    (answer target : category) :
    ∑ index, base index * rmsNorm eps (raw answer) index -
        ∑ index, base index * rmsNorm eps (raw target) index ≤
      16 * (keptSize eps variance * Fintype.card channel) := by
  set size := keptSize eps variance
  have size_nonneg : 0 ≤ size := Real.sqrt_nonneg _
  set unit := size * Fintype.card channel with unit_eq
  have unit_nonneg : 0 ≤ unit := by positivity
  have row_le (row : category) : meanSquare (rmsNorm eps (raw row)) ≤ (4 * size) ^ 2 :=
    balanced.meanSquare_rmsNorm_le channels eps_pos variance_pos row
  have row_one (row : category) : meanSquare (rmsNorm eps (raw row)) ≤ 1 ^ 2 := by
    rw [one_pow]
    exact (V3.meanSquare_rmsNorm_lt eps_pos _).le
  have rows (row : category) := abs_le.1 (abs_sum_mul_le_mul channels zero_le_one (by positivity)
    (row_one token) (row_le row))
  have written (row : category) := abs_le.1 (abs_sum_mul_le_mul channels zero_le_one
    (by positivity) (first_le.trans_eq (one_pow 2).symm) (row_le row))
  have split (place : category) : ∑ index, base index * rmsNorm eps (raw place) index =
      ∑ index, rmsNorm eps (raw token) index * rmsNorm eps (raw place) index +
        scale * ∑ index, first index * rmsNorm eps (raw place) index := by
    rw [Finset.mul_sum, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun _ _ => by rw [start]; ring
  have moved (place : category) :
      |scale * ∑ index, first index * rmsNorm eps (raw place) index| ≤ 4 * unit := by
    rw [abs_mul, abs_of_nonneg scale_nonneg]
    refine (mul_le_of_le_one_left (abs_nonneg _) scale_le).trans (abs_le.2 ?_)
    constructor <;> linarith [(written place).1, (written place).2]
  rw [split, split]
  linarith [(rows answer).2, (rows target).1, (abs_le.1 (moved answer)).2,
    (abs_le.1 (moved target)).1]

/-- **`1800` blocks are enough for a balanced table of any width**, if the start is the row of a
token and one scaled write, and every stage is within `1 / (4 blocks)` of the best. -/
theorem Balanced.stages_loss_lt [Fintype category]
    (balanced : Balanced (1 / 4 * variance) (4 * variance) (1 / 256) raw)
    (channels : 0 < Fintype.card channel) (eps_pos : 0 < eps) (variance_pos : 0 < variance)
    (classes : Real.log (2 * Fintype.card category) ≤
      6 * (keptSize eps variance * Fintype.card channel))
    {blocks : ℕ} (many : 1800 ≤ blocks) {token target : category} {first : channel → ℝ}
    (first_le : meanSquare first ≤ 1) {base writes : ℕ → channel → ℝ}
    (start : ∀ index, base 0 index =
      rmsNorm eps (raw token) index + 1 / √(2 * blocks) * first index)
    (adds : ∀ stage index, base (stage + 1) index =
      base stage index + 1 / √(2 * blocks) * writes stage index)
    (near : ∀ stage < blocks, ∀ write : channel → ℝ, meanSquare write ≤ 1 →
      crossEntropy (scoresAfter (1 / √(2 * blocks)) (fun answer => rmsNorm eps (raw answer))
        (base stage) (writes stage)) target ≤
      crossEntropy (scoresAfter (1 / √(2 * blocks)) (fun answer => rmsNorm eps (raw answer))
        (base stage) write) target + 1 / (4 * blocks)) :
    crossEntropy (fun answer => ∑ index, base blocks index * rmsNorm eps (raw answer) index)
      target < Real.log 2 := by
  obtain ⟨direction, direction_le, separates⟩ :=
    balanced.separated channels eps_pos variance_pos target
  have cast_le : (1800 : ℝ) ≤ blocks := by exact_mod_cast many
  have blocks_pos : (0 : ℝ) < blocks := by linarith
  set size := keptSize eps variance
  have size_nonneg : 0 ≤ size := Real.sqrt_nonneg _
  set unit := size * Fintype.card channel with unit_eq
  have unit_nonneg : 0 ≤ unit := by positivity
  have scale_nonneg : 0 ≤ 1 / √(2 * (blocks : ℝ)) := by positivity
  have scale_le : 1 / √(2 * (blocks : ℝ)) ≤ 1 :=
    (div_le_one (by positivity)).2 (Real.one_le_sqrt.2 (by linarith))
  have steps : (30 : ℝ) ≤ √(blocks / 2) := Real.le_sqrt_of_sq_le (by linarith)
  refine Wide.stages_loss_lt (deficit := 16 * unit) (by positivity) (by positivity) (Eq.le ?_)
    separates (balanced.start_behind_le channels eps_pos variance_pos scale_nonneg scale_le
      first_le start · target) ?_ adds fun stage before => near stage before direction direction_le
  · field_simp
  · have := mul_le_mul_of_nonneg_right steps (by positivity : 0 ≤ 3 / 4 * unit)
    linarith

/-- With the variance `1 / width` the unit `keptSize * width` is at least `1` for `97` or more
channels. -/
theorem one_le_keptSize_mul {width : ℕ} (room : 97 ≤ width) :
    1 ≤ keptSize rowEps (1 / width) * width := by
  have cast_le : (97 : ℝ) ≤ width := by exact_mod_cast room
  have width_pos : (0 : ℝ) < width := by linarith
  have kept : 1 / (width : ℝ) ≤ keptSize rowEps (1 / width) := by
    refine Real.le_sqrt_of_sq_le ?_
    rw [div_pow, one_pow, rowEps, div_le_div_iff₀ (by positivity) (by positivity)]
    field_simp
    nlinarith
  calc (1 : ℝ) = 1 / width * width := by field_simp
    _ ≤ _ := mul_le_mul_of_nonneg_right kept width_pos.le

/-- So `log (2 * 97)` is at most six units. -/
theorem log_classes_le {width : ℕ} (room : 97 ≤ width) :
    Real.log (2 * (97 : ℕ)) ≤ 6 * (keptSize rowEps (1 / width) * width) := by
  have up : Real.log (2 * (97 : ℕ)) ≤ Real.log (2 ^ 8) :=
    Real.log_le_log (by norm_num) (by norm_num)
  rw [Real.log_pow] at up
  have base := Real.log_two_lt_d9
  norm_num at up base
  exact le_trans (by norm_num; linarith)
    (mul_le_mul_of_nonneg_left (one_le_keptSize_mul room) (by norm_num))

/-! The witnesses: the two unit rows of two channels, with `1800` stages that exist by
`exists_nearly_best_stages`, and `128` channels for the logarithm. -/

example : ∃ base : ℕ → Fin 2 → ℝ, crossEntropy (fun answer : Fin 2 => ∑ index,
    base 1800 index * rmsNorm (1 / 4) (Pi.single answer 1 : Fin 2 → ℝ) index) 1 < Real.log 2 := by
  obtain ⟨base, writes, start, -, adds, near⟩ := exists_nearly_best_stages
    (1 / √(2 * (1800 : ℕ))) (fun answer : Fin 2 => rmsNorm (1 / 4) (Pi.single answer 1 : Fin 2 → ℝ))
    1 (tolerance := 1 / (4 * (1800 : ℕ))) (by norm_num)
    fun index => rmsNorm (1 / 4) (Pi.single 0 1 : Fin 2 → ℝ) index + 1 / √(2 * (1800 : ℕ)) * 0
  have kept : (7 / 10 : ℝ) ≤ keptSize (1 / 4) 1 := Real.le_sqrt_of_sq_le (by norm_num)
  have logarithm := Real.log_le_sub_one_of_pos (show (0 : ℝ) < 2 * (2 : ℕ) by norm_num)
  refine ⟨base, balanced_unit_rows.stages_loss_lt two_pos (by norm_num) one_pos ?_ le_rfl
    (token := 0) (first := 0) (by simp [meanSquare]) (fun index => congrFun start index) adds
    fun stage _ => near stage⟩
  rw [Fintype.card_fin]
  norm_num at logarithm ⊢
  linarith

example (answer target : Fin 2) := balanced_unit_rows.start_behind_le two_pos (eps := 1 / 4)
  (by norm_num) one_pos (scale := 1) zero_le_one le_rfl (token := 0) (first := 0)
  (by simp [meanSquare]) (fun _ => rfl) answer target

example := log_classes_le (width := 128) (by norm_num)

end Transformer.CapriMilli.Wide
