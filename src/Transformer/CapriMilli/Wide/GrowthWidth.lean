module

public import Transformer.CapriMilli.Wide.GrowthExplicit
public import Transformer.CapriMilli.Wide.GrowthLong

/-!
# A much wider Capri-Milli: the gap of a balanced table of any width

`Spread.separated` (`GrowthExplicit.lean`) gives the gap `(√(floor / (eps + floor)) - √share) *
channels`. The table of `experiments/capri_milli_v2/capri_milli_v2.cu`, `initial`, has the variance
`1 / width`, and the `ε` of its RMSNorm is `10⁻⁵`. So for widths far above `10⁵` the first root is
small, and for a fixed `share` that gap is negative. Here the products of different rows are
measured in the same unit as the product of a row with itself.

Let `keptSize eps variance = √(variance / 4 / (eps + variance / 4))`, the part of its length that a
row of mean square `variance / 4` keeps. On a balanced table (`GrowthLong.lean`) every row has at
least this mean square, and every normalized row has a root mean square of at most `4 * keptSize`
(`Balanced.meanSquare_rmsNorm_le`). Along the row of the class, scaled to mean square `1`, the gap
is at least `3 / 4 * keptSize * channels` (`Balanced.separated`). `GrowthWidthBlocks.lean` compares
it with the lead of a wrong class at the start.
-/

@[expose] public section

open Transformer.Landscape.Neural (crossEntropy meanSquare meanSquare_nonneg rmsNorm)

namespace Transformer.CapriMilli.Wide

variable {category channel : Type*} [Fintype channel] {eps : ℝ}

/-- The mean square of a normalized row. -/
theorem meanSquare_rmsNorm {row : channel → ℝ} (radicand_pos : 0 < eps + meanSquare row) :
    meanSquare (rmsNorm eps row) = meanSquare row / (eps + meanSquare row) := by
  simp only [meanSquare, rmsNorm, div_pow, ← Finset.sum_div]
  rw [Real.sq_sqrt (by simpa only [meanSquare] using radicand_pos.le), div_right_comm]

/-- The product of two rows with given bounds of their root mean squares. -/
theorem abs_sum_mul_le_mul (channels : 0 < Fintype.card channel) {first second : channel → ℝ}
    {firstSize secondSize : ℝ} (firstSize_nonneg : 0 ≤ firstSize)
    (secondSize_nonneg : 0 ≤ secondSize) (first_le : meanSquare first ≤ firstSize ^ 2)
    (second_le : meanSquare second ≤ secondSize ^ 2) :
    |∑ index, first index * second index| ≤ firstSize * secondSize * Fintype.card channel := by
  have squares := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ first second
  rw [sum_sq_eq_meanSquare_mul channels, sum_sq_eq_meanSquare_mul channels] at squares
  refine abs_le_of_sq_le_sq (squares.trans ?_) (by positivity)
  calc _ = meanSquare first * meanSquare second * (Fintype.card channel : ℝ) ^ 2 := by ring
    _ ≤ firstSize ^ 2 * secondSize ^ 2 * (Fintype.card channel : ℝ) ^ 2 := by
        gcongr
        exact meanSquare_nonneg _
    _ = _ := by ring

/-- The part of the length that a row of mean square `variance / 4` keeps in RMSNorm. -/
noncomputable def keptSize (eps variance : ℝ) : ℝ :=
  √(1 / 4 * variance / (eps + 1 / 4 * variance))

variable {variance : ℝ} {raw : category → channel → ℝ}

/-- The normalized rows of a balanced table are not long, in units of `keptSize`. -/
theorem Balanced.meanSquare_rmsNorm_le
    (balanced : Balanced (1 / 4 * variance) (4 * variance) (1 / 256) raw)
    (channels : 0 < Fintype.card channel) (eps_pos : 0 < eps) (variance_pos : 0 < variance)
    (row : category) : meanSquare (rmsNorm eps (raw row)) ≤ (4 * keptSize eps variance) ^ 2 := by
  have long := balanced.2 row
  rw [sum_sq_eq_meanSquare_mul channels, mul_lt_mul_iff_left₀ (by exact_mod_cast channels)] at long
  have radicand := Landscape.Neural.rmsNorm_radicand_pos eps_pos (raw row)
  have size_nonneg := meanSquare_nonneg (raw row)
  rw [meanSquare_rmsNorm radicand, mul_pow, keptSize, Real.sq_sqrt (by positivity),
    mul_div_assoc', div_le_div_iff₀ radicand (by positivity)]
  nlinarith [mul_nonneg size_nonneg variance_pos.le]

/-- **A balanced table is separated**, with a gap in units of `keptSize`: along the row of the
class, scaled to mean square `1`. -/
theorem Balanced.separated (balanced : Balanced (1 / 4 * variance) (4 * variance) (1 / 256) raw)
    (channels : 0 < Fintype.card channel) (eps_pos : 0 < eps) (variance_pos : 0 < variance) :
    Separated (3 / 4 * (keptSize eps variance * Fintype.card channel))
      fun answer => rmsNorm eps (raw answer) := by
  intro target
  have positive (row : category) : 0 < meanSquare (raw row) :=
    (by positivity : (0 : ℝ) < 1 / 4 * variance).trans
      (balanced.1.floor_lt_meanSquare channels row)
  have radicand (row : category) : 0 < 0 + meanSquare (raw row) := by
    rw [zero_add]
    exact positive row
  refine ⟨rmsNorm 0 (raw target), Eq.le ?_, fun answer other => ?_⟩
  · rw [meanSquare_rmsNorm (radicand target), zero_add, div_self (positive target).ne']
  · have own := le_sum_rmsNorm_zero_mul channels eps_pos (by positivity)
      (balanced.1.floor_lt_meanSquare channels target)
    have cosine := abs_sum_rmsNorm_mul_le channels le_rfl le_rfl (radicand target)
      (radicand answer) (by norm_num) (balanced.1.2 target answer other)
    rw [show √(1 / 256 : ℝ) = 1 / 16 by
      rw [show (1 / 256 : ℝ) = (1 / 16) ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]] at cosine
    set kept := √(meanSquare (rmsNorm eps (raw answer)))
    have kept_le : kept ≤ 4 * keptSize eps variance :=
      Real.sqrt_le_iff.2 ⟨mul_nonneg (by norm_num) (Real.sqrt_nonneg _),
        balanced.meanSquare_rmsNorm_le channels eps_pos variance_pos answer⟩
    have shorter (index : channel) :
        rmsNorm eps (raw answer) index = kept * rmsNorm 0 (raw answer) index := by
      simp only [kept]
      rw [meanSquare_rmsNorm (Landscape.Neural.rmsNorm_radicand_pos eps_pos _),
        Real.sqrt_div (positive answer).le, rmsNorm, rmsNorm, zero_add]
      have := Real.sqrt_pos.2 (positive answer)
      field_simp
    have cross : ∑ index, rmsNorm 0 (raw target) index * rmsNorm eps (raw answer) index ≤
        1 / 4 * (keptSize eps variance * Fintype.card channel) := by
      calc _ = kept * ∑ index, rmsNorm 0 (raw target) index * rmsNorm 0 (raw answer) index := by
            rw [Finset.mul_sum]
            exact Finset.sum_congr rfl fun index _ => by rw [shorter]; ring
        _ ≤ kept * (1 / 16 * Fintype.card channel) :=
            mul_le_mul_of_nonneg_left (abs_le.1 cosine).2 (Real.sqrt_nonneg _)
        _ ≤ 4 * keptSize eps variance * (1 / 16 * Fintype.card channel) :=
            mul_le_mul_of_nonneg_right kept_le (by positivity)
        _ = _ := by ring
    simp only [mul_sub, Finset.sum_sub_distrib]
    simp only [keptSize] at cross ⊢
    linarith

/-! The witnesses, on two channels. -/

/-- The two unit rows of two channels are balanced for the variance `1`. -/
theorem balanced_unit_rows : Balanced (1 / 4 * 1) (4 * 1) (1 / 256)
    fun row : Fin 2 => (Pi.single row 1 : Fin 2 → ℝ) := by
  refine ⟨⟨fun row => ?_, fun row other different => ?_⟩, fun row => ?_⟩
  · fin_cases row <;> simp <;> norm_num
  · fin_cases row <;> fin_cases other <;> simp_all
  · fin_cases row <;> simp <;> norm_num

example := meanSquare_rmsNorm (eps := 1) (row := (1 : Fin 2 → ℝ))
  (Landscape.Neural.rmsNorm_radicand_pos one_pos _)

example := abs_sum_mul_le_mul (channel := Fin 2) (first := 0) (second := 0) two_pos zero_le_one
  zero_le_one (by simp [meanSquare]) (by simp [meanSquare])

example := balanced_unit_rows.meanSquare_rmsNorm_le two_pos (one_pos (α := ℝ)) one_pos 0

example := balanced_unit_rows.separated two_pos (one_pos (α := ℝ)) one_pos

end Transformer.CapriMilli.Wide
