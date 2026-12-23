module

public import Transformer.CapriMilli.V3.Basic
public import Transformer.CapriMilli.Wide.GrowthPairs
public import Transformer.CapriMilli.Wide.GrowthSeparated
public import Transformer.CapriMilli.Wide.GrowthSuffice

/-!
# A much wider Capri-Milli: the gap and the start of a spread table

A spread table (`Spread`, `GrowthPairs.lean`) has no row of mean square below `floor` and no two
different rows with a squared cosine above `share`. For its rows after RMSNorm with `eps`:

* they are separated by `(√(floor / (eps + floor)) - √share) * channels` (`Spread.separated`); the
  direction of a class is its own row, scaled to mean square `1`, and the first root is the part of
  the length that a row keeps because of `eps`;
* at a stream that is the row of some token plus `scale` times a write, no class leads another by
  more than `(1 + √share + 2 * scale) * channels` (`Spread.start_deficit_le`).

The second number replaces the `4 * channels` of `start_deficit_le`, which knows only the size of
the stream. For the network the token is `c`, the third number of the question `(a, b, c)`, and the
write is that of the first attention.
-/

@[expose] public section

open Transformer.Landscape.Neural (crossEntropy meanSquare meanSquare_nonneg rmsNorm)

namespace Transformer.CapriMilli.Wide

variable {category channel : Type*} [Fintype channel] {eps floor share : ℝ}
  {raw : category → channel → ℝ}

/-- The product of two normalized rows. -/
theorem sum_rmsNorm_mul_rmsNorm (firstEps secondEps : ℝ) (first second : channel → ℝ) :
    ∑ index, rmsNorm firstEps first index * rmsNorm secondEps second index =
      (∑ index, first index * second index) /
        (√(firstEps + meanSquare first) * √(secondEps + meanSquare second)) := by
  simp only [rmsNorm, div_mul_div_comm, ← Finset.sum_div]

/-- Rows with a squared cosine of at most `share` have, once normalized, a product of at most
`√share` times the number of channels. -/
theorem abs_sum_rmsNorm_mul_le (channels : 0 < Fintype.card channel) {firstEps secondEps : ℝ}
    (firstEps_nonneg : 0 ≤ firstEps) (secondEps_nonneg : 0 ≤ secondEps)
    {first second : channel → ℝ} (first_pos : 0 < firstEps + meanSquare first)
    (second_pos : 0 < secondEps + meanSquare second) (share_nonneg : 0 ≤ share)
    (apart : (∑ index, first index * second index) ^ 2 ≤
      share * ((∑ index, first index ^ 2) * ∑ index, second index ^ 2)) :
    |∑ index, rmsNorm firstEps first index * rmsNorm secondEps second index| ≤
      √share * Fintype.card channel := by
  refine abs_le_of_sq_le_sq ?_ (by positivity)
  rw [sum_rmsNorm_mul_rmsNorm, div_pow, mul_pow, mul_pow, Real.sq_sqrt first_pos.le,
    Real.sq_sqrt second_pos.le, Real.sq_sqrt share_nonneg, div_le_iff₀ (by positivity)]
  rw [sum_sq_eq_meanSquare_mul channels, sum_sq_eq_meanSquare_mul channels] at apart
  calc _ ≤ share * Fintype.card channel ^ 2 * (meanSquare first * meanSquare second) :=
        apart.trans_eq (by ring)
    _ ≤ _ := mul_le_mul_of_nonneg_left (mul_le_mul (by linarith) (by linarith)
        (meanSquare_nonneg _) first_pos.le) (by positivity)

/-- The product of a row of mean square exactly `1` with the normalized form of the same row. -/
theorem le_sum_rmsNorm_zero_mul (channels : 0 < Fintype.card channel) (eps_pos : 0 < eps)
    (floor_pos : 0 < floor) {row : channel → ℝ} (long : floor < meanSquare row) :
    √(floor / (eps + floor)) * Fintype.card channel ≤
      ∑ index, rmsNorm 0 row index * rmsNorm eps row index := by
  have size_pos := floor_pos.trans long
  have ratio : floor / (eps + floor) ≤ meanSquare row / (eps + meanSquare row) := by
    rw [div_le_div_iff₀ (by positivity) (by positivity)]
    nlinarith
  have value : ∑ index, rmsNorm 0 row index * rmsNorm eps row index =
      √(meanSquare row / (eps + meanSquare row)) * Fintype.card channel := by
    simp only [sum_rmsNorm_mul_rmsNorm, ← sq, sum_sq_eq_meanSquare_mul channels, zero_add]
    rw [Real.sqrt_div size_pos.le, div_mul_eq_mul_div,
      div_eq_div_iff (by positivity) (by positivity)]
    nth_rw 1 [← Real.mul_self_sqrt size_pos.le]
    ring
  rw [value]
  exact mul_le_mul_of_nonneg_right (Real.sqrt_le_sqrt ratio) (Nat.cast_nonneg _)

theorem Spread.floor_lt_meanSquare (spread : Spread floor share raw)
    (channels : 0 < Fintype.card channel) (row : category) : floor < meanSquare (raw row) := by
  have long := spread.1 row
  rwa [sum_sq_eq_meanSquare_mul channels,
    mul_lt_mul_iff_left₀ (by exact_mod_cast channels)] at long

/-- **A spread table is separated**: along the row of the class, scaled to mean square `1`, the gap
is at least `(√(floor / (eps + floor)) - √share) * channels`. -/
theorem Spread.separated (spread : Spread floor share raw) (channels : 0 < Fintype.card channel)
    (eps_pos : 0 < eps) (floor_pos : 0 < floor) (share_nonneg : 0 ≤ share) :
    Separated ((√(floor / (eps + floor)) - √share) * Fintype.card channel)
      fun answer => rmsNorm eps (raw answer) := by
  intro target
  have long := spread.floor_lt_meanSquare channels target
  refine ⟨rmsNorm 0 (raw target), Eq.le ?_, fun answer other => ?_⟩
  · have size_pos := floor_pos.trans long
    simp only [meanSquare, rmsNorm, div_pow, ← Finset.sum_div, zero_add] at size_pos ⊢
    rw [Real.sq_sqrt size_pos.le, div_right_comm, div_self size_pos.ne']
  · have own := le_sum_rmsNorm_zero_mul channels eps_pos floor_pos long
    have cross := (abs_le.1 (abs_sum_rmsNorm_mul_le channels le_rfl eps_pos.le
      (first := raw target) (second := raw answer) (by linarith)
      (by linarith [meanSquare_nonneg (raw answer)]) share_nonneg
        (spread.2 target answer other))).2
    simp only [mul_sub, Finset.sum_sub_distrib]
    linarith

/-- Two rows of mean square at most `1` have a product of at most the number of channels. -/
theorem abs_sum_mul_le (channels : 0 < Fintype.card channel) {first second : channel → ℝ}
    (first_le : meanSquare first ≤ 1) (second_le : meanSquare second ≤ 1) :
    |∑ index, first index * second index| ≤ Fintype.card channel := by
  have count_pos : (0 : ℝ) < Fintype.card channel := by exact_mod_cast channels
  have squares := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ first second
  rw [sum_sq_eq_meanSquare_mul channels, sum_sq_eq_meanSquare_mul channels] at squares
  refine abs_le_of_sq_le_sq (squares.trans ?_) count_pos.le
  have := mul_le_mul first_le second_le (meanSquare_nonneg _) zero_le_one
  nlinarith [sq_nonneg (Fintype.card channel : ℝ)]

/-- **The start is the row of a token and one scaled write.** On a spread table no class leads
another at it by more than `(1 + √share + 2 * scale) * channels`. -/
theorem Spread.start_deficit_le (spread : Spread floor share raw)
    (channels : 0 < Fintype.card channel) (eps_pos : 0 < eps) (share_nonneg : 0 ≤ share)
    {scale : ℝ} (scale_nonneg : 0 ≤ scale) {write : channel → ℝ} (write_le : meanSquare write ≤ 1)
    (token answer target : category) :
    ∑ index, (rmsNorm eps (raw token) index + scale * write index) *
        rmsNorm eps (raw answer) index -
      ∑ index, (rmsNorm eps (raw token) index + scale * write index) *
        rmsNorm eps (raw target) index ≤ (1 + √share + 2 * scale) * Fintype.card channel := by
  have row_le (place : category) : meanSquare (rmsNorm eps (raw place)) ≤ 1 :=
    (V3.meanSquare_rmsNorm_lt eps_pos _).le
  have small (first second : category) (other : second ≠ first) :=
    abs_le.1 (abs_sum_rmsNorm_mul_le channels eps_pos.le eps_pos.le
      (Landscape.Neural.rmsNorm_radicand_pos eps_pos (raw first))
      (Landscape.Neural.rmsNorm_radicand_pos eps_pos (raw second)) share_nonneg
        (spread.2 first second other))
  have written (place : category) := abs_le.1 (abs_sum_mul_le channels write_le (row_le place))
  have room : 0 ≤ √share * Fintype.card channel := by positivity
  have rows : ∑ index, rmsNorm eps (raw token) index * rmsNorm eps (raw answer) index -
      ∑ index, rmsNorm eps (raw token) index * rmsNorm eps (raw target) index ≤
        (1 + √share) * Fintype.card channel := by
    have largest := abs_le.1 (abs_sum_mul_le channels (row_le token) (row_le answer))
    rcases eq_or_ne target token with rfl | elsewhere
    · have own : 0 ≤ ∑ index, rmsNorm eps (raw target) index * rmsNorm eps (raw target) index :=
        Finset.sum_nonneg fun _ _ => mul_self_nonneg _
      linarith
    · linarith [(small token target elsewhere).1]
  have writes := mul_le_mul_of_nonneg_left
    (sub_le_sub (written answer).2 (written target).1) scale_nonneg
  have split (place : category) : ∑ index, (rmsNorm eps (raw token) index + scale * write index) *
      rmsNorm eps (raw place) index =
      ∑ index, rmsNorm eps (raw token) index * rmsNorm eps (raw place) index +
        scale * ∑ index, write index * rmsNorm eps (raw place) index := by
    rw [Finset.mul_sum, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun _ _ => by ring
  rw [split, split]
  linarith

/-! The witnesses: the two unit rows of two channels. -/

/-- The two unit rows of two channels are spread: their mean squares are `1 / 2` and their cosine is
`0`. -/
theorem spread_unit_rows :
    Spread (1 / 4) 0 fun row : Fin 2 => (Pi.single row 1 : Fin 2 → ℝ) := by
  constructor
  · intro row
    fin_cases row <;> simp <;> norm_num
  · intro row other different
    fin_cases row <;> fin_cases other <;> simp_all

example := abs_sum_rmsNorm_mul_le (channel := Fin 2) two_pos (firstEps := 1) (secondEps := 1)
  zero_le_one zero_le_one (Landscape.Neural.rmsNorm_radicand_pos one_pos _)
  (Landscape.Neural.rmsNorm_radicand_pos one_pos _) le_rfl
  (spread_unit_rows.2 0 1 (by decide))

example := spread_unit_rows.floor_lt_meanSquare two_pos 0

example := le_sum_rmsNorm_zero_mul (channel := Fin 2) two_pos (one_pos (α := ℝ))
  (by norm_num : (0 : ℝ) < 1 / 4) (spread_unit_rows.floor_lt_meanSquare two_pos 0)

example := spread_unit_rows.separated two_pos (one_pos (α := ℝ)) (by norm_num) le_rfl

example := abs_sum_mul_le (channel := Fin 2) (first := 0) (second := 0) two_pos
  (by simp [meanSquare]) (by simp [meanSquare])

example := spread_unit_rows.start_deficit_le two_pos (one_pos (α := ℝ)) le_rfl zero_le_one
  (write := 0) (by simp [meanSquare]) 0 1 0

end Transformer.CapriMilli.Wide
