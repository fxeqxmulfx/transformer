module

public import Mathlib.Analysis.Complex.ExponentialBounds
public import Transformer.CapriMilli.Wide.GrowthExists
public import Transformer.CapriMilli.Wide.GrowthExplicit

/-!
# A much wider Capri-Milli: 27 blocks for 128 channels

`Spread.stages_loss_lt` puts the numbers of a spread table into `stages_loss_lt`. The rest of the
file is the arithmetic for the table of the program: `97` rows of `128` channels, whose numbers have
the variance `1 / 128`. A block counts here as one stage, which adds one write: the head of
`GrowthStart.lean` says when this is the network.

* Take `share = 1 / 4`, so cosines up to `1 / 2`, and `floor = 1 / 512`, a quarter of the mean of a
  row's mean square. A table is not spread with probability at most `1 / 900`
  (`not_spread_probability_le`): the pairs of rows give about `1 / 960` and the short rows less than
  `10 ^ (-10)`.
* With `ε = 10⁻⁵` a row keeps the part `0.9974` of its length, so the gap is at least
  `(0.997 - 0.5) * 128 = 63.6`. The largest lead at the start is at most `1.5 * 128 = 192` and
  `256 / √(2 blocks)` for the first attention, and `log (2 * 97) = 5.27`. From `27` blocks on,
  `√(blocks / 2) * 63.6` is more than the sum of the three (`enough_of_twenty_seven_le`).

The numbers `1 / 4`, `1 / 512` and the strengths of the exponentials are chosen by hand. `27` is the
least number of blocks for which this estimate works with them, not the least for which training
works.
-/

@[expose] public section

open MeasureTheory
open Transformer.Capri (Channel Row Token rowEps)
open Transformer.CapriMilli.V3
open Transformer.Landscape.Neural (crossEntropy meanSquare rmsNorm)
open Transformer.Grokking.Protocol.AdamConvergence (initialLaw)

namespace Transformer.CapriMilli.Wide

/-- **Nearly best stages on a spread table end with a loss below `log 2`**, if the start is the row
of a token and one scaled write. -/
theorem Spread.stages_loss_lt {category channel : Type*} [Fintype category] [Fintype channel]
    {eps floor share : ℝ} {raw : category → channel → ℝ} (spread : Spread floor share raw)
    (channels : 0 < Fintype.card channel) (eps_pos : 0 < eps) (floor_pos : 0 < floor)
    (share_nonneg : 0 ≤ share) (gap_nonneg : √share ≤ √(floor / (eps + floor))) {blocks : ℕ}
    (enough : (1 + √share + 2 * (1 / √(2 * blocks))) * Fintype.card channel +
      Real.log (2 * Fintype.card category) ≤
        √(blocks / 2) * ((√(floor / (eps + floor)) - √share) * Fintype.card channel))
    {token target : category} {first : channel → ℝ} (first_le : meanSquare first ≤ 1)
    {base writes : ℕ → channel → ℝ}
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
    spread.separated channels eps_pos floor_pos share_nonneg target
  refine Wide.stages_loss_lt (mul_nonneg (sub_nonneg.2 gap_nonneg) (Nat.cast_nonneg _))
    (by positivity) ?_ separates (fun answer => ?_) enough adds
    fun stage before => near stage before direction direction_le
  · rcases blocks.eq_zero_or_pos with rfl | positive
    · norm_num
    · have cast_pos : (0 : ℝ) < blocks := by exact_mod_cast positive
      field_simp
      norm_num
  · simp only [start]
    exact spread.start_deficit_le channels eps_pos share_nonneg (by positivity) first_le _ _ _

/-- The numbers of `128` channels, `97` classes and at least `27` blocks. -/
theorem enough_of_twenty_seven_le {blocks : ℕ} (many : 27 ≤ blocks) :
    √(1 / 4 : ℝ) ≤ √(1 / 512 / (rowEps + 1 / 512)) ∧
    (1 + √(1 / 4 : ℝ) + 2 * (1 / √(2 * blocks))) * (128 : ℕ) + Real.log (2 * (97 : ℕ)) ≤
      √(blocks / 2) * ((√(1 / 512 / (rowEps + 1 / 512)) - √(1 / 4)) * (128 : ℕ)) := by
  have half : √(1 / 4 : ℝ) = 1 / 2 := by
    rw [show (1 / 4 : ℝ) = (1 / 2) ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
  have ratio : (997 / 1000 : ℝ) ≤ √(1 / 512 / (rowEps + 1 / 512)) :=
    Real.le_sqrt_of_sq_le (by norm_num [rowEps])
  have cast_le : (27 : ℝ) ≤ blocks := by exact_mod_cast many
  have steps : (3674 / 1000 : ℝ) ≤ √(blocks / 2) := Real.le_sqrt_of_sq_le (by linarith)
  have double : (734 / 100 : ℝ) ≤ √(2 * blocks) := Real.le_sqrt_of_sq_le (by linarith)
  have scale : 1 / √(2 * blocks) ≤ 1 / (734 / 100 : ℝ) :=
    one_div_le_one_div_of_le (by norm_num) double
  have logarithm : Real.log (2 * (97 : ℕ)) ≤ 5546 / 1000 := by
    have up : Real.log (2 * (97 : ℕ)) ≤ Real.log (2 ^ 8) :=
      Real.log_le_log (by norm_num) (by norm_num)
    rw [Real.log_pow] at up
    have base := Real.log_two_lt_d9
    norm_num at up base ⊢
    linarith
  rw [half]
  refine ⟨by linarith, ?_⟩
  have product := mul_le_mul steps (sub_le_sub_right ratio (1 / 2)) (by norm_num)
    (Real.sqrt_nonneg _)
  push_cast
  norm_num at product scale logarithm ⊢
  linarith

/-- The probability of a table that is not spread, for `97` rows of `128` channels. -/
theorem not_spread_probability_le :
    (97 : ENNReal) * ENNReal.ofReal (shortBound (3 / 2) (1 / 4) 128) +
    97 * (97 * ENNReal.ofReal (coneBound (16 / 25) (1 / 4) 128)) ≤ 1 / 900 := by
  have short : shortBound (3 / 2) (1 / 4) 128 ≤ 1 / 10 ^ 12 := by
    have root : √(1 + 2 * (3 / 2) : ℝ) = 2 := by
      rw [show (1 + 2 * (3 / 2) : ℝ) = 2 ^ 2 by norm_num, Real.sqrt_sq zero_le_two]
    have size : Real.exp (3 / 2 * (1 / 4) * (128 : ℕ)) ≤ 3 ^ 48 := by
      rw [show (3 / 2 * (1 / 4) * (128 : ℕ) : ℝ) = (48 : ℕ) by norm_num, ← Real.exp_one_pow]
      gcongr
      linarith [Real.exp_one_lt_d9]
    rw [shortBound, root]
    calc _ ≤ (3 : ℝ) ^ 48 * 2⁻¹ ^ 128 := mul_le_mul_of_nonneg_right size (by positivity)
      _ ≤ _ := by norm_num
  have cone : coneBound (16 / 25) (1 / 4) 128 ≤ 23 / 4 * (25 / 33) ^ 64 := by
    have first : (√(1 + 2 * (16 / 25 * (1 / 4)) : ℝ))⁻¹ ^ 128 = (25 / 33) ^ 64 := by
      rw [show (128 : ℕ) = 2 * 64 by norm_num, pow_mul, inv_pow, Real.sq_sqrt (by norm_num)]
      norm_num
    have second : (√(1 - 2 * (16 / 25) / (1 + 2 * (16 / 25 * (1 / 4))) : ℝ))⁻¹ ≤ 23 / 4 := by
      rw [inv_le_comm₀ (Real.sqrt_pos.2 (by norm_num)) (by norm_num)]
      exact Real.le_sqrt_of_sq_le (by norm_num)
    rw [coneBound, first, mul_comm]
    exact mul_le_mul_of_nonneg_right second (by positivity)
  have total : 97 * shortBound (3 / 2) (1 / 4) 128 +
      97 * (97 * coneBound (16 / 25) (1 / 4) 128) ≤ 1 / 900 := by
    have power : 97 * (97 * (23 / 4 * (25 / 33 : ℝ) ^ 64)) ≤ 105 / 100000 := by norm_num
    linarith
  have short_nonneg : 0 ≤ shortBound (3 / 2) (1 / 4) 128 := by unfold shortBound; positivity
  have cone_nonneg : 0 ≤ coneBound (16 / 25) (1 / 4) 128 := by unfold coneBound; positivity
  have whole : (97 : ENNReal) = ENNReal.ofReal 97 := by norm_num
  rw [whole, ← ENNReal.ofReal_mul (by norm_num), ← ENNReal.ofReal_mul (by norm_num),
    ← ENNReal.ofReal_mul (by norm_num), ← ENNReal.ofReal_add (by positivity) (by positivity)]
  refine (ENNReal.ofReal_le_ofReal total).trans_eq ?_
  rw [ENNReal.ofReal_div_of_pos (by norm_num)]
  norm_num

/-! The witnesses: the unit rows of two channels with `32` blocks, along stages that exist by
`exists_nearly_best_stages`. -/

example : ∃ base : ℕ → Fin 2 → ℝ, crossEntropy (fun answer : Fin 2 => ∑ index,
    base 32 index * rmsNorm (1 / 4) (Pi.single answer 1 : Fin 2 → ℝ) index) 1 < Real.log 2 := by
  obtain ⟨base, writes, start, -, adds, near⟩ := exists_nearly_best_stages (1 / √(2 * (32 : ℕ)))
    (fun answer : Fin 2 => rmsNorm (1 / 4) (Pi.single answer 1 : Fin 2 → ℝ)) 1
    (tolerance := 1 / (4 * (32 : ℕ))) (by norm_num)
    fun index => rmsNorm (1 / 4) (Pi.single 0 1 : Fin 2 → ℝ) index + 1 / √(2 * (32 : ℕ)) * 0
  have ratio : (7 / 10 : ℝ) ≤ √(1 / 4 / (1 / 4 + 1 / 4)) := Real.le_sqrt_of_sq_le (by norm_num)
  have eight : √(2 * (32 : ℕ) : ℝ) = 8 := by
    rw [show (2 * (32 : ℕ) : ℝ) = 8 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
  have four : √((32 : ℕ) / 2 : ℝ) = 4 := by
    rw [show ((32 : ℕ) / 2 : ℝ) = 4 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
  have logarithm := Real.log_le_sub_one_of_pos (show (0 : ℝ) < 2 * (2 : ℕ) by norm_num)
  refine ⟨base, spread_unit_rows.stages_loss_lt two_pos (by norm_num) (by norm_num) le_rfl
    (Real.sqrt_le_sqrt (by norm_num)) ?_ (token := 0) (first := 0) (by simp [meanSquare])
    (fun index => congrFun start index) adds fun stage _ => near stage⟩
  rw [eight, four, Fintype.card_fin, Real.sqrt_zero]
  norm_num at logarithm ⊢
  norm_num at ratio
  linarith

example := enough_of_twenty_seven_le (blocks := 27) le_rfl

end Transformer.CapriMilli.Wide
