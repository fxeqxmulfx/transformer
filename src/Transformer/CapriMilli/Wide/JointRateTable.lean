module

public import Transformer.CapriMilli.Wide.JointPaceTableLaw
public import Transformer.CapriMilli.Wide.JointRateRows

/-!
# A much wider Capri-Milli at one learning rate: a table that starts at a given level

`LevelTable level raw`: the mean squares of the rows are between `8 / 9` and `8 / 7` times
`level · eps`, with `eps` that of RMSNorm, and the squared cosines of different rows are below
`1 / 90`.

* RMSNorm of such rows gives nearly orthogonal rows of the classes (`LevelTable.evenRows`), whose
  squared length is about `level` times the number of channels.
* A Gaussian table of the variance `level · eps` is one, except with the probability `unevenBound`,
  which tends to `0` with the number of channels (`tableLaw_not_levelTable_le`).
* The condition is open (`isOpen_levelTable`).

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `initial`, which
`experiments/capri_milli_v3` shares, for the Gaussian start. The program has the variance
`1 / 128`, about `800 eps`; the level here is chosen by hand and small.
-/

@[expose] public section

open MeasureTheory
open Transformer.Capri (rowEps)
open Transformer.CapriMilli.V3 (rowEps_pos)
open Transformer.Landscape.Neural (meanSquare meanSquare_nonneg rmsNorm)

namespace Transformer.CapriMilli.Wide

/-- Rows of mean squares near `level · eps` that point different ways. -/
structure LevelTable {token channel : Type*} [Fintype channel] (level : ℝ)
    (raw : token → channel → ℝ) : Prop where
  low : ∀ row, 8 / 9 * (level * rowEps) < meanSquare (raw row)
  high : ∀ row, meanSquare (raw row) < 8 / 7 * (level * rowEps)
  apart : ∀ row other, row ≠ other →
    (raw row ⬝ᵥ raw other) ^ 2 < 1 / 90 * ((raw row ⬝ᵥ raw row) * (raw other ⬝ᵥ raw other))

variable {token channel : Type*} [Fintype channel] {raw : token → channel → ℝ} {level : ℝ}

/-- **The normalized rows of such a table are nearly orthogonal.** -/
theorem LevelTable.evenRows [Nonempty channel] (even : LevelTable level raw) (level_pos : 0 < level)
    (level_le : level ≤ 1 / 8) :
    EvenRows (4 / 5 * level * Fintype.card channel) fun row => rmsNorm rowEps (raw row) := by
  have eps_pos := rowEps_pos
  have count : (0 : ℝ) < Fintype.card channel := by exact_mod_cast Fintype.card_pos
  have total (row : token) : 0 < rowEps + meanSquare (raw row) := by
    linarith [meanSquare_nonneg (raw row)]
  have self (row : token) : rmsNorm rowEps (raw row) ⬝ᵥ rmsNorm rowEps (raw row) =
      Fintype.card channel * (meanSquare (raw row) / (rowEps + meanSquare (raw row))) := by
    rw [rmsNorm_dotProduct, Real.mul_self_sqrt (total row).le, dotProduct_self_eq_card_mul,
      mul_div_assoc]
  have upper (row : token) : rmsNorm rowEps (raw row) ⬝ᵥ rmsNorm rowEps (raw row) ≤
      8 / 7 * level * Fintype.card channel := by
    rw [self, mul_comm]
    refine mul_le_mul_of_nonneg_right ((div_le_iff₀ (total row)).2 ?_) count.le
    nlinarith [(even.high row).le, meanSquare_nonneg (raw row),
      mul_nonneg level_pos.le (meanSquare_nonneg (raw row))]
  refine ⟨fun row => ?_, fun row => (upper row).trans ?_, fun row other different => ?_⟩
  · rw [self, mul_comm (Fintype.card channel : ℝ)]
    refine mul_le_mul_of_nonneg_right ((le_div_iff₀ (total row)).2 ?_) count.le
    nlinarith [even.low row, even.high row, mul_pos level_pos eps_pos]
  · have : 0 ≤ level * Fintype.card channel := by positivity
    linarith
  · refine abs_le_of_sq_le_sq ?_ (by positivity)
    have scaled : (rmsNorm rowEps (raw row) ⬝ᵥ rmsNorm rowEps (raw other)) ^ 2 ≤ 1 / 90 *
        ((rmsNorm rowEps (raw row) ⬝ᵥ rmsNorm rowEps (raw row)) *
          (rmsNorm rowEps (raw other) ⬝ᵥ rmsNorm rowEps (raw other))) := by
      simp only [rmsNorm_dotProduct, Real.mul_self_sqrt (total _).le, div_pow, mul_pow,
        Real.sq_sqrt (total _).le]
      rw [div_mul_div_comm, mul_div_assoc']
      exact div_le_div_of_nonneg_right (even.apart row other different).le
        (mul_pos (total _) (total _)).le
    calc _ ≤ _ := scaled
      _ ≤ 1 / 90 * (8 / 7 * level * Fintype.card channel *
            (8 / 7 * level * Fintype.card channel)) :=
          mul_le_mul_of_nonneg_left (mul_le_mul (upper row) (upper other)
            (dotProduct_self_nonneg _) (by positivity)) (by norm_num)
      _ ≤ _ := by nlinarith [sq_nonneg (level * Fintype.card channel)]

/-- The condition is open. -/
theorem isOpen_levelTable [Finite token] (level : ℝ) :
    IsOpen {raw : token → channel → ℝ | LevelTable level raw} := by
  have split : {raw : token → channel → ℝ | LevelTable level raw} =
      (⋂ row, {raw | 8 / 9 * (level * rowEps) < meanSquare (raw row)}) ∩
        ((⋂ row, {raw | meanSquare (raw row) < 8 / 7 * (level * rowEps)}) ∩
          ⋂ row, ⋂ other, ⋂ _ : row ≠ other, {raw | (raw row ⬝ᵥ raw other) ^ 2 <
            1 / 90 * ((raw row ⬝ᵥ raw row) * (raw other ⬝ᵥ raw other))}) := by
    ext raw
    simp only [Set.mem_inter_iff, Set.mem_iInter]
    exact ⟨fun even => ⟨even.low, even.high, even.apart⟩, fun ⟨low, high, apart⟩ =>
      ⟨low, high, apart⟩⟩
  rw [split]
  simp only [meanSquare, dotProduct]
  exact (isOpen_iInter_of_finite fun _ => isOpen_lt (by fun_prop) (by fun_prop)).inter
    ((isOpen_iInter_of_finite fun _ => isOpen_lt (by fun_prop) (by fun_prop)).inter
      (isOpen_iInter_of_finite fun _ => isOpen_iInter_of_finite fun _ =>
        isOpen_iInter_of_finite fun _ => isOpen_lt (by fun_prop) (by fun_prop)))

/-- **A Gaussian table of this variance is a table of this level**, except with a small
probability. -/
theorem tableLaw_not_levelTable_le [Fintype token] [Nonempty channel] {variance : NNReal}
    (level_pos : 0 < level) (variance_eq : (variance : ℝ) = level * rowEps) :
    tableLaw (fun (_ : token) (_ : channel) => variance) {raw | ¬ LevelTable level raw} ≤
      unevenBound (Fintype.card token) (Fintype.card channel) := by
  have variance_pos : 0 < variance := by
    rw [← NNReal.coe_pos, variance_eq]
    exact mul_pos level_pos rowEps_pos
  have variance_real : (0 : ℝ) < variance := variance_pos
  have count : (0 : ℝ) < Fintype.card channel := by exact_mod_cast Fintype.card_pos
  have covered : {raw : token → channel → ℝ | ¬ LevelTable level raw} ⊆
      {raw | ¬ Spread (8 / 9 * variance) (1 / 100) raw} ∪
        ⋃ row, {raw | 8 / 7 * Fintype.card channel * variance ≤ ∑ index, raw row index ^ 2} := by
    intro raw uneven
    by_contra outside
    simp only [Set.mem_union, Set.mem_iUnion, not_or, not_exists, Set.mem_ofPred_eq,
      not_le, not_not] at outside
    obtain ⟨⟨long, apart⟩, short⟩ := outside
    refine uneven ⟨fun row => ?_, fun row => ?_, fun row other different => ?_⟩
    · rw [meanSquare, lt_div_iff₀ count, ← variance_eq]
      exact long row
    · rw [meanSquare, div_lt_iff₀ count, ← variance_eq]
      linarith [short row]
    · have positive (each : token) : 0 < ∑ index, raw each index ^ 2 :=
        lt_trans (by positivity) (long each)
      have near := apart row other different.symm
      have product := mul_pos (positive row) (positive other)
      simp only [dotProduct, ← sq]
      linarith
  refine (measure_mono covered).trans ((measure_union_le _ _).trans (add_le_add
    (tableLaw_not_spread_le variance_pos (by norm_num) (by norm_num) (by norm_num) (by norm_num) _)
    ?_))
  refine (measure_iUnion_fintype_le _ _).trans ((Finset.sum_le_sum fun row _ => tableLaw_long_le
    variance_pos (strength := 1 / 20) (by norm_num) (by norm_num) _ row).trans_eq ?_)
  rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]

/-! The witness: one row of one number, and the level `1 / 100`. -/

private theorem levelTable_single : LevelTable (token := Fin 1) (channel := Fin 1) (1 / 100)
    fun _ _ => √(1 / 100 * rowEps) := by
  have eps_pos := rowEps_pos
  have value : meanSquare (fun _ : Fin 1 => √(1 / 100 * rowEps)) = 1 / 100 * rowEps := by
    simp only [meanSquare, Fin.sum_univ_one, Fintype.card_fin, Nat.cast_one, div_one]
    exact Real.sq_sqrt (by positivity)
  refine ⟨fun _ => ?_, fun _ => ?_, fun row other different =>
    absurd (Subsingleton.elim row other) different⟩ <;>
  · rw [value]
    linarith

example := levelTable_single.evenRows (by norm_num) (by norm_num)

example := tableLaw_not_levelTable_le (token := Fin 1) (channel := Fin 1) (level := 1 / 100)
  (variance := ⟨1 / 100 * rowEps, by have := rowEps_pos; positivity⟩) (by norm_num) rfl

end Transformer.CapriMilli.Wide
