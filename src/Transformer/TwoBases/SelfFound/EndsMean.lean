module

public import Transformer.TwoBases.SelfFound.EndsDeterminant
public import Transformer.TwoBases.SelfFound.SizeQuotientWaves

/-!
# The mean of the tables of several waves

Source: the question below which loss a run on `a / b + c` modulo 97 must end with Dirichlet
characters (`EndsMain`).

* `meanTable`: the mean of the tables of several waves. A table counts by the inverse cube of the
  strength of its reader, for this sum is what the first layer has to make (`EndsNear`).
* `frobeniusSq_one_sub_meanTable_le`: the tables miss the identity by at least what their mean does.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix
open Transformer.Grokking.FlatSpectrum
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97

variable {waves : Finset (ZMod 97)ˣ} (table : waves → Matrix (ZMod 97)ˣ (ZMod 97)ˣ ℂ)
  (strength : waves → ℝ)

/-- The sum of the inverse cubes of the strengths. -/
noncomputable def thinness : ℝ := ∑ r, (strength r ^ 3)⁻¹

/-- The mean of the tables, with the inverse cubes of the strengths as weights. -/
noncomputable def meanTable : Matrix (ZMod 97)ˣ (ZMod 97)ˣ ℂ :=
  ((thinness strength : ℝ) : ℂ)⁻¹ • ∑ r, (((strength r ^ 3)⁻¹ : ℝ) : ℂ) • table r

/-- The strength that all readers would have if they had the same one with this thinness. -/
noncomputable def meanStrength : ℝ := (waves.card / thinness strength) ^ (1 / 3 : ℝ)

variable {table strength}

lemma thinness_pos [Nonempty waves] (strength_pos : ∀ r, 0 < strength r) :
    0 < thinness strength :=
  sum_pos (fun r _ => inv_pos.mpr (pow_pos (strength_pos r) 3)) univ_nonempty

lemma card_waves_pos [Nonempty waves] : (0 : ℝ) < waves.card := by
  rw [← Fintype.card_coe]
  exact Nat.cast_pos.mpr Fintype.card_pos

lemma meanStrength_cube [Nonempty waves] (strength_pos : ∀ r, 0 < strength r) :
    meanStrength strength ^ 3 = waves.card / thinness strength := by
  rw [meanStrength, ← Real.rpow_natCast, ← Real.rpow_mul (div_nonneg card_waves_pos.le
    (thinness_pos strength_pos).le)]
  norm_num

lemma meanStrength_pos [Nonempty waves] (strength_pos : ∀ r, 0 < strength r) :
    0 < meanStrength strength :=
  Real.rpow_pos_of_pos (div_pos card_waves_pos (thinness_pos strength_pos)) _

/-- How much more of the mean a reader has than an equal share. -/
noncomputable def evenShare (strength : waves → ℝ) (r : waves) : ℝ :=
  waves.card / thinness strength * (strength r ^ 3)⁻¹

lemma sum_evenShare [Nonempty waves] (strength_pos : ∀ r, 0 < strength r) :
    ∑ r, evenShare strength r = waves.card := by
  simp only [evenShare, ← mul_sum]
  exact div_mul_cancel₀ _ (thinness_pos strength_pos).ne'

/-- **The mean table is nearer to the identity than the tables are**, up to the unevenness of the
shares. -/
lemma frobeniusSq_one_sub_meanTable_le [Nonempty waves] (strength_pos : ∀ r, 0 < strength r) :
    (waves.card - ∑ r, (evenShare strength r - 1) ^ 2) *
      frobeniusSq (1 - meanTable table strength) ≤ ∑ r, frobeniusSq (1 - table r) := by
  have thin := thinness_pos strength_pos
  have card_pos := card_waves_pos (waves := waves)
  set uneven := ∑ r, (evenShare strength r - 1) ^ 2 with huneven
  have uneven_nonneg : 0 ≤ uneven := sum_nonneg fun _ _ => sq_nonneg _
  have total := sum_evenShare strength_pos
  have squares : ∑ r, (evenShare strength r / waves.card) ^ 2 =
      (waves.card + uneven) / waves.card ^ 2 := by
    have expand : uneven = ∑ r, evenShare strength r ^ 2 - waves.card := by
      have term (r : waves) : (evenShare strength r - 1) ^ 2 =
          evenShare strength r ^ 2 - 2 * evenShare strength r + 1 := by ring
      simp only [huneven, term, sum_add_distrib, sum_sub_distrib, ← mul_sum, total, sum_const,
        card_univ, Fintype.card_coe, nsmul_eq_mul, mul_one]
      ring
    simp only [div_pow, ← sum_div]
    rw [expand]
    ring
  have mean : 1 - meanTable table strength =
      ∑ r, ((evenShare strength r / waves.card : ℝ) : ℂ) • (1 - table r) := by
    have one : ∑ r, ((evenShare strength r / waves.card : ℝ) : ℂ) = 1 := by
      rw [← Complex.ofReal_sum, ← sum_div, total, div_self card_pos.ne', Complex.ofReal_one]
    simp only [smul_sub, sum_sub_distrib, ← sum_smul, one, one_smul, meanTable, smul_sum,
      smul_smul]
    congr 1
    refine sum_congr rfl fun r _ => ?_
    congr 1
    rw [← Complex.ofReal_inv, ← Complex.ofReal_mul]
    congr 1
    rw [evenShare]
    field_simp
  have schwarz : frobeniusSq (1 - meanTable table strength) ≤
      (waves.card + uneven) / waves.card ^ 2 * ∑ r, frobeniusSq (1 - table r) := by
    rw [mean, ← squares]
    have entry (i j : (ZMod 97)ˣ) :
        ‖(∑ r, ((evenShare strength r / waves.card : ℝ) : ℂ) • (1 - table r)) i j‖ ^ 2 ≤
          (∑ r, (evenShare strength r / waves.card) ^ 2) * ∑ r, ‖(1 - table r) i j‖ ^ 2 := by
      rw [Matrix.sum_apply]
      refine le_trans (pow_le_pow_left₀ (norm_nonneg _) (norm_sum_le _ _) 2) ?_
      simp only [Matrix.smul_apply, smul_eq_mul, norm_mul, Complex.norm_real, Real.norm_eq_abs]
      refine (sum_mul_sq_le_sq_mul_sq univ (fun r => |evenShare strength r / waves.card|)
        fun r => ‖(1 - table r) i j‖).trans_eq ?_
      simp only [sq_abs]
    refine (sum_le_sum fun i _ => sum_le_sum fun j _ => entry i j).trans_eq ?_
    simp only [← mul_sum, frobeniusSq]
    exact congrArg _ ((sum_congr rfl fun i _ => sum_comm).trans sum_comm)
  have nonneg : 0 ≤ ∑ r, frobeniusSq (1 - table r) := sum_nonneg fun _ _ => frobeniusSq_nonneg _
  rcases le_or_gt (waves.card - uneven : ℝ) 0 with negative | positive
  · exact (mul_nonpos_of_nonpos_of_nonneg negative (frobeniusSq_nonneg _)).trans nonneg
  · refine (mul_le_mul_of_nonneg_left schwarz positive.le).trans ?_
    rw [← mul_assoc]
    refine mul_le_of_le_one_left nonneg ?_
    rw [← mul_div_assoc, div_le_one (pow_pos card_pos 2)]
    nlinarith [sq_nonneg uneven]

end Transformer.TwoBases.SelfFound
