module

public import Transformer.TwoBases.TablePrice.DecayTurn

/-!
# A clock of a few loud waves, in the plain weight decay

Source: `experiments/capri_milli_convergence/task.md`, hypothesis E. A clock need not use every
wave. Let `waves` be some characters of `G`, none trivial, and let
`∑ (1 - Re (wave d)) ≥ gap` at every distance `d ≠ 0` from the answer. The clock of these waves,
each at the volume `1 / gap`, leads by `1` at every pair.

* `exists_clock_of_waves`: with complex weights it needs one unit for a wave and the weight decay
  `3 · count · (√|G| ^ 3 / gap) ^ (2/3)`.
* `exists_real_clock_of_waves`: with real weights it needs three units for a wave (`sum_turned`) and
  the weight decay `9 · count · (4 / 3 · √(|G| / 2) ^ 3 / gap) ^ (2/3)`.

`EightWaves.lean` has eight waves modulo 97 that need less than all 96 do.
-/

@[expose] public section

namespace Transformer.TwoBases.TablePrice

open Finset
open scoped ComplexConjugate
open Transformer.TwoBases.SelfFound

/-- The third roots of one. -/
noncomputable def thirdRoot (turn : Fin 3) : ℂ :=
  ![1, ⟨-1 / 2, √3 / 2⟩, ⟨-1 / 2, -(√3 / 2)⟩] turn

lemma norm_thirdRoot (turn : Fin 3) : ‖thirdRoot turn‖ = 1 := by
  have three : √(3 : ℝ) * √3 = 3 := Real.mul_self_sqrt (by norm_num)
  rw [← sq_eq_sq₀ (norm_nonneg _) zero_le_one, ← Complex.normSq_eq_norm_sq, Complex.normSq_apply]
  fin_cases turn <;> simp [thirdRoot] <;> linear_combination (1 / 4) * three

/-- **The real part of a product in three products of real parts.** -/
lemma sum_turned (first second third : ℂ) :
    ∑ turn, (thirdRoot turn * first).re * (thirdRoot turn * second).re *
      (thirdRoot turn * third).re = 3 / 4 * (first * second * third).re := by
  have three : √(3 : ℝ) * √3 = 3 := Real.mul_self_sqrt (by norm_num)
  simp only [Fin.sum_univ_three, thirdRoot, Matrix.cons_val_zero, Matrix.cons_val_one,
    Matrix.cons_val, Complex.mul_re, Complex.mul_im, Complex.one_re, Complex.one_im, one_mul,
    zero_mul, sub_zero]
  linear_combination (-(1 / 4) * (first.re * second.im * third.im +
    first.im * second.re * third.im + first.im * second.im * third.re)) * three

variable {G : Type*} [AddCommGroup G] [Fintype G]

/-- The squares of the real part of a turned character that is not real sum to `|G| / 2`. -/
lemma sum_turned_sq (odd : Odd (Fintype.card G)) {character : AddChar G ℂ}
    (nontrivial : character ≠ 0) {factor : ℂ} (unit : ‖factor‖ = 1) :
    ∑ x, (factor * character x).re ^ 2 = (Fintype.card G : ℝ) / 2 := by
  have double_ne : character + character ≠ 0 := fun zero =>
    neg_ne_of_odd odd nontrivial (neg_eq_of_add_eq_zero_left zero)
  have double : ∑ x, (factor ^ 2 * character x ^ 2).re = 0 := by
    rw [← Complex.re_sum, ← mul_sum, sum_congr rfl fun x _ =>
      show character x ^ 2 = (character + character) x by rw [AddChar.add_apply, sq],
      AddChar.sum_eq_zero_iff_ne_zero.mpr double_ne, mul_zero, Complex.zero_re]
  have term : ∀ x, (factor * character x).re ^ 2 =
      1 / 2 + 1 / 2 * (factor ^ 2 * character x ^ 2).re := fun x => by
    have one : (factor * character x).re * (factor * character x).re +
        (factor * character x).im * (factor * character x).im = 1 := by
      rw [← Complex.normSq_apply, Complex.normSq_eq_norm_sq, norm_mul, unit, AddChar.norm_apply,
        one_mul, one_pow]
    rw [← mul_pow, sq (factor * character x), Complex.mul_re (factor * character x)]
    linear_combination (1 / 2) * one
  simp only [term, sum_add_distrib, ← mul_sum, double, sum_const, card_univ, nsmul_eq_mul]
  ring

/-- The size of a turned character, with a factor. -/
lemma size_turned (odd : Odd (Fintype.card G)) {character : AddChar G ℂ}
    (nontrivial : character ≠ 0) {factor : ℂ} (unit : ‖factor‖ = 1) {volume : ℝ}
    (nonneg : 0 ≤ volume) :
    size (fun x => ((volume * (factor * character x).re : ℝ) : ℂ)) =
      volume * √(Fintype.card G / 2 : ℝ) := by
  simp only [size, Complex.norm_real, Real.norm_eq_abs, sq_abs, mul_pow, ← mul_sum]
  rw [sum_turned_sq odd nontrivial unit, Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq nonneg]

variable {ι : Type*} [Fintype ι] {waves : ι → AddChar G ℂ} {gap : ℝ}

omit [Fintype G] in
/-- Scores that are the real parts of the waves at the volume `1 / gap` lead by `1`. -/
lemma leads_of_waves [Fintype G] (gap_pos : 0 < gap)
    (gap_le : ∀ distance, distance ≠ 0 → gap ≤ ∑ i, (1 - (waves i distance).re)) {layer : Layer G}
    (value : ∀ x c q, (layer.scores x c q).re = gap⁻¹ * ∑ i, (waves i (q - x - c)).re) :
    layer.Leads univ := fun pair _ answer wrong => by
  have h := gap_le (answer - pair.1 - pair.2) fun zero => wrong (sub_sub_eq_zero.mp zero)
  rw [sum_sub_distrib] at h
  have here : ∑ i, (waves i (pair.1 + pair.2 - pair.1 - pair.2)).re = ∑ _i : ι, (1 : ℝ) := by
    simp
  rw [value, value, here]
  have one : gap⁻¹ * gap = 1 := inv_mul_cancel₀ gap_pos.ne'
  nlinarith [inv_pos.mpr gap_pos]

/-- **A clock of a few waves with complex weights**, one unit for each wave. -/
theorem exists_clock_of_waves (gap_pos : 0 < gap)
    (gap_le : ∀ distance, distance ≠ 0 → gap ≤ ∑ i, (1 - (waves i distance).re)) :
    ∃ layer : Layer G, layer.Leads univ ∧ layer.IsClock ∧ layer.decay =
      3 * (Fintype.card ι * (√(Fintype.card G : ℝ) ^ 3 / gap) ^ (2 / 3 : ℝ)) := by
  set start : Layer G := .ofUnits (k := ι) (fun i x => conj (waves i x))
    (fun i c => conj (waves i c)) fun i q => ((gap⁻¹ : ℝ) : ℂ) * waves i q with start_def
  have value : ∀ x c q, start.scores x c q = ((gap⁻¹ : ℝ) : ℂ) * ∑ i, waves i (q - x - c) :=
    fun x c q => by
      rw [start_def, Layer.scores_ofUnits, mul_sum]
      refine sum_congr rfl fun i _ => ?_
      rw [sub_eq_add_neg, sub_eq_add_neg, AddChar.map_add_eq_mul, AddChar.map_add_eq_mul,
        AddChar.map_neg_eq_conj, AddChar.map_neg_eq_conj]
      ring
  obtain ⟨layer, leads, clock, -, decay⟩ := exists_balanced_clock (layer := start)
    (leads_of_waves gap_pos gap_le fun x c q => by
      rw [value, Complex.re_ofReal_mul, Complex.re_sum])
    ⟨fun distance => ((gap⁻¹ : ℝ) : ℂ) * ∑ i, waves i distance, value⟩
  refine ⟨layer, leads, clock, decay.trans ?_⟩
  have unit : ∀ i, size (fun x => conj (waves i x)) * size (fun c => conj (waves i c)) *
      size (fun q => ((gap⁻¹ : ℝ) : ℂ) * waves i q) = √(Fintype.card G : ℝ) ^ 3 / gap := fun i => by
    have plain : size (fun x => conj (waves i x)) = √(Fintype.card G : ℝ) := by simp [size]
    have written : size (fun q => ((gap⁻¹ : ℝ) : ℂ) * waves i q) =
        gap⁻¹ * √(Fintype.card G : ℝ) := by
      rw [Layer.smul_size _ (inv_pos.mpr gap_pos).le]
      simp [size]
    rw [plain, written]
    ring
  rw [start_def, Layer.rootSum_ofUnits,
    sum_congr rfl fun i _ => congrArg (· ^ (2 / 3 : ℝ)) (unit i), sum_const, card_univ,
    nsmul_eq_mul]

/-- **A clock of a few waves with real weights**, three units for each wave. -/
theorem exists_real_clock_of_waves (odd : Odd (Fintype.card G)) (nontrivial : ∀ i, waves i ≠ 0)
    (gap_pos : 0 < gap)
    (gap_le : ∀ distance, distance ≠ 0 → gap ≤ ∑ i, (1 - (waves i distance).re)) :
    ∃ layer : Layer G, layer.Leads univ ∧ layer.IsClock ∧ layer.IsReal ∧ layer.decay =
      3 * (3 * Fintype.card ι * (4 / 3 * √(Fintype.card G / 2 : ℝ) ^ 3 / gap) ^ (2 / 3 : ℝ)) := by
  set start : Layer G := .ofUnits (k := ι × Fin 3)
    (fun unit x => ((1 * (thirdRoot unit.2 * (-waves unit.1) x).re : ℝ) : ℂ))
    (fun unit c => ((1 * (thirdRoot unit.2 * (-waves unit.1) c).re : ℝ) : ℂ))
    fun unit q => ((4 / 3 * gap⁻¹ * (thirdRoot unit.2 * waves unit.1 q).re : ℝ) : ℂ) with start_def
  have value : ∀ x c q, start.scores x c q = ((gap⁻¹ * ∑ i, (waves i (q - x - c)).re : ℝ) : ℂ) :=
    fun x c q => by
      rw [start_def, Layer.scores_ofUnits, Fintype.sum_prod_type, mul_sum, Complex.ofReal_sum]
      refine sum_congr rfl fun i _ => ?_
      have move : waves i (q - x - c) = (-waves i) x * (-waves i) c * waves i q := by
        rw [sub_eq_add_neg, sub_eq_add_neg, AddChar.map_add_eq_mul, AddChar.map_add_eq_mul,
          AddChar.neg_apply, AddChar.neg_apply]
        ring
      have h := sum_turned ((-waves i) x) ((-waves i) c) (waves i q)
      rw [move, show ((-waves i) x * (-waves i) c * waves i q).re = 4 / 3 *
        ∑ turn, (thirdRoot turn * (-waves i) x).re * (thirdRoot turn * (-waves i) c).re *
          (thirdRoot turn * waves i q).re by rw [h]; ring, mul_sum, mul_sum, Complex.ofReal_sum]
      refine sum_congr rfl fun turn _ => ?_
      push_cast
      ring
  obtain ⟨layer, leads, clock, real, decay⟩ := exists_balanced_clock (layer := start)
    (leads_of_waves gap_pos gap_le fun x c q => by rw [value, Complex.ofReal_re])
    ⟨fun distance => ((gap⁻¹ * ∑ i, (waves i distance).re : ℝ) : ℂ), value⟩
  refine ⟨layer, leads, clock, real fun j x => ⟨Complex.ofReal_im _, Complex.ofReal_im _,
    Complex.ofReal_im _⟩,
    decay.trans ?_⟩
  have unit : ∀ unit : ι × Fin 3,
      size (fun x => ((1 * (thirdRoot unit.2 * (-waves unit.1) x).re : ℝ) : ℂ)) *
        size (fun c => ((1 * (thirdRoot unit.2 * (-waves unit.1) c).re : ℝ) : ℂ)) *
        size (fun q => ((4 / 3 * gap⁻¹ * (thirdRoot unit.2 * waves unit.1 q).re : ℝ) : ℂ)) =
      4 / 3 * √(Fintype.card G / 2 : ℝ) ^ 3 / gap := fun unit => by
    have opposite : -waves unit.1 ≠ 0 := neg_ne_zero.mpr (nontrivial unit.1)
    rw [size_turned odd opposite (norm_thirdRoot _) zero_le_one,
      size_turned odd (nontrivial unit.1) (norm_thirdRoot _) (by positivity)]
    ring
  rw [start_def, Layer.rootSum_ofUnits,
    sum_congr rfl fun i _ => congrArg (· ^ (2 / 3 : ℝ)) (unit i), sum_const, card_univ,
    Fintype.card_prod, Fintype.card_fin, nsmul_eq_mul]
  push_cast
  ring

end Transformer.TwoBases.TablePrice
