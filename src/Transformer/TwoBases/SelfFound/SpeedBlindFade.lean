module

public import Transformer.TwoBases.SelfFound.SpeedBlind
public import Transformer.TwoBases.SelfFound.SpeedCertificate

/-!
# A blind unit fades, and its error never falls below the error without it

Source: the question whether product units find the two bases of `a / b + c` by themselves, here how
many steps are needed, for the blind units of `SpeedBlind`.

* `fade_mem`: at a rate that is small against the sizes of the unit (`IsGentle`) its three factors
  stay positive and at most `1`. A rate that fits the start is small enough (`FitsRate.isGentle`).
* `IsUnpulled.error_zero_le`: at every rate and after every number of steps the error of a blind
  unit is at least the error of the layer before the unit is added, that is with weights `0`. So a
  blind unit never crosses in the sense of `EnoughSteps`.
* `IsUnpulled.tends_error`: at a small rate its error goes down to that error. So the error may fall
  a long way from where this unit starts, and the unit has still won nothing. This is why the
  crossing is measured from the error without the unit and not from the start of its run.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter Topology
open scoped ComplexConjugate RealInnerProductSpace

variable {A B C D : Type*} [Fintype A] [Fintype B] [Fintype C] [Fintype D]
  {features : D → A → ℂ} {residual : D → B → C → ℂ} {gram rate : ℝ} {unit : ProductUnit A B C}

/-- The rate is small against the squared sizes of a blind unit. -/
structure IsGentle (rate gram : ℝ) (unit : ProductUnit A B C) : Prop where
  /-- The rate is not negative. -/
  rate_nonneg : 0 ≤ rate
  /-- The features scale by a number that is not negative. -/
  gram_nonneg : 0 ≤ gram
  /-- The steps are small. -/
  small : rate * (gram * totalSize unit ^ 2) ≤ 1

/-- A rate that fits the start of a unit is gentle, when the features are not too large. -/
lemma FitsRate.isGentle {gain margin : ℝ} {number : ℕ} (fits : FitsRate gain margin number unit)
    (gain_nonneg : 0 ≤ gain) (margin_nonneg : 0 ≤ margin) (gram_nonneg : 0 ≤ gram)
    (gram_le : gram ≤ 64 * gain) : IsGentle (1 / ((number : ℝ) + 1)) gram unit where
  rate_nonneg := by positivity
  gram_nonneg := gram_nonneg
  small := by
    rw [one_div_mul_eq_div]
    refine div_le_one_of_le₀ (le_trans ?_ fits.small) (by positivity)
    have := totalSize_nonneg unit
    gcongr
    linarith

/-- All three factors are positive and at most `1`. -/
def IsFaded (scales : ℝ × ℝ × ℝ) : Prop :=
  (0 < scales.1 ∧ scales.1 ≤ 1) ∧ (0 < scales.2.1 ∧ scales.2.1 ≤ 1) ∧
    0 < scales.2.2 ∧ scales.2.2 ≤ 1

/-- One factor of a gentle step. -/
private lemma shrink_mem (gentle : IsGentle rate gram unit) {one two : ℝ} {role other : Fin 3}
    (differ : role ≠ other) (one_mem : 0 < one ∧ one ≤ 1) (two_mem : 0 < two ∧ two ≤ 1) :
    0 < 1 - rate * (gram * ((one ^ 2 * roleSize unit role) * (two ^ 2 * roleSize unit other))) ∧
      1 - rate * (gram * ((one ^ 2 * roleSize unit role) * (two ^ 2 * roleSize unit other))) ≤
        1 := by
  have first := roleSize_nonneg unit role
  have second := roleSize_nonneg unit other
  have positive := mul_nonneg gentle.rate_nonneg gentle.gram_nonneg
  have pair : roleSize unit role + roleSize unit other ≤ totalSize unit := by
    rw [totalSize, ← sum_pair differ]
    exact sum_le_sum_of_subset_of_nonneg (subset_univ _) fun role _ _ => roleSize_nonneg _ role
  have product : (one ^ 2 * roleSize unit role) * (two ^ 2 * roleSize unit other) ≤
      totalSize unit ^ 2 / 4 := by
    calc _ ≤ (1 * roleSize unit role) * (1 * roleSize unit other) := by
          gcongr
          · exact pow_le_one₀ one_mem.1.le one_mem.2
          · exact pow_le_one₀ two_mem.1.le two_mem.2
      _ ≤ _ := by nlinarith [sq_nonneg (roleSize unit role - roleSize unit other)]
  have less := mul_le_mul_of_nonneg_left product positive
  have small := gentle.small
  have nonneg : 0 ≤ rate * gram * ((one ^ 2 * roleSize unit role) *
      (two ^ 2 * roleSize unit other)) := by positivity
  constructor <;> linarith

lemma IsFaded.step (gentle : IsGentle rate gram unit) {scales : ℝ × ℝ × ℝ}
    (faded : IsFaded scales) : IsFaded (fadeStep rate gram unit scales) ∧
      (fadeStep rate gram unit scales).1 ≤ scales.1 ∧
        (fadeStep rate gram unit scales).2.1 ≤ scales.2.1 ∧
          (fadeStep rate gram unit scales).2.2 ≤ scales.2.2 := by
  obtain ⟨one, two, three⟩ := faded
  have first := shrink_mem gentle (role := 1) (other := 2) (by decide) two three
  have second := shrink_mem gentle (role := 0) (other := 2) (by decide) one three
  have third := shrink_mem gentle (role := 0) (other := 1) (by decide) one two
  have less {scale factor : ℝ} (positive : 0 < scale) (le : factor ≤ 1) : scale * factor ≤ scale :=
    mul_le_of_le_one_right positive.le le
  exact ⟨⟨⟨mul_pos one.1 first.1, (less one.1 first.2).trans one.2⟩,
    ⟨mul_pos two.1 second.1, (less two.1 second.2).trans two.2⟩,
    mul_pos three.1 third.1, (less three.1 third.2).trans three.2⟩,
    less one.1 first.2, less two.1 second.2, less three.1 third.2⟩

/-- **At a gentle rate the factors stay positive** and at most `1`. -/
lemma fade_mem (gentle : IsGentle rate gram unit) (step : ℕ) :
    IsFaded ((fadeStep rate gram unit)^[step] (1, 1, 1)) := by
  induction step with
  | zero => exact ⟨⟨one_pos, le_rfl⟩, ⟨one_pos, le_rfl⟩, one_pos, le_rfl⟩
  | succ step ih =>
    rw [Function.iterate_succ_apply']
    exact (ih.step gentle).1

/-- **The error of a blind unit** is the error without it, plus half the square of all that it
writes. -/
lemma IsUnpulled.dataError_eq (blind : IsUnpulled features residual gram unit) :
    dataError features residual unit = dataError features residual 0 +
      1 / 2 * (gram * (roleSize unit 0 * roleSize unit 1 * roleSize unit 2)) := by
  have cross : ⟪tensorOf residual, tensorOf (contribution features unit)⟫ = 0 := by
    rw [inner_tensorOf]
    have h : ∑ d, ∑ b, ∑ c, conj (residual d b c) * contribution features unit d b c =
        ∑ c, unit.2.2 c * conj (pullAnswer residual (readThrough features unit.1) unit.2.1 c) := by
      simp only [pullAnswer, map_sum, map_mul, Complex.conj_conj, mul_sum, contribution_eq]
      rw [sum_congr rfl fun d _ => sum_comm, sum_comm]
      exact sum_congr rfl fun c _ => sum_congr rfl fun d _ => sum_congr rfl fun b _ => by ring
    rw [h, blind.out]
    simp
  have norm : ‖tensorOf (contribution features unit)‖ ^ 2 =
      gram * (roleSize unit 0 * roleSize unit 1 * roleSize unit 2) := by
    have h := norm_formOf features (vectorsOf unit).1 (vectorsOf unit).2.1 (vectorsOf unit).2.2
    rw [formOf_vectorsOf] at h
    rw [h, mul_pow, mul_pow]
    change size (readThrough features unit.1) ^ 2 * ‖WithLp.toLp 2 unit.2.1‖ ^ 2 *
      ‖WithLp.toLp 2 unit.2.2‖ ^ 2 =
        gram * (size unit.1 ^ 2 * size unit.2.1 ^ 2 * size unit.2.2 ^ 2)
    rw [norm_toLp, norm_toLp, blind.size_read]
    ring
  rw [← tripleError_vectorsOf, tripleError, formOf_vectorsOf, norm_sub_sq_real, real_inner_comm,
    cross, norm, dataError_zero]
  ring

/-- **A blind unit never gets below the error without it**, at any rate, after any number of steps.
-/
theorem IsUnpulled.error_zero_le (blind : IsUnpulled features residual gram unit) (rate : ℝ)
    (step : ℕ) : dataError features residual 0 ≤
      dataError features residual ((dataDescend rate features residual)^[step] unit) := by
  rw [blind.iterate, (blind.scaled _).dataError_eq]
  have := roleSize_nonneg (faded ((fadeStep rate gram unit)^[step] (1, 1, 1)) unit)
  exact le_add_of_nonneg_right (mul_nonneg (by norm_num)
    (mul_nonneg blind.gram_nonneg (mul_nonneg (mul_nonneg (this 0) (this 1)) (this 2))))

/-- **At a gentle rate the error of a blind unit goes down to the error without it.** -/
theorem IsUnpulled.tends_error (blind : IsUnpulled features residual gram unit)
    (gentle : IsGentle rate gram unit) (rate_pos : 0 < rate) :
    Tendsto (fun step => dataError features residual
      ((dataDescend rate features residual)^[step] unit)) atTop
        (𝓝 (dataError features residual 0)) := by
  set scales := fun step => (fadeStep rate gram unit)^[step] (1, 1, 1) with scales_eq
  have next (step : ℕ) : scales (step + 1) = fadeStep rate gram unit (scales step) :=
    Function.iterate_succ_apply' _ _ _
  have lower (step : ℕ) := next step ▸ (fade_mem gentle step).step gentle
  have converges {value : ℕ → ℝ} (falls : ∀ step, value (step + 1) ≤ value step)
      (positive : ∀ step, 0 < value step) : ∃ limit, Tendsto value atTop (𝓝 limit) :=
    ⟨_, tendsto_atTop_ciInf (antitone_nat_of_succ_le falls)
      ⟨0, by rintro _ ⟨step, rfl⟩; exact (positive step).le⟩⟩
  obtain ⟨one, one_tends⟩ := converges (fun step => (lower step).2.1)
    fun step => (fade_mem gentle step).1.1
  obtain ⟨two, two_tends⟩ := converges (fun step => (lower step).2.2.1)
    fun step => (fade_mem gentle step).2.1.1
  obtain ⟨three, three_tends⟩ := converges (fun step => (lower step).2.2.2)
    fun step => (fade_mem gentle step).2.2.1
  have rest : one = one * (1 - rate * (gram * ((two ^ 2 * roleSize unit 1) *
      (three ^ 2 * roleSize unit 2)))) := by
    refine tendsto_nhds_unique (one_tends.comp (tendsto_add_atTop_nat 1)) ?_
    refine (one_tends.mul (tendsto_const_nhds.sub (((((two_tends.pow 2).mul_const _).mul
      ((three_tends.pow 2).mul_const _)).const_mul gram).const_mul rate))).congr fun step => ?_
    exact (congrArg Prod.fst (next step)).symm
  have product : gram * (one ^ 2 * roleSize unit 0 * (two ^ 2 * roleSize unit 1) *
      (three ^ 2 * roleSize unit 2)) = 0 := by
    have zero : one * (rate * (gram * ((two ^ 2 * roleSize unit 1) *
        (three ^ 2 * roleSize unit 2)))) = 0 := by linarith
    have zero' : one * (gram * ((two ^ 2 * roleSize unit 1) * (three ^ 2 * roleSize unit 2))) = 0 :=
      (mul_eq_zero.mp (show rate * (one * (gram * ((two ^ 2 * roleSize unit 1) *
        (three ^ 2 * roleSize unit 2)))) = 0 by linarith)).resolve_left rate_pos.ne'
    calc _ = one * roleSize unit 0 * (one * (gram * ((two ^ 2 * roleSize unit 1) *
          (three ^ 2 * roleSize unit 2)))) := by ring
      _ = 0 := by rw [zero', mul_zero]
  have limit := (((((one_tends.pow 2).mul_const (roleSize unit 0)).mul
    ((two_tends.pow 2).mul_const (roleSize unit 1))).mul
      ((three_tends.pow 2).mul_const (roleSize unit 2))).const_mul gram).const_mul (1 / 2)
  rw [product, mul_zero] at limit
  have value := (tendsto_const_nhds (x := dataError features residual 0)).add limit
  rw [add_zero] at value
  refine value.congr fun step => ?_
  rw [blind.iterate, (blind.scaled _).dataError_eq, roleSize_faded]
  simp only [Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]

end Transformer.TwoBases.SelfFound
