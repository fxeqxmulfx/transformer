module

public import Transformer.CapriMilli.Wide.StageSteady

/-!
# A stage of the much wider Capri-Milli: the normalized write moves at a bounded rate

Target T9b, for the rate of the training. The members of a family have features below one bound
`featureBound`. As functions of the matrix `down`

* the inverse root of RMSNorm is steady (`steady_inv_rootSize`), because `eps > 0` keeps the root
  away from `0`;
* each channel of the write is steady (`steady_written`): the product of the features with the
  matrix is not bounded, but where it is large the root is as large.

Both follow from two facts on a vector: a channel is at most a multiple of the root
(`abs_le_mul_rootSize`), and the root moves no faster than the channels (`abs_rootSize_sub_le`).
The constants `card channel` here are not the best ones.
-/

@[expose] public section

open Transformer.Landscape.Neural (dense meanSquare meanSquare_nonneg)

namespace Transformer.CapriMilli.Wide

variable {question unit channel category parameter : Type*} [Fintype question] [Fintype unit]
  [Fintype channel] [Fintype category] {eps : ℝ}

theorem sqrt_le_rootSize (vector : channel → ℝ) : √eps ≤ rootSize eps vector :=
  Real.sqrt_le_sqrt (le_add_of_nonneg_right (meanSquare_nonneg vector))

/-- Each channel is at most the number of channels times the root. -/
theorem abs_le_mul_rootSize (eps_pos : 0 < eps) (vector : channel → ℝ) (index : channel) :
    |vector index| ≤ Fintype.card channel * rootSize eps vector := by
  have : Nonempty channel := ⟨index⟩
  have root_pos := rootSize_pos vector eps_pos
  have channels : (1 : ℝ) ≤ Fintype.card channel := by exact_mod_cast Fintype.card_pos
  refine abs_le_of_sq_le_sq ?_ (by positivity)
  have single : vector index ^ 2 ≤ vector ⬝ᵥ vector := by
    simpa only [dotProduct, sq] using Finset.single_le_sum
      (f := fun other => vector other * vector other) (fun _ _ => mul_self_nonneg _)
        (Finset.mem_univ index)
  calc _ ≤ Fintype.card channel * rootSize eps vector ^ 2 :=
        single.trans (dotProduct_self_le vector eps_pos)
    _ ≤ (Fintype.card channel * rootSize eps vector) ^ 2 := by
        rw [mul_pow]
        gcongr
        nlinarith

/-- The root moves no faster than the channels together. -/
theorem abs_rootSize_sub_le (eps_pos : 0 < eps) (first second : channel → ℝ) {distance : ℝ}
    (near : ∀ index, |first index - second index| ≤ distance) :
    |rootSize eps first - rootSize eps second| ≤ Fintype.card channel * distance := by
  rcases isEmpty_or_nonempty channel with empty | nonempty
  · simp [rootSize, meanSquare]
  have channels : (0 : ℝ) < Fintype.card channel := by exact_mod_cast Fintype.card_pos
  have first_pos := rootSize_pos first eps_pos
  have second_pos := rootSize_pos second eps_pos
  have squares : (rootSize eps first - rootSize eps second) *
      (rootSize eps first + rootSize eps second) =
        (∑ index, (first index - second index) * (first index + second index)) /
          Fintype.card channel := by
    calc _ = rootSize eps first ^ 2 - rootSize eps second ^ 2 := by ring
      _ = _ := by
        rw [sq_rootSize first eps_pos, sq_rootSize second eps_pos, add_sub_add_left_eq_sub,
          meanSquare, meanSquare, ← sub_div, ← Finset.sum_sub_distrib]
        exact congrArg (· / _) (Finset.sum_congr rfl fun index _ => by ring)
  refine le_of_mul_le_mul_right ?_ (add_pos first_pos second_pos)
  rw [← abs_of_pos (add_pos first_pos second_pos), ← abs_mul, squares, abs_div,
    abs_of_pos channels, abs_of_pos (add_pos first_pos second_pos), div_le_iff₀ channels]
  calc _ ≤ ∑ index : channel, distance *
        (Fintype.card channel * (rootSize eps first + rootSize eps second)) := by
        refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun index _ => ?_)
        rw [abs_mul]
        refine mul_le_mul (near index) ((abs_add_le _ _).trans ?_) (abs_nonneg _)
          ((abs_nonneg _).trans (near index))
        rw [mul_add]
        exact add_le_add (abs_le_mul_rootSize eps_pos first index)
          (abs_le_mul_rootSize eps_pos second index)
    _ = _ := by
        rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
        ring

/-- The inverse root moves by at most the move of the root over `eps`. -/
theorem abs_inv_rootSize_sub_le (eps_pos : 0 < eps) (first second : channel → ℝ) {distance : ℝ}
    (near : ∀ index, |first index - second index| ≤ distance) :
    |(rootSize eps first)⁻¹ - (rootSize eps second)⁻¹| ≤
      (rootSize eps first)⁻¹ * (rootSize eps second)⁻¹ * (Fintype.card channel * distance) := by
  have first_pos := rootSize_pos first eps_pos
  have second_pos := rootSize_pos second eps_pos
  have split : (rootSize eps first)⁻¹ - (rootSize eps second)⁻¹ =
      (rootSize eps first)⁻¹ * (rootSize eps second)⁻¹ *
        (rootSize eps second - rootSize eps first) := by
    field_simp
  rw [split, abs_mul, abs_of_pos (by positivity), abs_sub_comm]
  gcongr
  exact abs_rootSize_sub_le eps_pos first second near

variable {features : parameter → question → unit → ℝ} {featureBound : ℝ}

omit [Fintype question] in
/-- **The inverse root is steady.** -/
theorem steady_inv_rootSize (eps_pos : 0 < eps) (feature_le : ∀ member item input,
      |features member item input| ≤ featureBound) (item : question) :
    Steady fun member (down : EuclideanSpace ℝ (unit × channel)) =>
      (rootSize eps (product (features member) down item))⁻¹ := by
  have small := Real.sqrt_pos.2 eps_pos
  have inverse_le (vector : channel → ℝ) : (rootSize eps vector)⁻¹ ≤ (√eps)⁻¹ :=
    inv_anti₀ small (sqrt_le_rootSize vector)
  have inverse_nonneg (vector : channel → ℝ) : 0 ≤ (rootSize eps vector)⁻¹ :=
    (inv_pos.2 (rootSize_pos vector eps_pos)).le
  refine ⟨(√eps)⁻¹, by positivity, (√eps)⁻¹ * (√eps)⁻¹ *
    (Fintype.card channel * (Fintype.card unit * |featureBound|)), by positivity,
      fun member first second => ⟨?_, ?_⟩⟩
  · rw [abs_of_nonneg (inverse_nonneg _)]
    exact inverse_le _
  · refine (abs_inv_rootSize_sub_le eps_pos _ _
      fun index => abs_product_sub_le feature_le member first second item index).trans ?_
    rw [mul_assoc (_ * _), mul_assoc (Fintype.card channel : ℝ)]
    refine mul_le_mul_of_nonneg_right ?_ (by positivity)
    exact mul_le_mul (inverse_le _) (inverse_le _) (inverse_nonneg _) (by positivity)

omit [Fintype question] in
/-- **Each channel of the write is steady.** The product itself is not bounded, but where it is
large the root is as large. -/
theorem steady_written (eps_pos : 0 < eps) (feature_le : ∀ member item input,
      |features member item input| ≤ featureBound) (item : question) (index : channel) :
    Steady fun member (down : EuclideanSpace ℝ (unit × channel)) =>
      written eps (features member) down item index := by
  have small := Real.sqrt_pos.2 eps_pos
  have value (member : parameter) (down : EuclideanSpace ℝ (unit × channel)) :
      written eps (features member) down item index =
        (rootSize eps (product (features member) down item))⁻¹ *
          product (features member) down item index :=
    congrFun (rmsNorm_eq_smul (product (features member) down item) eps) index
  simp only [value]
  set rate := Fintype.card unit * |featureBound| with rate_eq
  refine ⟨Fintype.card channel, by positivity,
    (√eps)⁻¹ * rate + (√eps)⁻¹ * (Fintype.card channel * rate) * Fintype.card channel,
    by positivity, fun member first second => ⟨?_, ?_⟩⟩
  · have root_pos := rootSize_pos (product (features member) first item) eps_pos
    rw [abs_mul, abs_of_pos (inv_pos.2 root_pos), inv_mul_le_iff₀ root_pos, mul_comm]
    exact abs_le_mul_rootSize eps_pos _ index
  · have near := abs_product_sub_le feature_le member first second item
    have first_pos := rootSize_pos (product (features member) first item) eps_pos
    have second_pos := rootSize_pos (product (features member) second item) eps_pos
    have inverse_le := inv_anti₀ small (sqrt_le_rootSize (product (features member) first item))
    have large := abs_le_mul_rootSize eps_pos (product (features member) second item) index
    have moved := abs_inv_rootSize_sub_le eps_pos _ _ near
    set start := product (features member) first item
    set finish := product (features member) second item
    have split : (rootSize eps start)⁻¹ * start index - (rootSize eps finish)⁻¹ * finish index =
        (rootSize eps start)⁻¹ * (start index - finish index) +
          ((rootSize eps start)⁻¹ - (rootSize eps finish)⁻¹) * finish index := by ring
    rw [split]
    refine (abs_add_le _ _).trans ?_
    rw [abs_mul, abs_mul, abs_of_pos (inv_pos.2 first_pos)]
    calc _ ≤ (√eps)⁻¹ * (rate * ‖first - second‖) +
          (rootSize eps start)⁻¹ * (rootSize eps finish)⁻¹ *
            (Fintype.card channel * (rate * ‖first - second‖)) *
              (Fintype.card channel * rootSize eps finish) := by
          gcongr
          exact near index
      _ = (√eps)⁻¹ * (rate * ‖first - second‖) + (rootSize eps start)⁻¹ *
            (Fintype.card channel * (rate * ‖first - second‖)) * Fintype.card channel := by
          field_simp
      _ ≤ (√eps)⁻¹ * (rate * ‖first - second‖) + (√eps)⁻¹ *
            (Fintype.card channel * (rate * ‖first - second‖)) * Fintype.card channel := by gcongr
      _ = _ := by ring

/-! The witnesses: two questions with the features `(1, 0)` and `(0, 1)` for every parameter, three
channels, the `eps` of the recorded program. -/

section

variable (item : Fin 2) (index : Fin 3)

example := abs_le_mul_rootSize (eps := 1e-5) (by norm_num) ![1, 0, 0] index

example := abs_rootSize_sub_le (eps := 1e-5) (by norm_num) ![1, 0] ![0, 1] (distance := 1)
  (by simp [Fin.forall_fin_two])

example := abs_inv_rootSize_sub_le (eps := 1e-5) (by norm_num) ![1, 0] ![0, 1] (distance := 1)
  (by simp [Fin.forall_fin_two])

example := steady_inv_rootSize (channel := Fin 3) (eps := 1e-5) (by norm_num)
  (fun _ : Unit => witness_feature_le) item

example := steady_written (eps := 1e-5) (by norm_num)
  (fun _ : Unit => witness_feature_le) item index

end

end Transformer.CapriMilli.Wide
