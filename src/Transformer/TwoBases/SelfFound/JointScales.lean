module

public import Transformer.TwoBases.SelfFound.JointLines
public import Transformer.TwoBases.SelfFound.JointLocalMinimum

/-!
# Where a network with one wave and a table comes to rest

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`.

* `scales_of_critical`: a network of `tableFamily` whose gradient is zero, with a loss below that of
  the network without weights, has scales of equal size in each layer, and their product is a
  positive number between `4 / 5 · √97` and `√97`: the phases have cancelled, whatever they were at
  the start.
* `eventually_le_of_critical`: so it is a local minimum of the loss of all weights.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter Topology
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

variable {k l : Type*} [Fintype k] [Fintype l] {living : Finset (ZMod 97)ˣ}
  {wave : AddChar (ZMod 97) ℂ} {place : living ↪ k} {unit : l}

/-- **Where a network with one wave and a table comes to rest.** If the gradient of the loss is zero
and the loss is below that of the network without weights, the scales of each layer have equal size,
those of the second are `√n` times those of the first for `n` denominators in the table, and the
product of all six is real, positive, more than `4 / 5 · √97` and less than `√97`. -/
theorem scales_of_critical [Nonempty living] {decay : ℝ}
    (decay_pos : 0 < decay) {first second : Fin 3 → ℂ}
    (critical : gradient (jointLoss decay) (tableNetwork wave place unit first second) = 0)
    (below : jointLoss decay (tableNetwork wave place unit first second) < 903264 / 2) :
    ∃ radius > 0, (∀ i, ‖first i‖ = radius) ∧ (∀ i, ‖second i‖ = √living.card * radius) ∧
      strength first second = (((radius * (√living.card * radius)) ^ 3 : ℝ) : ℂ) ∧
      (radius * (√living.card * radius)) ^ 3 < √97 ∧
      4 * √97 < 5 * (radius * (√living.card * radius)) ^ 3 ∧
      decay = √living.card * ((radius * (√living.card * radius)) ^ 2 *
        (√97 - (radius * (√living.card * radius)) ^ 3)) := by
  have card_pos : (0 : ℝ) < living.card := by
    rw [Nat.cast_pos, ← Fintype.card_coe]
    exact Fintype.card_pos
  have gain_pos : (0 : ℝ) < √97 := by positivity
  set product := strength first second with hproduct
  have firstSlope (i : Fin 3) (turn : ℂ) := slope_of_scale
    ((hasDerivAt_line_of_critical critical
      (tableNetwork wave place unit (Pi.single i (turn * first i)) 0)).congr_of_eventuallyEq
        (Eventually.of_forall fun time =>
          (jointLoss_first_line decay first second i turn time).symm))
  have secondSlope (i : Fin 3) (turn : ℂ) := slope_of_scale
    ((hasDerivAt_line_of_critical critical
      (tableNetwork wave place unit 0 (Pi.single i (turn * second i)))).congr_of_eventuallyEq
        (Eventually.of_forall fun time =>
          (jointLoss_second_line decay first second i turn time).symm))
  have imaginary : product.im = 0 := by
    have h := firstSlope 0 Complex.I
    simp only [Complex.I_re, zero_mul, Complex.I_mul_re, zero_sub, mul_neg, mul_zero, add_zero,
      neg_neg, ← hproduct] at h
    exact (mul_eq_zero.mp ((mul_eq_zero.mp h).resolve_left card_pos.ne')).resolve_left gain_pos.ne'
  set level := product.re with hlevel
  have real : product = (level : ℂ) := Complex.ext rfl (by simp [imaginary])
  have square : ‖product‖ ^ 2 = level ^ 2 := by
    rw [real, Complex.norm_real, Real.norm_eq_abs, sq_abs]
  have firstSquare (i : Fin 3) : decay * ‖first i‖ ^ 2 = √97 * level - level ^ 2 := by
    have h := firstSlope i 1
    simp only [Complex.one_re, one_mul, ← hproduct, square, ← hlevel] at h
    have : living.card * (level ^ 2 - √97 * level + decay * ‖first i‖ ^ 2) = 0 := by linarith
    linarith [(mul_eq_zero.mp this).resolve_left card_pos.ne']
  have secondSquare (i : Fin 3) : decay * ‖second i‖ ^ 2 =
      living.card * (√97 * level - level ^ 2) := by
    have h := secondSlope i 1
    simp only [Complex.one_re, one_mul, mul_one, ← hproduct, square, ← hlevel] at h
    linarith
  have value := jointLoss_tableNetwork (wave := wave) place unit first second decay
  rw [value, ← hproduct, square, ← hlevel] at below
  have loss_eq : living.card * (2 * √97 * level - 5 / 2 * level ^ 2) < 0 := by
    have h₀ := firstSquare 0
    have h₁ := firstSquare 1
    have h₂ := firstSquare 2
    have h₃ := secondSquare 0
    have h₄ := secondSquare 1
    have h₅ := secondSquare 2
    have total : decay / 2 * (living.card * (‖first 0‖ ^ 2 + ‖first 1‖ ^ 2 + ‖first 2‖ ^ 2) +
        (‖second 0‖ ^ 2 + ‖second 1‖ ^ 2 + ‖second 2‖ ^ 2)) =
          living.card * (3 * (√97 * level - level ^ 2)) := by
      linear_combination (living.card / 2 : ℝ) * (h₀ + h₁ + h₂) + 1 / 2 * (h₃ + h₄ + h₅)
    rw [total] at below
    linarith
  have far : 2 * √97 * level - 5 / 2 * level ^ 2 < 0 := by
    by_contra h
    exact absurd (mul_nonneg card_pos.le (not_lt.mp h)) (not_le.mpr loss_eq)
  have pull_nonneg : 0 ≤ √97 * level - level ^ 2 := by
    rw [← firstSquare 0]; positivity
  have level_pos : 0 < level := by nlinarith [sq_nonneg level]
  have level_deep : 4 * √97 < 5 * level := by
    by_contra h
    nlinarith [mul_nonneg level_pos.le (sub_nonneg.mpr (not_lt.mp h))]
  have level_le : level ≤ √97 := by
    by_contra h
    nlinarith [mul_pos level_pos (sub_pos.mpr (not_le.mp h))]
  have level_ne : level ≠ √97 := fun same => by
    have h := firstSquare 0
    rw [same, ← sq, sub_self] at h
    have zero : first 0 = 0 :=
      norm_eq_zero.mp (pow_eq_zero_iff two_ne_zero |>.mp
        ((mul_eq_zero.mp h).resolve_left decay_pos.ne'))
    have : product = 0 := by rw [hproduct, strength, zero]; ring
    rw [this] at hlevel
    simp only [Complex.zero_re] at hlevel
    exact level_pos.ne' hlevel
  have level_lt : level < √97 := lt_of_le_of_ne level_le level_ne
  set radius := ‖first 0‖ with hradius
  have radius_square : decay * radius ^ 2 = √97 * level - level ^ 2 := firstSquare 0
  have radius_pos : 0 < radius := by
    refine (norm_nonneg _).lt_of_ne fun zero => ?_
    rw [← hradius] at zero
    rw [← zero] at radius_square
    nlinarith [mul_pos level_pos (sub_pos.mpr level_lt)]
  have first_norm (i : Fin 3) : ‖first i‖ = radius :=
    (sq_eq_sq₀ (norm_nonneg _) radius_pos.le).mp (mul_left_cancel₀ decay_pos.ne'
      ((firstSquare i).trans radius_square.symm))
  have root_pos : 0 < √(living.card : ℝ) := Real.sqrt_pos.mpr card_pos
  have root_sq : √(living.card : ℝ) ^ 2 = living.card := Real.sq_sqrt card_pos.le
  have second_norm (i : Fin 3) : ‖second i‖ = √living.card * radius := by
    refine (sq_eq_sq₀ (norm_nonneg _) (by positivity)).mp (mul_left_cancel₀ decay_pos.ne' ?_)
    rw [secondSquare, mul_pow, root_sq, ← radius_square]
    ring
  have level_eq : level = (radius * (√living.card * radius)) ^ 3 := by
    have h : ‖product‖ = level := by
      rw [real, Complex.norm_real, Real.norm_of_nonneg level_pos.le]
    rw [← h, hproduct, strength]
    simp only [norm_mul, first_norm, second_norm]
    ring
  refine ⟨radius, radius_pos, first_norm, second_norm, ?_, ?_, ?_, ?_⟩
  · rw [real, level_eq]
  · rwa [← level_eq]
  · rwa [← level_eq]
  · rw [← level_eq]
    refine mul_right_cancel₀ (pow_pos radius_pos 2).ne' ?_
    rw [radius_square]
    have : level * (√97 - level) = (radius * (√living.card * radius)) ^ 3 * (√97 - level) := by
      rw [← level_eq]
    linear_combination this

/-- **Such a network is a local minimum of the loss of all weights**, with room to spare in the
units that the table does not use. -/
theorem eventually_le_of_critical [Nonempty living] (wave_ne : wave ≠ 1) {decay : ℝ}
    (decay_pos : 0 < decay) {first second : Fin 3 → ℂ}
    (critical : gradient (jointLoss decay) (tableNetwork wave place unit first second) = 0)
    (below : jointLoss decay (tableNetwork wave place unit first second) < 903264 / 2) :
    ∀ᶠ weights in 𝓝 (tableNetwork wave place unit first second),
      jointLoss decay (tableNetwork wave place unit first second) +
        decay / 4 * restSquares place unit weights ≤ jointLoss decay weights := by
  obtain ⟨radius, radius_pos, first_norm, second_norm, product, shallow, deep, decay_eq⟩ :=
    scales_of_critical decay_pos critical below
  exact eventually_jointLoss_table_le place unit wave_ne radius_pos rfl first_norm second_norm
    product shallow (by linarith [Real.sqrt_nonneg (97 : ℝ)]) decay_eq

end Transformer.TwoBases.SelfFound
