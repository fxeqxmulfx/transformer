module

public import Transformer.TwoBases.SelfFound.SpeedGradient
public import Transformer.TwoBases.SelfFound.SpeedStrength

/-!
# A unit that reads slightly wrong features and labels stays within the same distance

Source: the question whether product units find the two bases of `a / b + c` by themselves, here how
fast. In a layer that is trained for finitely many steps a unit meets a residual that is only near a
table of characters, and in the second layer its features are only near orthogonal ones.

* `isBounded_near`: such features and labels still have the bounds that `SpeedRun` asks for.
* `dataDescend_stays`: with a rate that is small for the start the three functions stay at most
  `reachOf total margin` in size, and the error falls at every step.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix
open scoped ComplexConjugate RealInnerProductSpace

variable {A B C D I : Type*} [Fintype A] [Fintype B] [Fintype C] [Fintype D] [Fintype I]
  [DecidableEq I]

/-- The Euclidean size of features. -/
noncomputable def featureSize (features : D → A → ℂ) : ℝ := √(∑ d, ∑ i, ‖features d i‖ ^ 2)

lemma featureSize_nonneg (features : D → A → ℂ) : 0 ≤ featureSize features := Real.sqrt_nonneg _

lemma size_add_le (first second : A → ℂ) : size (first + second) ≤ size first + size second := by
  simp only [← norm_toLp, WithLp.toLp_add]
  exact norm_add_le _ _

/-- Features enlarge a function by at most their size. -/
lemma size_readThrough_le (features : D → A → ℂ) (left : A → ℂ) :
    size (readThrough features left) ≤ featureSize features * size left := by
  refine le_of_abs_le (abs_le_of_sq_le_sq ?_ (mul_nonneg (featureSize_nonneg _) (size_nonneg _)))
  rw [mul_pow, featureSize, Real.sq_sqrt (by positivity), size_sq, size_sq, sum_mul]
  refine sum_le_sum fun d _ => ?_
  have h := (norm_sum_le univ fun i => left i * features d i).trans_eq
    (sum_congr rfl fun i _ => norm_mul _ _)
  refine (pow_le_pow_left₀ (norm_nonneg _) h 2).trans ((sum_mul_sq_le_sq_mul_sq _ _ _).trans_eq ?_)
  exact mul_comm _ _

omit [Fintype D] in
lemma readThrough_sub (other features : D → A → ℂ) (left : A → ℂ) :
    readThrough other left = readThrough features left + readThrough (other - features) left := by
  funext d
  simp only [readThrough, Pi.add_apply, Pi.sub_apply, ← sum_add_distrib]
  exact sum_congr rfl fun i _ => by ring

section Bounds

variable [DecidableEq A] {wave : I → B → ℂ} {part : I → Matrix A A ℂ} {features other : D → A → ℂ}
  {residual : D → B → A → ℂ} {mass featureMass gap error : ℝ}

/-- **Features and labels near the exact ones** read, and have in common with a unit, nearly as much
as these. -/
lemma isBounded_near (parts : IsParts part) (waves : IsOrthogonal wave mass)
    (orthogonal : IsOrthogonal (fun i d => features d i) featureMass)
    (features_near : featureSize (other - features) ≤ gap) (gap_small : gap < √featureMass)
    (residual_near : ‖tensorOf (residual - formData features wave part)‖ ≤ error) :
    IsBounded (formOf other) (tensorOf residual) (√featureMass - gap) (√featureMass + gap)
      ((√featureMass * √mass + error) * (√featureMass + gap)) := by
  have gap_nonneg := (featureSize_nonneg _).trans features_near
  have error_nonneg := (norm_nonneg _).trans residual_near
  have moved (left : A → ℂ) : size (readThrough (other - features) left) ≤ gap * size left :=
    (size_readThrough_le _ left).trans (mul_le_mul_of_nonneg_right features_near (size_nonneg _))
  have above (left : A → ℂ) :
      size (readThrough other left) ≤ (√featureMass + gap) * size left := by
    rw [readThrough_sub other features]
    refine (size_add_le _ _).trans ?_
    rw [size_readThrough_eq orthogonal]
    linarith [moved left]
  have below (left : A → ℂ) :
      (√featureMass - gap) * size left ≤ size (readThrough other left) := by
    have split : readThrough features left =
        readThrough other left + -readThrough (other - features) left := by
      rw [readThrough_sub other features, add_neg_cancel_right]
    have h := size_add_le (readThrough other left) (-readThrough (other - features) left)
    have same : size (-readThrough (other - features) left) =
        size (readThrough (other - features) left) := by simp [size]
    rw [← split, size_readThrough_eq orthogonal, same] at h
    linarith [moved left]
  have bound_nonneg : 0 ≤ √featureMass + gap := add_nonneg (Real.sqrt_nonneg _) gap_nonneg
  refine ⟨isTriple_formOf bound_nonneg above, by linarith, by linarith,
    fun first second third => ?_,
    mul_nonneg (add_nonneg (by positivity) error_nonneg) bound_nonneg,
    fun first second third => ?_⟩
  · rw [norm_formOf, ← mul_assoc, ← mul_assoc]
    have h := below first.ofLp
    rw [← norm_toLp first.ofLp] at h
    exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right h (norm_nonneg _)) (norm_nonneg _)
  · have value : ‖formOf other first second third‖ ≤
        (√featureMass + gap) * (‖first‖ * ‖second‖ * ‖third‖) :=
      (isTriple_formOf bound_nonneg above).norm_le first second third
    have exact_part : |⟪tensorOf (formData features wave part), formOf other first second third⟫| ≤
        √featureMass * √mass * ‖formOf other first second third‖ := by
      have h := abs_inner_formData_le orthogonal parts waves (readThrough other first.ofLp)
        second.ofLp third.ofLp
      rw [← norm_toLp second.ofLp, ← norm_toLp third.ofLp] at h
      rw [norm_formOf]
      exact h
    have rest := abs_real_inner_le_norm (tensorOf (residual - formData features wave part))
      (formOf other first second third)
    have split : tensorOf residual = tensorOf (formData features wave part) +
        tensorOf (residual - formData features wave part) := by
      rw [← tensorOf_add, add_sub_cancel]
    rw [split, inner_add_left]
    refine (abs_add_le _ _).trans ?_
    have one := mul_le_mul_of_nonneg_right residual_near
      (norm_nonneg (formOf other first second third))
    have two := mul_le_mul_of_nonneg_left value
      (add_nonneg (mul_nonneg (Real.sqrt_nonneg featureMass) (Real.sqrt_nonneg mass)) error_nonneg)
    linarith

end Bounds

/-- **A run with a small rate stays within reach**, with explicit numbers. The three functions are
at most `reachOf total margin` in size at every step, the error falls by half the rate times the
squared length of the gradient, and the differences of the squared sizes move by at most twice the
rate times the fall of the error. -/
lemma dataDescend_stays {features : D → A → ℂ} {residual : D → B → C → ℂ}
    {low bound strength gain root margin total rate : ℝ}
    (bounded : IsBounded (formOf features (B := B) (C := C)) (tensorOf residual) low bound strength)
    (margin_pos : 0 < margin) (gain_pos : 0 < gain) (root_nonneg : 0 ≤ root)
    (root_sq : root ^ 2 ≤ margin ^ 3) (low_ge : 361 / 400 * gain ≤ low ^ 2)
    (bound_le : bound ^ 2 ≤ 441 / 400 * gain) (strength_le : strength ≤ 53 / 50 * gain * root)
    {start : ProductUnit A B C} (start_le : ∑ role, roleSize start role ≤ total)
    (rate_pos : 0 < rate) (small : 64 * gain * (total + margin) ^ 2 * rate ≤ 1) (step : ℕ) :
    let run := fun step => (dataDescend rate features residual)^[step] start
    Within (reachOf total margin) (vectorsOf (run step)) ∧
      dataError features residual (run (step + 1)) ≤ dataError features residual (run step) -
        rate / 2 * lengthSq (vectorsOf (dataGradient features residual (run step))) ∧
      ∀ role other, |roleSize (run step) role - roleSize (run step) other -
          (roleSize start role - roleSize start other)| ≤
        2 * rate *
          (dataError features residual start - dataError features residual (run step)) := by
  intro run
  have total_nonneg : 0 ≤ total := (sum_nonneg fun role _ => roleSize_nonneg _ role).trans start_le
  have volume_sq : 27 * volumeOf (vectorsOf start) ^ 2 ≤ total ^ 3 := by
    rw [volumeOf_sq, lengths_vectorsOf]
    refine (mul_mul_le_cube (roleSize_nonneg _ _) (roleSize_nonneg _ _)
      (roleSize_nonneg _ _)).trans ?_
    rw [Fin.sum_univ_three] at start_le
    exact pow_le_pow_left₀ (add_nonneg (add_nonneg (roleSize_nonneg _ _) (roleSize_nonneg _ _))
      (roleSize_nonneg _ _)) start_le 3
  obtain ⟨rate_small, room_large, reach_large⟩ := room_fits total_nonneg margin_pos gain_pos
    root_nonneg (volumeOf_nonneg (vectorsOf start)) volume_sq root_sq rate_pos small bounded.low_pos
    bounded.strength_nonneg low_ge bounded.triple.bound_nonneg bound_le strength_le
  have spread (role other : Fin 3) :
      |lengths (vectorsOf start) role - lengths (vectorsOf start) other| ≤ total := by
    have one := single_le_sum (fun role _ => roleSize_nonneg start role) (mem_univ role)
    have two := single_le_sum (fun role _ => roleSize_nonneg start role) (mem_univ other)
    rw [lengths_vectorsOf, abs_le]
    constructor <;> linarith [roleSize_nonneg start role, roleSize_nonneg start other]
  have h := (isDescent_dataDescend features residual rate start).stays bounded rate_pos
    (rate_small.trans (by norm_num)) (reachOf_pos total_nonneg margin_pos).le spread (by positivity)
    room_large le_rfl reach_large step
  simpa only [tripleError_vectorsOf, lengths_vectorsOf, Function.iterate_zero_apply] using h

end Transformer.TwoBases.SelfFound
