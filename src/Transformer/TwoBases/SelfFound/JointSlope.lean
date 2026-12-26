module

public import Transformer.TwoBases.SelfFound.JointFamily

/-!
# The scores along a line that leaves the networks with one wave and a table

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`.

* `readChange`: how fast the values that the unit of the second layer reads change along a line.
* `hasDerivAt_jointScores`: how fast the scores change along it. The units that the table does not
  use have three weights in every term, so to first order they do not count.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter Topology Asymptotics
open scoped ComplexConjugate
open Transformer.Landscape.SaddleAvoidance
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97

variable {k l : Type*} [Fintype k] [Fintype l] {living : Finset (ZMod 97)ˣ}
  {wave : AddChar (ZMod 97) ℂ} {place : living ↪ k} {unit : l}

/-- A function with a cubic bound is flat at `0`. -/
lemma hasDerivAt_zero_of_cubic {function : ℝ → ℂ} {bound : ℝ}
    (small : ∀ᶠ time in 𝓝 0, ‖function time‖ ≤ bound * |time| ^ 3) : HasDerivAt function 0 0 := by
  have start : function 0 = 0 := by
    have := small.self_of_nhds
    rwa [abs_zero, zero_pow three_ne_zero, mul_zero, norm_le_zero_iff] at this
  rw [hasDerivAt_iff_isLittleO_nhds_zero]
  simp only [zero_add, start, sub_zero, smul_zero]
  have cubic : function =O[𝓝 0] fun time : ℝ => time ^ 3 :=
    IsBigO.of_bound bound (small.mono fun time h => by simpa [abs_pow] using h)
  exact cubic.trans_isLittleO (by simpa using isLittleO_pow_id (𝕜 := ℝ) (n := 3) (by norm_num))

/-- Along a line from a network of the family the units without weights enter the scores only in the
third order. -/
lemma restSquares_line (first second : Fin 3 → ℂ) (direction : AllWeights k l) (time : ℝ) :
    restSquares place unit (tableNetwork wave place unit first second + time • direction) =
      time ^ 2 * restSquares place unit direction := by
  classical
  have scaled {A : Type} [Fintype A] {function other : A → ℂ}
      (h : ∀ x, function x = time • other x) : size function ^ 2 = time ^ 2 * size other ^ 2 := by
    simp only [size_sq_eq_sum, h, norm_smul, mul_pow, Real.norm_eq_abs, sq_abs, mul_sum]
  rw [restSquares, restSquares, mul_add, mul_sum, mul_sum]
  congr 1
  · refine sum_congr rfl fun j hj => ?_
    have h := first_table_eq_zero wave place unit first second (mem_filter.mp hj).2
    have h₁ : size (numerators (tableNetwork wave place unit first second +
        time • direction) j) ^ 2 = time ^ 2 * size (numerators direction j) ^ 2 :=
      scaled fun a => by simp [numerators, h]
    have h₂ : size (denominators (tableNetwork wave place unit first second +
        time • direction) j) ^ 2 = time ^ 2 * size (denominators direction j) ^ 2 :=
      scaled fun b => by simp [denominators, h]
    have h₃ : size (writes (tableNetwork wave place unit first second + time • direction) j) ^ 2 =
        time ^ 2 * size (writes direction j) ^ 2 := scaled fun channel => by simp [writes, h]
    rw [firstSquares, h₁, h₂, h₃, firstSquares]
    ring
  · refine sum_congr rfl fun u hu => ?_
    have h := second_table_eq_zero wave place unit first second (mem_filter.mp hu).2
    have h₁ : size (reads (tableNetwork wave place unit first second + time • direction) u) ^ 2 =
        time ^ 2 * size (reads direction u) ^ 2 := scaled fun channel => by simp [reads, h]
    have h₂ : size (summands (tableNetwork wave place unit first second + time • direction) u) ^ 2 =
        time ^ 2 * size (summands direction u) ^ 2 := scaled fun c => by simp [summands, h]
    have h₃ : size (outs (tableNetwork wave place unit first second + time • direction) u) ^ 2 =
        time ^ 2 * size (outs direction u) ^ 2 := scaled fun q => by simp [outs, h]
    rw [secondSquares, h₁, h₂, h₃, secondSquares]
    ring

/-- How what the chosen unit reads changes along a direction, at a network of the family. -/
noncomputable def readChange (wave : AddChar (ZMod 97) ℂ) (place : living ↪ k) (unit : l)
    (first second : Fin 3 → ℂ) (direction : AllWeights k l) (pair : Pair) : ℂ :=
  ∑ b : living, ((reads direction unit 0 * first 2 + second 0 * writes direction (place b) 0) *
      (first 0 * (((√97 : ℝ) : ℂ)⁻¹ * wave (pair.1 / ((b : (ZMod 97)ˣ) : ZMod 97)))) *
        (if (b : (ZMod 97)ˣ) = pair.2 then first 1 else 0) +
    second 0 * first 2 * (numerators direction (place b) pair.1 *
        (if (b : (ZMod 97)ˣ) = pair.2 then first 1 else 0) +
      first 0 * (((√97 : ℝ) : ℂ)⁻¹ * wave (pair.1 / ((b : (ZMod 97)ˣ) : ZMod 97))) *
        denominators direction (place b) pair.2))

/-- The scores along a line from a network of the family. -/
lemma hasDerivAt_jointScores (first second : Fin 3 → ℂ) (direction : AllWeights k l)
    (question : Question) (candidate : ZMod 97) :
    let point := tableNetwork wave place unit first second
    HasDerivAt (fun time : ℝ => jointScores (point + time • direction) question candidate)
      (readChange wave place unit first second direction question.1 *
          summands point unit question.2 * outs point unit candidate +
        livingRead place unit point question.1 * summands direction unit question.2 *
          outs point unit candidate +
        livingRead place unit point question.1 * summands point unit question.2 *
          outs direction unit candidate) 0 := by
  intro point
  have weight (index) : HasDerivAt (fun time : ℝ => (point + time • direction) index)
      (direction index) 0 := by
    have h : HasDerivAt (fun time : ℝ => point index + time • direction index)
        ((1 : ℝ) • direction index) 0 :=
      ((hasDerivAt_id (0 : ℝ)).smul_const (direction index)).const_add (point index)
    simpa using h
  have atZero (index) : (point + (0 : ℝ) • direction) index = point index := by simp
  have read : HasDerivAt (fun time : ℝ =>
      livingRead place unit (point + time • direction) question.1)
      (readChange wave place unit first second direction question.1) 0 := by
    have h := HasDerivAt.fun_sum (u := (univ : Finset living)) fun b _ =>
      ((HasDerivAt.fun_sum (u := (univ : Finset (ZMod 97))) fun channel _ =>
        (weight (.inr (unit, .inl channel))).fun_mul
          (weight (.inl (place b, .inr (.inr channel))))).fun_mul
        (weight (.inl (place b, .inl question.1.1)))).fun_mul
          (weight (.inl (place b, .inr (.inl question.1.2))))
    refine h.congr_deriv (sum_congr rfl fun b _ => ?_)
    simp only [atZero]
    have h₁ := numerators_table wave place unit first second b question.1.1
    have h₂ := denominators_table wave place unit first second b question.1.2
    have h₃ (channel) := writes_table wave place unit first second b channel
    have h₄ (channel) := reads_table wave place unit first second channel
    unfold numerators at h₁
    unfold denominators at h₂
    unfold writes at h₃
    unfold reads at h₄
    simp only [point, h₁, h₂, h₃, h₄, mul_ite, mul_zero, ite_mul, zero_mul, sum_add_distrib,
      sum_ite_eq', mem_univ, ite_true, reads, writes, numerators, denominators]
    split_ifs <;> ring
  have main := (read.fun_mul (weight (.inr (unit, .inr (.inl question.2))))).fun_mul
    (weight (.inr (unit, .inr (.inr candidate))))
  have rest : HasDerivAt (fun time : ℝ =>
      jointScores (point + time • direction) question candidate -
      livingRead place unit (point + time • direction) question.1 *
        summands (point + time • direction) unit question.2 *
          outs (point + time • direction) unit candidate) 0 0 := by
    set most := ‖point‖ + ‖direction‖ with hmost
    refine hasDerivAt_zero_of_cubic (bound := Fintype.card l * (97 * Fintype.card k) *
      (most ^ 3 * √(restSquares place unit direction) ^ 3)) ?_
    filter_upwards [Metric.ball_mem_nhds (0 : ℝ) one_pos] with time near
    have small : |time| ≤ 1 := by
      rw [Metric.mem_ball, dist_zero_right, Real.norm_eq_abs] at near
      exact near.le
    have weight_le (index) : ‖(point + time • direction) index‖ ≤ most := by
      refine (PiLp.norm_apply_le _ index).trans ((norm_add_le _ _).trans ?_)
      rw [norm_smul, Real.norm_eq_abs, hmost]
      exact add_le_add_right (mul_le_of_le_one_left (norm_nonneg _) small) _
    refine (norm_jointScores_sub_le place unit weight_le question candidate).trans_eq ?_
    rw [restSquares_line, Real.sqrt_mul (sq_nonneg time), Real.sqrt_sq_eq_abs]
    ring
  have total := main.fun_add rest
  refine (total.congr_deriv ?_).congr_of_eventuallyEq (Eventually.of_forall fun time => ?_)
  · simp only [zero_smul, add_zero, summands, outs]
    ring
  · simp only [summands, outs]
    ring

end Transformer.TwoBases.SelfFound
