module

public import Transformer.TwoBases.SelfFound.DescentReads
public import Transformer.TwoBases.SelfFound.DynamicsCurvature

/-!
# A unit without a last function is a strict saddle while the others read the table

Source: the question whether product units find the two bases of `a / b + c` by themselves, for the
rule `descend` of `TrainingDescent` on any table.

`isStrictSaddle_of_reads`: a critical unit whose last function is zero, while the first or the
second still reads the table, is a strict saddle. The loss falls when the last function and one of
the others grow together. The hypothesis is needed: when the other two functions hold only
characters that the table lacks, the loss does not curve down there, and `DescentReads` has to take
over.

`critical_of_fits`: a unit that reproduces the table is critical and no strict saddle.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter Topology
open scoped ComplexConjugate
open Transformer.Landscape.SaddleAvoidance

variable {A B C : Type*} [Fintype A] [Fintype B] [Fintype C]

/-- The squared size of a function along a line. -/
lemma size_line (time : ℝ) (function change : A → ℂ) :
    size (function + time • change) ^ 2 = size function ^ 2 +
      2 * time * (∑ a, conj (function a) * change a).re + time ^ 2 * size change ^ 2 := by
  simp only [size_sq, Complex.re_sum, mul_sum, ← sum_add_distrib]
  refine sum_congr rfl fun a _ => ?_
  simp only [Pi.add_apply, Pi.smul_apply, Complex.real_smul, Complex.sq_norm,
    Complex.normSq_apply, Complex.add_re, Complex.add_im, Complex.mul_re, Complex.mul_im,
    Complex.ofReal_re, Complex.ofReal_im, Complex.conj_re, Complex.conj_im]
  ring

private lemma correlation_line (table : A → B → C → ℂ) (left first : A → ℂ) (right second : B → ℂ)
    (third : C → ℂ) (time : ℝ) :
    correlation table (left + time • first, right + time • second, time • third) =
      time * correlation table (left, right, third) +
        time ^ 2 * (correlation table (left, second, third) +
          correlation table (first, right, third)) +
        time ^ 3 * correlation table (first, second, third) := by
  simp only [correlation, Complex.re_sum, mul_sum, ← sum_add_distrib]
  refine sum_congr rfl fun a _ => sum_congr rfl fun b _ => sum_congr rfl fun c _ => ?_
  simp only [Pi.add_apply, Pi.smul_apply, Complex.real_smul, Complex.add_re, Complex.add_im,
    Complex.mul_re, Complex.mul_im, Complex.ofReal_re, Complex.ofReal_im, Complex.conj_re,
    Complex.conj_im]
  ring

private lemma correlation_smul_third (table : A → B → C → ℂ) (left : A → ℂ) (right : B → ℂ)
    (third : C → ℂ) (scale : ℝ) : correlation table (left, right, scale • third) =
      scale * correlation table (left, right, third) := by
  simp only [correlation, Complex.re_sum, mul_sum]
  refine sum_congr rfl fun a _ => sum_congr rfl fun b _ => sum_congr rfl fun c _ => ?_
  simp only [Pi.smul_apply, Complex.real_smul, Complex.mul_re, Complex.mul_im, Complex.ofReal_re,
    Complex.ofReal_im, Complex.conj_re, Complex.conj_im]
  ring

/-- A critical unit without a last function is a strict saddle when the correlation can grow in the
last function and one of the others together. -/
lemma isStrictSaddle_of_bend {table : A → B → C → ℂ} {weights : UnitWeights A B C}
    (critical : gradient (tableLoss table) weights = 0) (last : (unitOf weights).2.2 = 0)
    {first : A → ℂ} {second : B → ℂ} {third : C → ℂ}
    (bends : 0 < correlation table ((unitOf weights).1, second, third) +
      correlation table (first, (unitOf weights).2.1, third)) :
    IsStrictSaddle (tableLoss table) weights := by
  set left := (unitOf weights).1 with hleft
  set right := (unitOf weights).2.1 with hright
  set bend := correlation table (left, second, third) + correlation table (first, right, third)
    with hbend
  have flat (other : C → ℂ) : correlation table (left, right, other) = 0 := by
    have pull := congrArg (fun unit => unit.2.2) (unitOf_gradient table weights)
    rw [critical, map_zero] at pull
    have none : pullAnswer table left right = 0 := by
      have h : (0 : C → ℂ) = ((size left ^ 2 * size right ^ 2 : ℝ) : ℂ) • (unitOf weights).2.2 -
        pullAnswer table left right := pull
      rw [last, smul_zero, zero_sub, eq_comm, neg_eq_zero] at h
      exact h
    rw [correlation_eq_answer, none]
    simp
  set room := size left ^ 2 * size right ^ 2 * size third ^ 2 with hroom
  have room_nonneg : 0 ≤ room := by positivity
  set scale := bend / (room + 1) with hscale
  have scale_pos : 0 < scale := div_pos bends (by positivity)
  have scale_le : scale * (room + 1) = bend := div_mul_cancel₀ _ (by positivity)
  obtain ⟨slopeLeft, leftLine⟩ : ∃ slope : ℝ, ∀ time : ℝ, size (left + time • first) ^ 2 =
      size left ^ 2 + 2 * time * slope + time ^ 2 * size first ^ 2 :=
    ⟨_, fun time => size_line time left first⟩
  obtain ⟨slopeRight, rightLine⟩ : ∃ slope : ℝ, ∀ time : ℝ, size (right + time • second) ^ 2 =
      size right ^ 2 + 2 * time * slope + time ^ 2 * size second ^ 2 :=
    ⟨_, fun time => size_line time right second⟩
  have empty : size (0 : C → ℂ) = 0 := (size_eq_zero_iff _).mpr rfl
  have sized (time : ℝ) : size (time • scale • third) ^ 2 =
      time ^ 2 * (scale ^ 2 * size third ^ 2) := by
    have h := size_line (time * scale) 0 third
    simp only [zero_add, mul_smul] at h
    rw [h]
    simp [size]
    ring
  refine isStrictSaddle_of_line (analyticOnNhd_tableLoss table).contDiff critical
    (direction := unitOf.symm (first, second, scale • third))
    (second := 1 / 2 * room * scale ^ 2 - scale * bend)
    (third := (slopeLeft * size right ^ 2 + slopeRight * size left ^ 2) *
      (scale ^ 2 * size third ^ 2) - scale * correlation table (first, second, third))
    (fourth := 1 / 2 * (size first ^ 2 * size right ^ 2 + size second ^ 2 * size left ^ 2 +
      4 * slopeLeft * slopeRight) * (scale ^ 2 * size third ^ 2))
    (fifth := (slopeLeft * size second ^ 2 + slopeRight * size first ^ 2) *
      (scale ^ 2 * size third ^ 2))
    (sixth := 1 / 2 * (size first ^ 2 * size second ^ 2) * (scale ^ 2 * size third ^ 2))
    ?_ fun time => ?_
  · nlinarith [mul_pos scale_pos bends, mul_pos scale_pos scale_pos]
  · have moved : unitOf (weights + time • unitOf.symm (first, second, scale • third)) =
        (left + time • first, right + time • second, time • scale • third) := by
      rw [map_add, map_smul, ContinuousLinearEquiv.apply_symm_apply]
      refine Prod.ext rfl (Prod.ext rfl ?_)
      show (unitOf weights).2.2 + time • scale • third = _
      rw [last, zero_add]
    rw [tableLoss, tableLoss, moved, squaredError_eq, squaredError_eq table (unitOf weights),
      correlation_line, correlation_smul_third, correlation_smul_third, correlation_smul_third,
      correlation_smul_third, leftLine, rightLine, sized, flat,
      show unitOf weights = (left, right, (unitOf weights).2.2) from rfl, flat, last]
    simp only [empty, hbend, hroom]
    ring

/-- **A critical unit without a last function is a strict saddle**, when one of the other two still
reads the table. -/
theorem isStrictSaddle_of_reads {table : A → B → C → ℂ} {weights : UnitWeights A B C}
    (critical : gradient (tableLoss table) weights = 0) (last : (unitOf weights).2.2 = 0)
    (reads : readLeft table (unitOf weights).1 ≠ 0 ∨ readRight table (unitOf weights).2.1 ≠ 0) :
    IsStrictSaddle (tableLoss table) weights := by
  classical
  have positive {value : ℂ} (nonzero : value ≠ 0) : 0 < (conj value * value).re := by
    rw [Complex.conj_mul', ← Complex.ofReal_pow, Complex.ofReal_re]
    exact pow_pos (norm_pos_iff.mpr nonzero) 2
  rcases reads with reads | reads
  · obtain ⟨b, reads⟩ := Function.ne_iff.mp reads
    obtain ⟨c, reads⟩ := Function.ne_iff.mp reads
    refine isStrictSaddle_of_bend critical last (first := 0) (second := Pi.single b 1)
      (third := Pi.single c (readLeft table (unitOf weights).1 b c)) ?_
    convert positive reads using 1
    simp only [correlation, Pi.single_apply]
    simp [readLeft, sum_mul, mul_assoc]
  · obtain ⟨a, reads⟩ := Function.ne_iff.mp reads
    obtain ⟨c, reads⟩ := Function.ne_iff.mp reads
    refine isStrictSaddle_of_bend critical last (first := Pi.single a 1) (second := 0)
      (third := Pi.single c (readRight table (unitOf weights).2.1 a c)) ?_
    convert positive reads using 1
    simp only [correlation, Pi.single_apply]
    simp [readRight, sum_mul, mul_assoc]

/-- A unit with one function only. It is critical, and its first function reads the table. -/
example := isStrictSaddle_of_reads (table := fun _ _ _ : Fin 1 => 1)
  (weights := unitOf.symm (1, 0, 0))
  (unitOf.injective (by
    rw [unitOf_gradient, map_zero]
    simp [unitGradient, pullLeft, pullRight, pullAnswer, size, Prod.ext_iff, funext_iff]))
  (by simp) (.inl (by simp [readLeft, funext_iff]))

/-- **A unit that reproduces the table is critical and no strict saddle**, for its loss is the
least. -/
theorem critical_of_fits {table : A → B → C → ℂ} {weights : UnitWeights A B C}
    (fits : squaredError table (unitOf weights) = 0) :
    gradient (tableLoss table) weights = 0 ∧ ¬ IsStrictSaddle (tableLoss table) weights := by
  have least : IsLocalMin (tableLoss table) weights := Eventually.of_forall fun other => by
    rw [tableLoss, fits]
    exact squaredError_nonneg table _
  refine ⟨?_, not_isStrictSaddle_of_isLocalMin (analyticOnNhd_tableLoss table).contDiff least⟩
  rw [gradient, least.fderiv_eq_zero, map_zero]

example := critical_of_fits (table := fun _ _ _ : Fin 1 => 1) (weights := unitOf.symm (1, 1, 1))
  (by simp [squaredError])

/-- `FallingRun.reads_of_fades` for a run that stands still at a unit without a last function: the
second one holds only what the table lacks, and the first one reads the table. -/
example := FallingRun.reads_of_fades (rate := 1) (table := fun _ b _ => if b = 0 then 1 else 0)
  (run := fun _ => ((1, Pi.single 1 1, 0) : ProductUnit (Fin 1) (Fin 2) (Fin 1)))
  ⟨fun _ => by simp [descend, pullLeft, pullRight, pullAnswer, size, Prod.ext_iff, funext_iff,
      Pi.single_apply],
    fun _ => by simp [unitGradient, roleSize, pullLeft, pullRight, pullAnswer, size,
      Pi.single_apply, Fin.sum_univ_three]⟩ one_pos tendsto_const_nhds (by simp)
  (by simp [Pi.single_eq_zero_iff]) rfl
  (fun _ zero => by simpa [readLeft] using congrFun (congrFun zero 0) 0)

end Transformer.TwoBases.SelfFound
