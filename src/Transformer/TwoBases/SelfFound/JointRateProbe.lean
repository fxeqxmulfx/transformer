module

public import Transformer.TwoBases.SelfFound.JointRateBend
public import Transformer.TwoBases.SelfFound.JointSmooth

/-!
# Where a small rate overshoots: five large weights and one that is zero

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`.

* `deriv_jointLoss`: the slope of the loss along a line.
* `probe top height`: one unit of each layer, joined by the channel `0`. The unit of the first layer
  has the weight `top` for the numerator `0`, all its other weights and those of the second unit are
  `height`, at the denominator `1` and at `0`. All other weights are `0`.
* `jointError_probe`: this network gives one score, `top * height ^ 5`, to a right answer.
* `gradient_probe`: at `probe 0 height` the gradient of the loss is
  `probe (-height ^ 5) (decay * height)`.

`JointRateSharp` computes the loss after a step from there.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix
open Transformer.Landscape.SaddleAvoidance
open Transformer.Grokking.FlatSpectrum
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97

variable {k l : Type*} [Fintype k] [Fintype l]

/-- **The slope of the loss along a line.** -/
theorem deriv_jointLoss (decay : ℝ) (weights direction : AllWeights k l) :
    deriv (fun time : ℝ => jointLoss decay (weights + time • direction)) 0 =
      ∑ pair, ∑ rest,
          inner ℝ (scoreGap weights pair rest) (scoreSpeed weights direction pair rest) +
        decay * inner ℝ weights direction := by
  have move : HasDerivAt (fun time : ℝ => weights + time • direction) direction 0 := by
    simpa using ((hasDerivAt_id (0 : ℝ)).smul_const direction).const_add weights
  have scoreMoves (question : Question) (candidate : ZMod 97) :
      HasDerivAt (fun time : ℝ => jointScores (weights + time • direction) question candidate)
        (scoreSpeed weights direction question.1 (question.2, candidate)) 0 := by
    simp only [jointScores_line]
    rw [scoreSpeed, Matrix.sum_apply, ← sum_first]
    exact hasDerivAt_polynomial (fun changed => mixedScores (exchange weights direction changed)
      question.1 (question.2, candidate)) card 0
  refine ((((HasDerivAt.fun_sum (u := (univ : Finset Question)) fun question _ =>
    HasDerivAt.fun_sum (u := (univ : Finset (ZMod 97))) fun candidate _ =>
      ((scoreMoves question candidate).sub_const
        (if candidate = answer question then 1 else 0)).norm_sq).const_mul (1 / 2 : ℝ)).fun_add
          (move.norm_sq.const_mul (decay / 2))).deriv).trans ?_
  rw [← sum_entries fun pair rest => inner ℝ (scoreGap weights pair rest)
    (scoreSpeed weights direction pair rest)]
  simp only [zero_smul, add_zero, scoreGap_apply, ← mul_sum]
  ring

/-- One unit of each layer, with one weight `top` and five weights `height`. -/
noncomputable def probe [DecidableEq k] [DecidableEq l] (first : k) (second : l)
    (top height : ℝ) : AllWeights k l :=
  WithLp.toLp 2 (Sum.elim
    (fun place => if place.1 = first then
      Sum.elim (fun a => if a = 0 then (top : ℂ) else 0)
        (Sum.elim (fun b => if b = 1 then (height : ℂ) else 0)
          fun i => if i = 0 then (height : ℂ) else 0) place.2 else 0)
    fun place => if place.1 = second then
      Sum.elim (fun i => if i = 0 then (height : ℂ) else 0)
        (Sum.elim (fun c => if c = 0 then (height : ℂ) else 0)
          fun q => if q = 0 then (height : ℂ) else 0) place.2 else 0)

variable [DecidableEq k] [DecidableEq l] (first : k) (second : l) (top height : ℝ)

omit [Fintype k] [Fintype l] in
lemma probe_add (other_top other_height scale : ℝ) :
    probe first second top height + scale • probe first second other_top other_height =
      probe first second (top + scale * other_top) (height + scale * other_height) := by
  ext place
  rcases place with ⟨j, a | b | i⟩ | ⟨u, i | c | q⟩ <;>
    simp only [probe, PiLp.add_apply, PiLp.smul_apply, Complex.real_smul, Sum.elim_inl,
      Sum.elim_inr] <;> split_ifs <;> push_cast <;> ring

lemma norm_sq_probe : ‖probe first second top height‖ ^ 2 = top ^ 2 + 5 * height ^ 2 := by
  rw [EuclideanSpace.norm_sq_eq, Fintype.sum_sum_type, Fintype.sum_prod_type,
    Fintype.sum_prod_type]
  simp only [probe, Sum.elim_inl, Sum.elim_inr, Fintype.sum_sum_type, apply_ite norm,
    ite_pow, norm_zero, Complex.norm_real, Real.norm_eq_abs, sq_abs, sum_ite_irrel, sum_ite_eq',
    mem_univ, ite_true, sum_const_zero, zero_pow two_ne_zero]
  ring

lemma jointScores_probe (question : Question) (candidate : ZMod 97) :
    jointScores (probe first second top height) question candidate =
      if question = ((0, 1), 0) ∧ candidate = 0 then ((top * height ^ 5 : ℝ) : ℂ) else 0 := by
  obtain ⟨⟨a, b⟩, c⟩ := question
  simp only [jointScores, twoLayerScores, probe, Sum.elim_inl, Sum.elim_inr, ite_mul, mul_ite,
    zero_mul, mul_zero, sum_ite_eq', mem_univ, ite_true, Prod.mk.injEq]
  split_ifs <;> simp_all
  ring

/-- The half squared error of this network. -/
lemma jointError_probe : jointError (probe first second top height) =
    451632 + ((top * height ^ 5 - 1) ^ 2 - 1) / 2 := by
  have entry (question : Question) (candidate : ZMod 97) :
      ‖jointScores (probe first second top height) question candidate -
        if candidate = answer question then 1 else 0‖ ^ 2 =
          (if candidate = answer question then 1 else 0) +
            if question = ((0, 1), 0) ∧ candidate = 0 then (top * height ^ 5 - 1) ^ 2 - 1
              else 0 := by
    rw [jointScores_probe]
    by_cases own : question = ((0, 1), 0) ∧ candidate = 0
    · obtain ⟨rfl, rfl⟩ := own
      have right : (0 : ZMod 97) = answer ((0, 1), 0) := by simp [answer]
      have all : ((((0, 1), 0) : Question) = ((0, 1), 0) ∧ (0 : ZMod 97) = 0) := ⟨rfl, rfl⟩
      rw [ite_eq_left all, ite_eq_left all, ite_eq_left right, ite_eq_left right,
        ← Complex.ofReal_one, ← Complex.ofReal_sub, Complex.norm_real, Real.norm_eq_abs, sq_abs]
      ring
    · rw [ite_eq_right own, ite_eq_right own]
      split_ifs <;> simp
  simp only [jointError, entry, sum_add_distrib, sum_ite_eq', mem_univ, ite_true, ite_and,
    sum_ite_irrel, sum_const_zero, sum_const, card_univ, Fintype.card_prod, ZMod.card,
    ZMod.card_units_eq_totient, nsmul_eq_mul, Nat.totient_prime (Fact.out : Nat.Prime 97)]
  push_cast
  ring

/-- How fast the scores change at `probe 0 height`: only the first table counts. -/
lemma scoreSpeed_probe (direction : AllWeights k l) (question : Question) (candidate : ZMod 97) :
    scoreSpeed (probe first second 0 height) direction question.1 (question.2, candidate) =
      if question.1.2 = 1 ∧ question.2 = 0 ∧ candidate = 0 then
        direction (.inl (first, .inl question.1.1)) * (height : ℂ) ^ 5 else 0 := by
  rw [scoreSpeed, Matrix.sum_apply, sum_eq_single {0}]
  · rw [mixedScores_apply]
    simp only [exchange, Fin.prod_univ_six, termFactors, Matrix.cons_val_zero, Matrix.cons_val_one,
      Matrix.cons_val, mem_singleton, ite_true, numerators, denominators, writes, reads, summands,
      outs, probe, Fin.reduceEq, ite_false, Sum.elim_inl, Sum.elim_inr, Fintype.sum_prod_type,
      mul_ite, ite_mul, zero_mul, mul_zero, sum_ite_eq', sum_ite_irrel, sum_const_zero, mem_univ,
      ite_and]
    split_ifs <;> ring
  · intro changed one other
    rw [mixedScores_apply]
    refine sum_eq_zero fun path _ => prod_eq_zero (mem_univ 0) ?_
    have : (0 : Fin 6) ∉ changed := fun member => by
      obtain ⟨slot, rfl⟩ := card_eq_one.mp (mem_filter.mp one).2
      exact other (by rw [mem_singleton.mp member])
    rw [exchange, ite_eq_right this]
    simp [termFactors, numerators, probe]
  · simp

/-- **The gradient of the loss at `probe 0 height`.** -/
theorem gradient_probe (decay : ℝ) : gradient (jointLoss decay) (probe first second 0 height) =
    probe first second (-height ^ 5) (decay * height) := by
  refine ext_inner_right ℝ fun direction => ?_
  have differentiable : DifferentiableAt ℝ (jointLoss decay) (probe first second 0 height) :=
    ((analyticOnNhd_jointLoss decay) _ (Set.mem_univ _)).differentiableAt
  have line : inner ℝ (gradient (jointLoss decay) (probe first second 0 height)) direction =
      deriv (fun time : ℝ =>
        jointLoss decay (probe first second 0 height + time • direction)) 0 := by
    have move : HasDerivAt (fun time : ℝ => probe first second 0 height + time • direction)
        direction 0 := by
      simpa using ((hasDerivAt_id (0 : ℝ)).smul_const direction).const_add
        (probe first second 0 height)
    exact (HasFDerivAt.comp_hasDerivAt_of_eq (0 : ℝ) differentiable.hasGradientAt.hasFDerivAt move
      (by simp)).deriv.symm
  rw [line, deriv_jointLoss, ← sum_entries fun pair rest => inner ℝ
    (scoreGap (probe first second 0 height) pair rest)
    (scoreSpeed (probe first second 0 height) direction pair rest)]
  have parts : probe first second (-height ^ 5) (decay * height) =
      probe first second (-height ^ 5) 0 + decay • probe first second 0 height := by
    rw [probe_add, mul_zero, add_zero, zero_add]
  have own : inner ℝ (probe first second (-height ^ 5) 0) direction =
      inner ℝ ((-height ^ 5 : ℝ) : ℂ) (direction (.inl (first, .inl 0))) := by
    rw [PiLp.inner_apply, sum_eq_single (.inl (first, .inl 0))]
    · simp [probe]
    · intro place _ other
      have : probe first second (-height ^ 5) 0 place = 0 := by
        rcases place with ⟨j, a | b | i⟩ | ⟨u, i | c | q⟩ <;> simp [probe]
        exact fun one two => absurd (by rw [one, two]) other
      rw [this, inner_zero_left]
    · simp
  rw [parts, inner_add_left, real_inner_smul_left, own]
  have entry (question : Question) (candidate : ZMod 97) :
      inner ℝ (scoreGap (probe first second 0 height) question.1 (question.2, candidate))
        (scoreSpeed (probe first second 0 height) direction question.1 (question.2, candidate)) =
      if question = ((0, 1), 0) ∧ candidate = 0 then
        inner ℝ ((-height ^ 5 : ℝ) : ℂ) (direction (.inl (first, .inl 0))) else 0 := by
    obtain ⟨⟨a, b⟩, c⟩ := question
    rw [scoreSpeed_probe, scoreGap_apply, jointScores_probe]
    by_cases side : b = 1 ∧ c = 0 ∧ candidate = 0
    · obtain ⟨rfl, rfl, rfl⟩ := side
      by_cases zero : a = 0
      · subst zero
        simp [answer]
      · have wrong : (0 : ZMod 97) ≠ answer ((a, 1), 0) := by
          simpa [answer] using Ne.symm zero
        simp [wrong, zero]
    · rw [ite_eq_right side, inner_zero_right, ite_eq_right fun all => side (by simp_all)]
  simp only [entry, ite_and, sum_ite_irrel, sum_const_zero, sum_ite_eq', mem_univ, ite_true]

end Transformer.TwoBases.SelfFound
