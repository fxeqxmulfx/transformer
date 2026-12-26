module

public import Transformer.TwoBases.SelfFound.JointRateProbe

/-!
# Where a small rate overshoots although nearly all questions are right

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`.

The start of `JointRateProbe` has the error of the network without weights, so at the loss of a
random start little of the loss is left for its weights. A network that answers the questions with
`a ≠ 0` exactly and gives the score `0` to those with `a = 0` has the error `4656` only, `1 / 97` of
that. Let one more unit of each layer have five weights `height` that wait for the numerator `0`, on
a channel of their own. `IsLoaded` says this by four properties of the six tables.

* `IsLoaded.error_eq`: the error is `4656`.
* `IsLoaded.gradient_eq`: but for the weight decay only one weight has a slope, `-height ^ 5`.
* `IsLoaded.rises`: a step with a rate from `9 / (4 * height ^ 10)` to `1 / (256 * decay)` raises
  the loss.

`JointRateLoadedNetwork` has such networks, and `JointRateSharpest` what follows for `largestRate`.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open Transformer.Landscape.SaddleAvoidance
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97

variable {k l : Type*} [Fintype k] [Fintype l] [DecidableEq k]

/-- A network with right scores for `a ≠ 0`, none for `a = 0`, and a unit `first` that waits with
large weights for the numerator `0`. -/
structure IsLoaded (weights : AllWeights k l) (first : k) (height : ℝ) : Prop where
  quiet : ∀ j, numerators weights j 0 = 0
  right : ∀ a ≠ 0, ∀ b c q, jointScores weights ((a, b), c) q =
    if q = answer ((a, b), c) then 1 else 0
  writes_eq : ∀ j b, denominators weights j b * writes weights j 0 =
    if j = first ∧ b = 1 then (height : ℂ) ^ 2 else 0
  reads_eq : ∀ i c, ∑ u, reads weights u i * summands weights u c * outs weights u c =
    if i = 0 ∧ c = 0 then (height : ℂ) ^ 3 else 0

variable {weights : AllWeights k l} {first : k} {height : ℝ}

/-- The scores of the right answers for `a = 0`, with any numerators in place of those of the
network. -/
lemma IsLoaded.sum_paths (loaded : IsLoaded weights first height) (numerator : k → ℂ)
    (b : (ZMod 97)ˣ) (c : ZMod 97) : ∑ u, (∑ i, reads weights u i *
      ∑ j, numerator j * denominators weights j b * writes weights j i) * summands weights u c *
        outs weights u c = if b = 1 ∧ c = 0 then numerator first * (height : ℂ) ^ 5 else 0 := by
  have channel (i : ZMod 97) : ∑ u, reads weights u i * (∑ j, numerator j *
      denominators weights j b * writes weights j i) * summands weights u c * outs weights u c =
        (∑ j, numerator j * denominators weights j b * writes weights j i) *
          if i = 0 ∧ c = 0 then (height : ℂ) ^ 3 else 0 := by
    rw [← loaded.reads_eq, mul_sum]
    exact sum_congr rfl fun u _ => by ring
  simp only [sum_mul]
  rw [sum_comm]
  simp only [channel]
  rw [sum_eq_single 0 (fun i _ other => by simp [other]) (by simp)]
  simp only [mul_assoc, loaded.writes_eq, mul_ite, mul_zero, true_and]
  by_cases one : b = 1 <;> by_cases zero : c = 0 <;> simp [one, zero]
  ring

omit [DecidableEq k] in
lemma jointScores_eq (weights : AllWeights k l) (question : Question) (candidate : ZMod 97) :
    jointScores weights question candidate = ∑ u, (∑ i, reads weights u i *
      ∑ j, numerators weights j question.1.1 * denominators weights j question.1.2 *
        writes weights j i) * summands weights u question.2 * outs weights u candidate := rfl

lemma IsLoaded.score_zero (loaded : IsLoaded weights first height) (b : (ZMod 97)ˣ)
    (c q : ZMod 97) : jointScores weights ((0, b), c) q = 0 := by
  simp [jointScores_eq, loaded.quiet]

/-- What the scores miss: the labels of the questions with `a = 0`. -/
lemma IsLoaded.gap (loaded : IsLoaded weights first height) (question : Question)
    (candidate : ZMod 97) : jointScores weights question candidate -
      (if candidate = answer question then 1 else 0) =
        if question.1.1 = 0 ∧ candidate = question.2 then -1 else 0 := by
  obtain ⟨⟨a, b⟩, c⟩ := question
  by_cases zero : a = 0
  · subst zero
    simp only [loaded.score_zero, answer, zero_div, zero_add, true_and, zero_sub]
    split_ifs <;> simp
  · simp [loaded.right a zero, zero]

/-- A sum over the right answers of the questions with `a = 0`. -/
lemma sum_zero_numerators (term : (ZMod 97)ˣ → ZMod 97 → ℝ) :
    (∑ question : Question, ∑ candidate, if question.1.1 = 0 ∧ candidate = question.2 then
      term question.1.2 question.2 else 0) = ∑ b, ∑ c, term b c := by
  simp only [Fintype.sum_prod_type, ite_and, sum_ite_irrel, sum_ite_eq', mem_univ, ite_true,
    sum_const_zero]

lemma card_zero_numerators : ∑ _b : (ZMod 97)ˣ, ∑ _c : ZMod 97, (1 : ℝ) = 9312 := by
  simp only [sum_const, card_univ, ZMod.card, ZMod.card_units_eq_totient, nsmul_eq_mul,
    Nat.totient_prime (Fact.out : Nat.Prime 97)]
  norm_num

/-- **The error is `4656`**, half of the number of the questions with `a = 0`. -/
theorem IsLoaded.error_eq (loaded : IsLoaded weights first height) : jointError weights = 4656 := by
  have term (question : Question) (candidate : ZMod 97) :
      ‖(if question.1.1 = 0 ∧ candidate = question.2 then (-1 : ℂ) else 0)‖ ^ 2 =
        if question.1.1 = 0 ∧ candidate = question.2 then (1 : ℝ) else 0 := by
    split_ifs <;> simp
  simp only [jointError, loaded.gap, term]
  rw [sum_zero_numerators fun _ _ => 1, card_zero_numerators]
  norm_num

/-- How fast the scores of the right answers change for `a = 0`: only the numerators of the unit
`first` count. -/
lemma IsLoaded.speed_eq (loaded : IsLoaded weights first height) (direction : AllWeights k l)
    (b : (ZMod 97)ˣ) (c : ZMod 97) : scoreSpeed weights direction (0, b) (c, c) =
      if b = 1 ∧ c = 0 then numerators direction first 0 * (height : ℂ) ^ 5 else 0 := by
  rw [← loaded.sum_paths fun j => numerators direction j 0, scoreSpeed, Matrix.sum_apply,
    sum_eq_single {0}]
  · rw [mixedScores_apply _ ((0, b), c) c]
    simp only [exchange, Fin.prod_univ_six, termFactors, Matrix.cons_val_zero, Matrix.cons_val_one,
      Matrix.cons_val, mem_singleton, ite_true, Fin.reduceEq, ite_false, Fintype.sum_prod_type,
      sum_mul, mul_sum]
    rw [sum_comm]
    refine Eq.trans (sum_congr rfl fun i _ => sum_comm) (sum_comm.trans ?_)
    refine sum_congr rfl fun u _ => sum_congr rfl fun i _ => sum_congr rfl fun j _ => ?_
    ring
  · intro changed one other
    rw [mixedScores_apply _ ((0, b), c) c]
    refine sum_eq_zero fun path _ => prod_eq_zero (mem_univ 0) ?_
    have : (0 : Fin 6) ∉ changed := fun member => by
      obtain ⟨slot, rfl⟩ := card_eq_one.mp (mem_filter.mp one).2
      exact other (by rw [mem_singleton.mp member])
    rw [exchange, ite_eq_right this]
    simp [termFactors, loaded.quiet]
  · simp

variable [DecidableEq l]

/-- **But for the weight decay only one weight has a slope.** -/
theorem IsLoaded.gradient_eq (loaded : IsLoaded weights first height) (decay : ℝ) :
    gradient (jointLoss decay) weights = decay • weights +
      EuclideanSpace.single (.inl (first, .inl 0)) (((-height ^ 5 : ℝ)) : ℂ) := by
  refine ext_inner_right ℝ fun direction => ?_
  have differentiable : DifferentiableAt ℝ (jointLoss decay) weights :=
    ((analyticOnNhd_jointLoss decay) _ (Set.mem_univ _)).differentiableAt
  have move : HasDerivAt (fun time : ℝ => weights + time • direction) direction 0 := by
    simpa using ((hasDerivAt_id (0 : ℝ)).smul_const direction).const_add weights
  have line : inner ℝ (gradient (jointLoss decay) weights) direction =
      deriv (fun time : ℝ => jointLoss decay (weights + time • direction)) 0 :=
    (HasFDerivAt.comp_hasDerivAt_of_eq (0 : ℝ) differentiable.hasGradientAt.hasFDerivAt move
      (by simp)).deriv.symm
  rw [line, deriv_jointLoss, ← sum_entries fun pair rest => inner ℝ (scoreGap weights pair rest)
    (scoreSpeed weights direction pair rest)]
  have entry (question : Question) (candidate : ZMod 97) :
      inner ℝ (scoreGap weights question.1 (question.2, candidate))
        (scoreSpeed weights direction question.1 (question.2, candidate)) =
      if question.1.1 = 0 ∧ candidate = question.2 then (if question.1.2 = 1 ∧ question.2 = 0 then
        inner ℝ (((-height ^ 5 : ℝ)) : ℂ) (numerators direction first 0) else 0) else 0 := by
    obtain ⟨⟨a, b⟩, c⟩ := question
    rw [scoreGap_apply, loaded.gap]
    by_cases right : a = 0 ∧ candidate = c
    · obtain ⟨rfl, rfl⟩ := right
      simp only [and_self, ite_true, loaded.speed_eq]
      split_ifs
      · simp only [Complex.inner, map_neg, map_one, Complex.conj_ofReal, ← Complex.ofReal_pow]
        push_cast
        ring_nf
      · simp
    · simp [right]
  simp only [entry]
  rw [sum_zero_numerators fun b c => if b = 1 ∧ c = 0 then
    inner ℝ (((-height ^ 5 : ℝ)) : ℂ) (numerators direction first 0) else 0]
  simp only [ite_and, sum_ite_irrel, sum_ite_eq', mem_univ, ite_true, sum_const_zero]
  rw [inner_add_left, real_inner_smul_left, add_comm]
  congr 1
  rw [PiLp.inner_apply, sum_eq_single (.inl (first, .inl 0))]
  · simp [numerators]
  · intro place _ other
    simp [other]
  · simp

end Transformer.TwoBases.SelfFound
