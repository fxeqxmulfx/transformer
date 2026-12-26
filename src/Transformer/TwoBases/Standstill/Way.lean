module

public import Transformer.TwoBases.Standstill.Network

/-!
# One way through the network

Source: `experiments/capri_milli_convergence/task.md`, *The standstill*, for the network of
`Network`.

`wayTable` is what one unit of each layer adds to the scores: a function of `a` times one of `b`, of
`c` and of the candidate. `unitTable_eq_sum` writes the scores of the two layers as a sum of such
tables.

* `norm_unitTable_le`: the scores are no longer than the sixth power of the mean size of the
  weights.
* `inner_wayTable_pairScores`: a way whose functions of `a`, `b` and `c` add up to `0` shares
  nothing with the tables of two numbers.
-/

@[expose] public section

namespace Transformer.TwoBases.Standstill

open Finset InnerProductSpace
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum (Question answer fact97)
open Transformer.TwoBases.SelfFound (AllWeights jointScores)

attribute [local instance] fact97

/-- What one way through the network adds to the scores. -/
noncomputable def wayTable (numerator : ZMod 97 → ℂ) (denominator : (ZMod 97)ˣ → ℂ)
    (summand out : ZMod 97 → ℂ) : ScoreTable :=
  WithLp.toLp 2 fun place => (numerator place.1.1.1 * out place.2) *
    (denominator place.1.1.2 * summand place.1.2)

/-- Its size is the product of the sizes of the four functions. -/
lemma norm_wayTable (numerator : ZMod 97 → ℂ) (denominator : (ZMod 97)ˣ → ℂ)
    (summand out : ZMod 97 → ℂ) : ‖wayTable numerator denominator summand out‖ =
      (partSize numerator * partSize out) * (partSize denominator * partSize summand) := by
  refine (pow_left_inj₀ (norm_nonneg _) (mul_nonneg (mul_nonneg (partSize_nonneg _)
    (partSize_nonneg _)) (mul_nonneg (partSize_nonneg _) (partSize_nonneg _))) two_ne_zero).1 ?_
  rw [EuclideanSpace.norm_sq_eq, mul_pow, mul_pow, mul_pow, sq_partSize, sq_partSize, sq_partSize,
    sq_partSize]
  refine (Fintype.sum_prod_type _).trans ((sum_question _).trans ?_)
  have term (first : ZMod 97) (second : (ZMod 97)ˣ) (third candidate : ZMod 97) :
      ‖wayTable numerator denominator summand out (((first, second), third), candidate)‖ ^ 2 =
        ‖numerator first‖ ^ 2 * (‖denominator second‖ ^ 2 * (‖summand third‖ ^ 2 *
          ‖out candidate‖ ^ 2)) := by
    simp only [wayTable, norm_mul]
    ring
  simp only [term, ← mul_sum, ← sum_mul]
  ring

variable {k l : Type*} [Fintype k] [Fintype l]

/-- The scores of the two layers are a sum over the ways. -/
lemma unitTable_eq_sum (weights : AllWeights k l) : unitTable weights = ∑ second, ∑ first,
    (∑ channel, readPart weights second channel * writePart weights first channel) •
      wayTable (numeratorPart weights first) (denominatorPart weights first)
        (summandPart weights second) (outPart weights second) := by
  ext place
  simp only [unitTable, jointScores_eq, wayTable, WithLp.ofLp_sum, WithLp.ofLp_smul,
    Finset.sum_apply, Pi.smul_apply, smul_eq_mul]

/-- **The scores are no longer than the sixth power of the mean size of the weights**, whatever the
widths. -/
theorem norm_unitTable_le (weights : AllWeights k l) :
    ‖unitTable weights‖ ≤ partMean 6 weights ^ 6 := by
  have mean : partMean 6 weights ^ 6 = (‖weights‖ ^ 2 / 6) ^ 3 := by
    rw [partMean, show 6 = 2 * 3 from rfl, pow_mul, Real.sq_sqrt (by positivity)]
    norm_num
  rw [mean, unitTable_eq_sum]
  refine (norm_sum_le _ _).trans ((sum_le_sum fun second _ => (norm_sum_le _ _).trans
    (sum_le_sum fun first _ => ?_)).trans (sum_ways_le weights))
  rw [norm_smul, norm_wayTable]
  exact mul_le_mul_of_nonneg_right (norm_sum_mul_le_partSize _ _) (mul_nonneg (mul_nonneg
    (partSize_nonneg _) (partSize_nonneg _)) (mul_nonneg (partSize_nonneg _) (partSize_nonneg _)))

/-- The inner product of two tables of scores. -/
lemma inner_scoreTable (first second : ScoreTable) : ⟪first, second⟫_ℝ =
    (∑ question, ∑ candidate, conj (first (question, candidate)) *
      second (question, candidate)).re := by
  rw [PiLp.inner_apply, Fintype.sum_prod_type, Complex.re_sum]
  refine sum_congr rfl fun question _ => ?_
  rw [Complex.re_sum]
  exact sum_congr rfl fun candidate _ => congrArg Complex.re (mul_comm _ _)

/-- **A way whose functions of `a`, `b` and `c` add up to `0` shares nothing with the tables.** -/
theorem inner_wayTable_pairScores {numerator : ZMod 97 → ℂ} {denominator : (ZMod 97)ˣ → ℂ}
    {summand : ZMod 97 → ℂ} (numerator_sum : ∑ number, numerator number = 0)
    (denominator_sum : ∑ number, denominator number = 0)
    (summand_sum : ∑ number, summand number = 0)
    (out : ZMod 97 → ℂ) (table : PairTables) :
    ⟪wayTable numerator denominator summand out, pairScores table⟫_ℝ = 0 := by
  have first_zero := congrArg conj numerator_sum
  have second_zero := congrArg conj denominator_sum
  have third_zero := congrArg conj summand_sum
  rw [map_sum, map_zero] at first_zero second_zero third_zero
  have term (first : ZMod 97) (second : (ZMod 97)ˣ) (third candidate : ZMod 97) :
      conj (wayTable numerator denominator summand out (((first, second), third), candidate)) *
          pairScores table (((first, second), third), candidate) =
        conj (summand third) * (conj (numerator first) * conj (denominator second) *
            conj (out candidate) * table (.inl (first, second, candidate))) +
          conj (denominator second) * (conj (numerator first) * conj (summand third) *
            conj (out candidate) * table (.inr (.inl (first, third, candidate)))) +
          conj (numerator first) * (conj (denominator second) * conj (summand third) *
            conj (out candidate) * table (.inr (.inr (second, third, candidate)))) := by
    rw [pairScores_apply]
    simp only [wayTable, map_mul]
    ring
  rw [inner_scoreTable, sum_question]
  simp only [term, sum_add_distrib]
  have one (first : ZMod 97) (second : (ZMod 97)ˣ) : ∑ third, ∑ candidate, conj (summand third) *
      (conj (numerator first) * conj (denominator second) * conj (out candidate) *
        table (.inl (first, second, candidate))) = 0 := by
    rw [sum_comm]
    exact sum_eq_zero fun candidate _ => by rw [← sum_mul, third_zero, zero_mul]
  have two (first : ZMod 97) : ∑ second, ∑ third, ∑ candidate, conj (denominator second) *
      (conj (numerator first) * conj (summand third) * conj (out candidate) *
        table (.inr (.inl (first, third, candidate)))) = 0 := by
    simp only [← mul_sum, ← sum_mul]
    rw [second_zero, zero_mul]
  have three : ∑ first, ∑ second, ∑ third, ∑ candidate, conj (numerator first) *
      (conj (denominator second) * conj (summand third) * conj (out candidate) *
        table (.inr (.inr (second, third, candidate)))) = 0 := by
    simp only [← mul_sum, ← sum_mul]
    rw [first_zero, zero_mul]
  simp only [one, two, three, sum_const_zero, add_zero, Complex.zero_re]

end Transformer.TwoBases.Standstill
