module

public import Transformer.CapriMilli.Wide.Defs
public import Transformer.CapriMilli.Wide.StageBall
public import Transformer.Grokking.FlatSpectrum.Training.JointGradient

/-!
# A stage of the much wider Capri-Milli: the cross-entropy as a function of the write

Target T9b. For one question the row `base`, the rows of the classes and the scale are fixed, and
the cross-entropy is a function of the write alone. Its gradient in the write is

`costSlope = scale (Σ_a p_a rows a - rows target)`,

with `p` the softmax of the scores after the write (`hasDerivAt_cost`). Four facts are used:

* the cross-entropy is convex in the write (`cost_sub_le`), from the first-order inequality of
  the cross-entropy in its scores, `crossEntropy_first_order` of `review/flat_spectrum.md`, XE1;
* the slope is bounded by a number that does not depend on the row or on the write
  (`costSlope_square_le`);
* the slope is continuous in the write (`continuous_costSlope`);
* a direction that gives every class the same score is not seen (`costSlope_dotProduct_blind`).

With more channels than classes such a direction exists, orthogonal to any one given vector besides
(`exists_blind`): the class rows ask for one equation fewer than there are classes.
-/

@[expose] public section

open Transformer.Landscape.Neural (crossEntropy)
open Transformer.Grokking.Geometry (probability probability_pos probability_le_one sum_probability)
open Transformer.Grokking.FlatSpectrum.Training (crossEntropy_first_order hasDerivAt_crossEntropy_of)

namespace Transformer.CapriMilli.Wide

variable {channel category : Type*} [Fintype channel] [Fintype category]
  (scale : ℝ) (rows : category → channel → ℝ) (base : channel → ℝ) (target : category)

/-- The gradient of the cross-entropy of a question in the write. -/
noncomputable def costSlope (write : channel → ℝ) : channel → ℝ :=
  scale • (∑ answer, probability (scoresAfter scale rows base write) answer • rows answer -
    rows target)

variable (write direction : channel → ℝ)

theorem costSlope_dotProduct :
    costSlope scale rows base target write ⬝ᵥ direction =
      ∑ answer, probability (scoresAfter scale rows base write) answer *
        (scale * (rows answer ⬝ᵥ direction)) - scale * (rows target ⬝ᵥ direction) := by
  rw [costSlope, smul_dotProduct, sub_dotProduct, sum_dotProduct, smul_eq_mul, mul_sub,
    Finset.mul_sum]
  congr 1
  refine Finset.sum_congr rfl fun answer _ => ?_
  rw [smul_dotProduct, smul_eq_mul]
  ring

omit [Fintype category] in
/-- The scores move linearly in the write. -/
theorem scoresAfter_add (answer : category) :
    scoresAfter scale rows base (write + direction) answer =
      scoresAfter scale rows base write answer + scale * (rows answer ⬝ᵥ direction) := by
  simp only [scoresAfter, dotProduct, Finset.mul_sum, ← Finset.sum_add_distrib, Pi.add_apply]
  exact Finset.sum_congr rfl fun index _ => by ring

/-- **The cross-entropy is convex in the write**, in the form of the first-order inequality. -/
theorem cost_sub_le (other : channel → ℝ) :
    crossEntropy (scoresAfter scale rows base write) target -
        crossEntropy (scoresAfter scale rows base other) target ≤
      costSlope scale rows base target write ⬝ᵥ (write - other) := by
  have first_order := crossEntropy_first_order (scoresAfter scale rows base write)
    (scoresAfter scale rows base other) target
  have moved (answer : category) : scoresAfter scale rows base other answer -
      scoresAfter scale rows base write answer = -(scale * (rows answer ⬝ᵥ (write - other))) := by
    have split := scoresAfter_add scale rows base write (other - write) answer
    rw [add_sub_cancel] at split
    rw [split, ← neg_sub write other, dotProduct_neg]
    ring
  simp only [moved, mul_neg, Finset.sum_neg_distrib] at first_order
  rw [costSlope_dotProduct]
  linarith

/-- **The gradient of the cross-entropy in the write**: the chain rule along any path of writes. -/
theorem hasDerivAt_cost {path : ℝ → channel → ℝ} {velocity : channel → ℝ} {time : ℝ}
    (moves : ∀ index, HasDerivAt (fun other => path other index) (velocity index) time) :
    HasDerivAt (fun other => crossEntropy (scoresAfter scale rows base (path other)) target)
      (costSlope scale rows base target (path time) ⬝ᵥ velocity) time := by
  rw [costSlope_dotProduct]
  refine hasDerivAt_crossEntropy_of (fun answer => ?_) target
  refine (HasDerivAt.fun_sum fun index _ => (((moves index).const_mul scale).const_add
    (base index)).mul_const (rows answer index)).congr_deriv ?_
  simp only [dotProduct, Finset.mul_sum]
  exact Finset.sum_congr rfl fun index _ => by ring

/-- The slope is continuous in the write. -/
theorem continuous_costSlope : Continuous (costSlope scale rows base target) := by
  have scores (answer : category) :
      Continuous fun write => scoresAfter scale rows base write answer := by
    unfold scoresAfter
    fun_prop
  have total : Continuous fun write =>
      ∑ answer, Real.exp (scoresAfter scale rows base write answer) :=
    continuous_finsetSum _ fun answer _ => (scores answer).rexp
  unfold costSlope probability
  have mean : Continuous fun write => ∑ answer, (Real.exp (scoresAfter scale rows base write answer) /
      ∑ other, Real.exp (scoresAfter scale rows base write other)) • rows answer :=
    continuous_finsetSum _ fun answer _ => ((scores answer).rexp.div total fun write =>
      (Landscape.Neural.sum_exp_pos _ target).ne').smul continuous_const
  exact (mean.sub continuous_const).const_smul scale

/-- A bound of the squared length of the slope, from the scale and the class rows alone. -/
noncomputable def slopeBound : ℝ :=
  ∑ index : channel, (scale * (2 * ∑ answer, |rows answer index|)) ^ 2

theorem slopeBound_nonneg : 0 ≤ slopeBound scale rows :=
  Finset.sum_nonneg fun _ _ => sq_nonneg _

/-- **The slope is bounded**, whatever the row of the question, its class and the write. -/
theorem costSlope_square_le :
    costSlope scale rows base target write ⬝ᵥ costSlope scale rows base target write ≤
      slopeBound scale rows := by
  refine Finset.sum_le_sum fun index _ => ?_
  rw [← sq, costSlope, Pi.smul_apply, smul_eq_mul, mul_pow, mul_pow]
  refine mul_le_mul_of_nonneg_left (sq_le_sq' ?_ ?_) (sq_nonneg scale)
  all_goals
    have mean : |(∑ answer, probability (scoresAfter scale rows base write) answer •
        rows answer) index| ≤ ∑ answer, |rows answer index| := by
      rw [Finset.sum_apply]
      refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun answer _ => ?_)
      rw [Pi.smul_apply, smul_eq_mul, abs_mul, abs_of_pos (probability_pos _ _)]
      exact mul_le_of_le_one_left (abs_nonneg _) (probability_le_one _ _)
    have single : |rows target index| ≤ ∑ answer, |rows answer index| :=
      Finset.single_le_sum (f := fun answer => |rows answer index|)
        (fun _ _ => abs_nonneg _) (Finset.mem_univ target)
    rw [abs_le] at mean single
    rw [Pi.sub_apply]
    linarith [mean.1, mean.2, single.1, single.2]

/-- **The cross-entropy does not see a direction that gives every class the same score.** -/
theorem costSlope_dotProduct_blind (blind : ∀ answer, rows answer ⬝ᵥ direction =
    rows target ⬝ᵥ direction) : costSlope scale rows base target write ⬝ᵥ direction = 0 := by
  rw [costSlope_dotProduct]
  simp only [blind, ← Finset.sum_mul, sum_probability _ target, one_mul, sub_self]

/-- **More channels than classes leave a blind direction** orthogonal to any given vector. -/
theorem exists_blind (room : Fintype.card category < Fintype.card channel) (vector : channel → ℝ) :
    ∃ direction : channel → ℝ, direction ⬝ᵥ direction = 1 ∧ vector ⬝ᵥ direction = 0 ∧
      ∀ answer, rows answer ⬝ᵥ direction = rows target ⬝ᵥ direction := by
  classical
  let conditions : (channel → ℝ) →ₗ[ℝ] (category → ℝ) := LinearMap.pi fun answer =>
    if answer = target then dotProductBilin ℝ ℝ vector else
      dotProductBilin ℝ ℝ (rows answer - rows target)
  have kernel : LinearMap.ker conditions ≠ ⊥ := LinearMap.ker_ne_bot_of_finrank_lt (by simpa)
  obtain ⟨found, member, nonzero⟩ := Submodule.exists_mem_ne_zero_of_ne_bot kernel
  have vanishes (answer : category) : (if answer = target then vector else
      rows answer - rows target) ⬝ᵥ found = 0 := by
    have value := congrFun (LinearMap.mem_ker.1 member) answer
    simp only [conditions, LinearMap.pi_apply, Pi.zero_apply] at value
    split_ifs at value ⊢ <;> exact value
  have length_pos : 0 < found ⬝ᵥ found :=
    (dotProduct_self_nonneg found).lt_of_ne' (mt dotProduct_self_eq_zero.1 nonzero)
  refine ⟨(√(found ⬝ᵥ found))⁻¹ • found, ?_, ?_, fun answer => ?_⟩
  · rw [smul_dotProduct, dotProduct_smul, smul_eq_mul, smul_eq_mul]
    nth_rw 3 [← Real.mul_self_sqrt length_pos.le]
    field_simp
  · have own := vanishes target
    rw [ite_eq_left rfl] at own
    rw [dotProduct_smul, own, smul_zero]
  · by_cases same : answer = target
    · rw [same]
    · have other := vanishes answer
      rw [ite_eq_right same, sub_dotProduct, sub_eq_zero] at other
      rw [dotProduct_smul, dotProduct_smul, other]

/-! The witnesses: three channels, two classes with the rows `(1, 0, 0)` and `(0, 1, 0)`, for which
the third channel is blind. -/

section

variable (write other : Fin 3 → ℝ)

example := hasDerivAt_cost 1 ![![1, 0, 0], ![0, 1, 0]] 0 (0 : Fin 2) (path := fun time _ => time)
  (velocity := 1) (time := 0) fun _ => hasDerivAt_id 0

example := costSlope_dotProduct_blind 1 ![![1, 0, 0], ![0, 1, 0]] 0 (0 : Fin 2) write ![0, 0, 1]
  (by simp [Fin.forall_fin_two, dotProduct, Fin.sum_univ_three])

example := exists_blind ![![1, 0, 0], ![0, 1, 0]] (0 : Fin 2) (by simp) write

end

end Transformer.CapriMilli.Wide
