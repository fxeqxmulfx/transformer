module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.Squared
public import Transformer.Grokking.FlatSpectrum.Roots
public import Transformer.Grokking.FlatSpectrum.Training.Margin

/-!
# Near-minima of the nuclear-norm objective answer every question of `a / b + c` modulo 97

Source: `review/flat_spectrum.md`, items WD7 and WD18; the task `(a / b + c) mod 97` of
`experiments/capri_milli_v3/README.md`. For a learnable `Ω` the table `K = ψ(a / b + c)` is the only
matrix of least nuclear norm among those equal to it on `Ω` (`Learnable.isMinOn_iff`). A matrix `X`
that comes close to the table's own value of the objective,

`½ ‖X - K‖²_Ω + strength · ‖X‖_S1 ≤ strength · (1 + slack) · ‖K‖_S1`,

for small `strength` and `slack` has a small loss and a nuclear norm of at most `(1 + slack) ‖K‖_S1`,
so it is near the table by compactness, and it answers every question
(`Learnable.exists_forall_near_answers`). The bound on `strength` and `slack` depends on `Ω` alone:
no width and no optimizer enters.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum

open Matrix Filter Topology
open Transformer.Grokking.FlatSpectrum.Training

attribute [local instance] fact97

/-- Shrinking a matrix by `1 / (1 + slack)` changes its loss on `Ω` by little: with
`Y = X / (1 + slack)`, `loss Y ≤ 2 loss X + slack² ‖X‖_S1²`. -/
lemma fitLoss_shrink_le (Ω : Set Question) (X : Matrix Pair (ZMod 97) ℂ) {slack : ℝ}
    (slack_nonneg : 0 ≤ slack) :
    fitLoss Ω answerKernel ((1 + slack)⁻¹ • X) ≤
      2 * fitLoss Ω answerKernel X + slack ^ 2 * nuclearNorm X ^ 2 := by
  obtain ⟨lost, lost_eq⟩ : ∃ lost, lost = slack * (1 + slack)⁻¹ := ⟨_, rfl⟩
  have scalar : (1 + slack)⁻¹ = 1 - lost := by
    rw [lost_eq]
    field_simp
    ring
  have split : mask Ω ((1 + slack)⁻¹ • X - answerKernel) =
      mask Ω (X - answerKernel) + mask Ω (-lost • X) := by
    ext row column
    simp only [mask, of_apply, Matrix.add_apply]
    split_ifs
    · rw [scalar]
      simp only [Matrix.sub_apply, Matrix.smul_apply, Complex.real_smul]
      push_cast
      ring
    · simp
  have small : lost ^ 2 ≤ slack ^ 2 := by
    rw [lost_eq]
    have : (1 + slack)⁻¹ ≤ 1 := inv_le_one_of_one_le₀ (by linarith)
    exact pow_le_pow_left₀ (by positivity) (mul_le_of_le_one_right slack_nonneg this) 2
  have second : frobeniusSq (mask Ω (-lost • X)) ≤
      slack ^ 2 * nuclearNorm X ^ 2 := by
    refine (frobeniusSq_mask_le Ω _).trans ?_
    rw [frobeniusSq_smul, neg_sq]
    exact mul_le_mul small (frobeniusSq_le_nuclearNorm_sq X) (frobeniusSq_nonneg X) (sq_nonneg _)
  rw [fitLoss, fitLoss, split]
  linarith [frobeniusSq_add_le (mask Ω (X - answerKernel)) (mask Ω (-lost • X))]

/-- **Near-minima answer every question**: for a learnable `Ω` there is a `threshold > 0` such that
every matrix `X` with `½ ‖X - K‖²_Ω + strength ‖X‖_S1 ≤ strength (1 + threshold) ‖K‖_S1` for some
`0 < strength < threshold` answers all questions, seen or not. Otherwise matrices that fail would
exist for thresholds tending to `0`, and they tend to the table, which answers everything. -/
theorem Learnable.exists_forall_near_answers {Ω : Set Question} (seen : Learnable Ω) :
    ∃ threshold > 0, ∀ strength, 0 < strength → strength < threshold →
      ∀ X : Matrix Pair (ZMod 97) ℂ,
        fitLoss Ω answerKernel X + strength * nuclearNorm X ≤
          strength * (1 + threshold) * nuclearNorm answerKernel →
        ∀ question, Answers X question := by
  by_contra! fails
  choose strength positive below X near failed using
    fun index : ℕ => fails (1 / ((index : ℝ) + 1)) (by positivity)
  set slack : ℕ → ℝ := fun index => 1 / ((index : ℝ) + 1)
  have slack_nonneg (index : ℕ) : 0 ≤ slack index := by positivity
  have slack_le (index : ℕ) : slack index ≤ 1 := by
    have : (0 : ℝ) ≤ index := Nat.cast_nonneg index
    exact div_le_one_of_le₀ (by linarith) (by linarith)
  have slack_vanish : Tendsto slack atTop (𝓝 0) := tendsto_one_div_add_atTop_nhds_zero_nat
  have table_nonneg := nuclearNorm_nonneg answerKernel
  have norm_le (index : ℕ) : nuclearNorm (X index) ≤ (1 + slack index) * nuclearNorm answerKernel := by
    refine le_of_mul_le_mul_left ?_ (positive index)
    linarith [near index, fitLoss_nonneg Ω answerKernel (X index)]
  have norm_le_two (index : ℕ) : nuclearNorm (X index) ≤ 2 * nuclearNorm answerKernel :=
    (norm_le index).trans (mul_le_mul_of_nonneg_right (by linarith [slack_le index]) table_nonneg)
  have loss_le (index : ℕ) : fitLoss Ω answerKernel (X index) ≤
      slack index * (2 * nuclearNorm answerKernel) := by
    have dropped := mul_nonneg (positive index).le (nuclearNorm_nonneg (X index))
    have larger : strength index * (1 + slack index) * nuclearNorm answerKernel ≤
        slack index * (2 * nuclearNorm answerKernel) := by
      rw [mul_assoc]
      exact mul_le_mul (below index).le (mul_le_mul_of_nonneg_right (by linarith [slack_le index])
        table_nonneg) (mul_nonneg (by linarith [slack_nonneg index]) table_nonneg)
        (slack_nonneg index)
    linarith [near index]
  set Y : ℕ → Matrix Pair (ZMod 97) ℂ := fun index => (1 + slack index)⁻¹ • X index
  have shrunk_norm (index : ℕ) : nuclearNorm (Y index) ≤ nuclearNorm answerKernel := by
    have positive' : 0 < 1 + slack index := by linarith [slack_nonneg index]
    have scaled : nuclearNorm (Y index) = (1 + slack index)⁻¹ * nuclearNorm (X index) := by
      simp only [Y]
      rw [RCLike.real_smul_eq_coe_smul (K := ℂ), nuclearNorm_smul, RCLike.norm_ofReal,
        abs_of_pos (inv_pos.2 positive')]
    rw [scaled, inv_mul_le_iff₀ positive']
    exact norm_le index
  have shrunk_loss : Tendsto (fun index => fitLoss Ω answerKernel (Y index)) atTop (𝓝 0) := by
    have bound : Tendsto (fun index => 2 * (slack index * (2 * nuclearNorm answerKernel)) +
        slack index ^ 2 * (2 * nuclearNorm answerKernel) ^ 2) atTop (𝓝 0) := by
      have := ((slack_vanish.mul_const (2 * nuclearNorm answerKernel)).const_mul 2).add
        ((slack_vanish.pow 2).mul_const ((2 * nuclearNorm answerKernel) ^ 2))
      simpa using this
    refine squeeze_zero (fun index => fitLoss_nonneg _ _ _) (fun index => ?_) bound
    refine (fitLoss_shrink_le Ω (X index) (slack_nonneg index)).trans (add_le_add
      (mul_le_mul_of_nonneg_left (loss_le index) zero_le_two) (mul_le_mul_of_nonneg_left
        (pow_le_pow_left₀ (nuclearNorm_nonneg _) (norm_le_two index) 2) (sq_nonneg _)))
  have limit := (slack_vanish.const_add 1).smul
    (tendsto_of_fitLoss_tendsto_zero seen.isMinOn_iff shrunk_loss shrunk_norm)
  have same : (fun index => (1 + slack index) • Y index) = X := funext fun index => by
    have nonzero : 1 + slack index ≠ 0 := by linarith [slack_nonneg index]
    rw [smul_smul, mul_inv_cancel₀ nonzero, one_smul]
  rw [add_zero, one_smul, same] at limit
  obtain ⟨index, answers⟩ := (limit.eventually
    (isOpen_setOf_answers.mem_nhds answers_answerKernel)).exists
  obtain ⟨question, wrong⟩ := failed index
  exact wrong (answers question)

example := learnable_answer_ne_zero.exists_forall_near_answers

end Transformer.Grokking.FlatSpectrum.DivisionSum
