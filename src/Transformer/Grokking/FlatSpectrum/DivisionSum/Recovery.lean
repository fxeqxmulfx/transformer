module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.Defs
public import Transformer.Grokking.FlatSpectrum.WeightedCriterion

/-!
# The table of `a / b + c` is recovered from learnable questions

Source: `experiments/capri_milli_v3/README.md`, the task `(a / b + c) mod 97`, and
`review/flat_spectrum.md`, *Exact recovery of a rank-one kernel*, Theorem F, item 2.

The table `ψ(a / b + c) = ψ(a / b) ψ(c)` is `u vᵀ` with `|u_i| = |v_j| = 1`. Theorem F asks for a
connected `Ω` and a transport plan inside it from the mass `‖v‖² |u_i|² = 97` of each pair to the
mass `‖u‖² |v_j|² = 9312` of each summand. `Learnable Ω` holds such a plan, and the cells that
carry it connect the pairs with the summands, so `Ω` does as well (`Learnable.connected`). Hence
the table is the only matrix of least nuclear norm among those equal to it on `Ω`
(`Learnable.isMinOn_iff`).

The questions whose answer is not `0` are learnable (`learnable_answer_ne_zero`), so a model that
never saw the answer `0` still has the whole table as its least completion. A pair keeps `96` of
its `97` summands, and a summand keeps `9216 = 96 · 96` of its `9312 = 97 · 96` pairs, one
numerator being lost for each denominator. The constant mass `97 / 96` on these questions
therefore has the row sums `97` and the column sums `9312`.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum

open Matrix Finset

attribute [local instance] fact97

/-- The cells that carry the plan lie in `Ω`, so learnable questions connect every pair with
every summand. -/
theorem Learnable.connected {Ω : Set Question} (seen : Learnable Ω) :
    (patternGraph Ω).Connected := by
  obtain ⟨plan, isPlan, connected⟩ := seen
  refine (rigid_iff_connected Ω).mp fun row column vanishes => ?_
  refine (rigid_iff_connected _).mpr connected row column fun cell positive => vanishes cell ?_
  by_contra unseen
  exact (ne_of_gt positive) (isPlan.2.1 cell.1 cell.2 unseen)

/-- **Learnable questions determine the table** (`review/flat_spectrum.md`, Theorem F, item 2):
among the matrices equal to `ψ(a / b + c)` on a learnable `Ω`, the table is the only one of least
nuclear norm. -/
theorem Learnable.isMinOn_iff {Ω : Set Question} (seen : Learnable Ω) :
    ∀ X ∈ {X : Matrix Pair (ZMod 97) ℂ |
        ∀ cell ∈ Ω, X cell.1 cell.2 = answerKernel cell.1 cell.2},
      (IsMinOn nuclearNorm {X : Matrix Pair (ZMod 97) ℂ |
        ∀ cell ∈ Ω, X cell.1 cell.2 = answerKernel cell.1 cell.2} X ↔ X = answerKernel) := by
  rw [answerKernel_eq_vecMulVec]
  refine (forall_isMinOn_vecMulVec_iff_exists_transport
    (fun pair => norm_ne_zero_iff.mp (by simp)) (fun summand => norm_ne_zero_iff.mp (by simp))
    Ω).mpr ⟨(rigid_iff_connected Ω).mpr seen.connected, ?_⟩
  obtain ⟨plan, isPlan, -⟩ := seen
  refine ⟨plan, ?_⟩
  convert isPlan using 2
  · simp [ZMod.card]
  · simp only [AddChar.norm_apply, one_pow, sum_const, card_univ, card_pair]
    norm_num

/-- For each summand and each denominator exactly one numerator gives the answer `0`. -/
lemma sum_pair_answer_eq_zero (summand : ZMod 97) :
    ∑ pair : Pair, (if answer (pair, summand) = 0 then (1 : ℝ) else 0) = 96 := by
  have single (denominator : (ZMod 97)ˣ) :
      ∑ numerator : ZMod 97,
        (if answer ((numerator, denominator), summand) = 0 then (1 : ℝ) else 0) = 1 := by
    have solve (numerator : ZMod 97) : answer ((numerator, denominator), summand) = 0 ↔
        numerator = -summand * denominator := by
      rw [answer, add_eq_zero_iff_eq_neg, div_eq_iff denominator.ne_zero]
    simp [solve]
  rw [Fintype.sum_prod_type_right, sum_congr rfl fun denominator _ => single denominator,
    sum_const, card_univ, ZMod.card_units_eq_totient, Nat.totient_prime Fact.out]
  norm_num

/-- For each pair exactly one summand gives the answer `0`. -/
lemma sum_summand_answer_eq_zero (pair : Pair) :
    ∑ summand : ZMod 97, (if answer (pair, summand) = 0 then (1 : ℝ) else 0) = 1 := by
  have solve (summand : ZMod 97) :
      answer (pair, summand) = 0 ↔ summand = -(pair.1 / (pair.2 : ZMod 97)) := by
    rw [answer, add_eq_zero_iff_eq_neg']
  simp [solve]

/-- The questions whose answer is not `0` connect every pair with every summand: a pair and a
summand that answer `0` are joined through a second pair and a second summand. -/
lemma connected_answer_ne_zero :
    (patternGraph {question : Question | answer question ≠ 0}).Connected := by
  refine (rigid_iff_connected _).mp fun row column vanishes pair summand => ?_
  by_cases zero : answer (pair, summand) = 0
  · have value : pair.1 / (pair.2 : ZMod 97) = -summand := eq_neg_of_add_eq_zero_left zero
    have first := vanishes (pair, summand + 1) (by simp [answer, value])
    have second := vanishes ((1 - summand, 1), summand + 1) (by
      have two : (1 - summand) / ((1 : (ZMod 97)ˣ) : ZMod 97) + (summand + 1) = 2 := by
        rw [Units.val_one, div_one]
        ring
      rw [Set.mem_ofPred_eq, answer, two]
      decide)
    have third := vanishes ((1 - summand, 1), summand) (by simp [answer])
    dsimp only at first second third
    linear_combination first - second + third
  · exact vanishes (pair, summand) zero

/-- **The questions whose answer is not `0` are learnable**, by the constant mass `97 / 96`. -/
theorem learnable_answer_ne_zero : Learnable {question : Question | answer question ≠ 0} := by
  have mass (pair : Pair) (summand : ZMod 97) :
      (if answer (pair, summand) = 0 then (0 : ℝ) else 97 / 96) =
        97 / 96 - 97 / 96 * (if answer (pair, summand) = 0 then (1 : ℝ) else 0) := by
    split_ifs <;> norm_num
  refine ⟨fun pair summand => if answer (pair, summand) = 0 then 0 else 97 / 96,
    ⟨fun pair summand => ?_, fun pair summand unseen => ite_eq_left (not_not.mp unseen),
      fun pair => ?_, fun summand => ?_⟩, ?_⟩
  · dsimp only
    split_ifs <;> norm_num
  · simp only [mass, sum_sub_distrib, ← mul_sum, sum_summand_answer_eq_zero, sum_const,
      card_univ, ZMod.card]
    norm_num
  · simp only [mass, sum_sub_distrib, ← mul_sum, sum_pair_answer_eq_zero, sum_const, card_univ,
      card_pair]
    norm_num
  · have carried : {cell : Question |
        (0 : ℝ) < if answer (cell.1, cell.2) = 0 then 0 else 97 / 96} =
        {question : Question | answer question ≠ 0} := by
      ext question
      by_cases zero : answer question = 0 <;> simp [zero]
    exact carried ▸ connected_answer_ne_zero

example := learnable_answer_ne_zero.connected

/-- A model that never saw the answer `0` still has the table as its only least completion. -/
example := learnable_answer_ne_zero.isMinOn_iff

end Transformer.Grokking.FlatSpectrum.DivisionSum
