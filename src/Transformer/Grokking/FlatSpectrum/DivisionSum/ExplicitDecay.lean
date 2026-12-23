module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.CrossEntropyAnswers
public import Transformer.Grokking.FlatSpectrum.DivisionSum.ExplicitDecayDistance
public import Transformer.Grokking.FlatSpectrum.Training.LargeDecay
public import Transformer.Grokking.FlatSpectrum.Training.SquaredRun

/-!
# An explicit weight decay for `a / b + c` modulo 97

Source: the task `(a / b + c) mod 97` of `experiments/capri_milli_v3/README.md`, by
`review/flat_spectrum.md`, Theorem G, item 1, and items WD2, WD7 and XE7.

The table `ψ(a / b) ψ(c)` has `9312 × 97 = 903264` cells of modulus `1`, so `σ = √903264`. Let `T`
be a transport plan on the seen questions `Ω` between the uniform masses, `R` its spread
(`planSpread`), `ρ` a resistance of it (`IsResistance`; a Poincaré constant is one) and
`s = sin (π / 97)`, half the side of the 97-gon of the answers. A decayed minimum of the squared
loss answers every question, seen or not, as soon as the weight decay `λ > 0` has

    λ (σ / |Ω| + √R / σ + ρ R (1 + s) / (2 σ s²)) < 1

(`answers_of_decay_mul_lt_one`). The first summand is the shrinking of the table by the weight
decay, the second the deviation in the seen questions, the third the misalignment that the plan
allows between a pair and a summand never seen together.

On the full table the plan `1` has `R = 0`, and the condition is `λ < σ = 950.4…`. It is sharp: the
decayed minimum is `max (0, 1 − λ / σ)` times the table (`mul_eq_smul_answerKernel_of_univ`), so it
answers every question exactly when `λ < √903264` (`forall_answers_univ_iff`).
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum

open Matrix Finset Training

local instance : Fact (Nat.Prime 97) := ⟨by decide⟩

lemma tableNorm_answerKernel : tableNorm Pair (ZMod 97) = √903264 := by
  rw [tableNorm, card_pair, ZMod.card]
  norm_num

lemma sqrt_cells_pos : 0 < √(903264 : ℝ) := Real.sqrt_pos.mpr (by norm_num)

/-- The number for the full table: `950 < √903264`. -/
lemma lt_sqrt_cells : (950 : ℝ) < √903264 := by
  rw [Real.lt_sqrt (by norm_num)]
  norm_num

variable {k : Type*} [Fintype k] {Ω : Set Question} {plan : Pair → ZMod 97 → ℝ}
  {decay resistance : ℝ} {U : Matrix Pair k ℂ} {V : Matrix (ZMod 97) k ℂ}

/-- The uniform masses of `Learnable` are those of the general theorems. -/
lemma isTransportPlan_card_iff : IsTransportPlan Ω (fun _ => (Fintype.card (ZMod 97) : ℝ))
    (fun _ => (Fintype.card Pair : ℝ)) plan ↔
      IsTransportPlan Ω (fun _ => 97) (fun _ => 9312) plan := by
  rw [card_pair, ZMod.card]
  norm_num

/-- **An explicit weight decay for `a / b + c` modulo 97** (squared loss on the seen questions,
`review/flat_spectrum.md`, Theorem G, item 1, with WD7). Let the seen questions `Ω` carry a
transport plan `T` between the uniform masses with the spread
`R = ∑_Ω (T − 903264 / |Ω|)²` and the resistance `ρ`. If the weight decay `λ > 0` has
`λ (√903264 / |Ω| + √R / √903264 + ρ R (1 + sin (π/97)) / (2 √903264 sin² (π/97))) < 1`, every
decayed minimum answers every question. -/
theorem answers_of_decay_mul_lt_one
    (transport : IsTransportPlan Ω (fun _ => 97) (fun _ => 9312) plan)
    (resistant : IsResistance plan resistance) (decay_pos : 0 < decay)
    (small : decay * (√903264 / Ω.ncard + √(planSpread Ω plan) / √903264 +
      resistance * planSpread Ω plan * (1 + Real.sin (Real.pi / 97)) /
        (2 * √903264 * Real.sin (Real.pi / 97) ^ 2)) < 1)
    (minimal : IsDecayedMin (fitLoss Ω answerKernel) decay U V) (question : Question) :
    Answers (U * Vᴴ) question := by
  rw [answerKernel_eq_vecMulVec] at minimal
  rw [← tableNorm_answerKernel] at small
  obtain ⟨scale, _, close⟩ := exists_scale_norm_sub_lt (fun _ => AddChar.norm_apply _ _)
    (fun _ => AddChar.norm_apply _ _) (isTransportPlan_card_iff.mpr transport) resistant
    sin_pi_div_pos decay_pos small minimal question.1 question.2
  rw [← answerKernel_eq_vecMulVec] at close
  exact answers_of_norm_sub_lt_mul_sin close

/-- **The distance of a decayed minimum from the table of `a / b + c` modulo 97**, at every
question, seen or not: with `ε = λ √R / √903264` and `H = λ ρ R / (2 √903264)`,
`|X − ψ(a / b + c)| ≤ λ √903264 / |Ω| + ε + 2 √H (√H + √(1 + ε))`. -/
theorem norm_sub_answerKernel_le
    (transport : IsTransportPlan Ω (fun _ => 97) (fun _ => 9312) plan)
    (resistant : IsResistance plan resistance) (decay_pos : 0 < decay)
    (small : decay * √903264 / Ω.ncard ≤ 1)
    (minimal : IsDecayedMin (fitLoss Ω answerKernel) decay U V) (pair : Pair) (summand : ZMod 97) :
    ‖(U * Vᴴ) pair summand - answerKernel pair summand‖ ≤
      decay * √903264 / Ω.ncard + decay * √(planSpread Ω plan) / √903264 +
        2 * √(decay * (resistance * planSpread Ω plan / (2 * √903264))) *
          (√(decay * (resistance * planSpread Ω plan / (2 * √903264))) +
            √(1 + decay * √(planSpread Ω plan) / √903264)) := by
  rw [answerKernel_eq_vecMulVec] at minimal ⊢
  rw [← tableNorm_answerKernel] at small ⊢
  exact norm_sub_table_le (fun _ => AddChar.norm_apply _ _) (fun _ => AddChar.norm_apply _ _)
    (isTransportPlan_card_iff.mpr transport) resistant decay_pos small minimal pair summand

/-- **The decayed minimum on the full table**: `max (0, 1 − λ / √903264)` times the table. -/
theorem mul_eq_smul_answerKernel_of_univ (decay_pos : 0 < decay)
    (minimal : IsDecayedMin (fitLoss Set.univ answerKernel) decay U V) :
    U * Vᴴ = max 0 (1 - decay / √903264) • answerKernel := by
  have norm_pos := sqrt_cells_pos
  have cells : ((Set.univ : Set Question).ncard : ℝ) = √903264 ^ 2 := by
    rw [Set.ncard_univ, Nat.card_eq_fintype_card, card_question, Real.sq_sqrt (by norm_num)]
    norm_num
  have ratio : decay * √903264 / (Set.univ : Set Question).ncard = decay / √903264 := by
    rw [cells]
    field_simp
  rcases le_or_gt decay (√903264) with small | large
  · have shrink : decay / √903264 ≤ 1 := (div_le_one norm_pos).mpr small
    rw [max_eq_right (sub_nonneg.mpr shrink)]
    rw [answerKernel_eq_vecMulVec] at minimal ⊢
    obtain ⟨width, rowFactor, columnFactor, factored, deviation, _⟩ :=
      exists_factors_deviation_misalignment_le (fun _ => AddChar.norm_apply _ _)
        (fun _ => AddChar.norm_apply _ _) isTransportPlan_one decay_pos
        (by rw [tableNorm_answerKernel, ratio]; exact shrink) minimal
    rw [planSpread_univ, mul_zero, tableNorm_answerKernel, ratio] at deviation
    ext pair summand
    have entry := (sum_eq_zero_iff_of_nonneg fun _ _ => sq_nonneg _).mp
      (le_antisymm deviation (sum_nonneg fun _ _ => sq_nonneg _)) (pair, summand)
      ((Set.toFinite _).mem_toFinset.mpr (Set.mem_univ _))
    rw [sq_eq_zero_iff, norm_eq_zero, sub_eq_zero] at entry
    rw [factored, entry, Matrix.smul_apply, Complex.real_smul, mul_comm]
  · have bounded : frobeniusSq answerKernel ≤ √903264 ^ 2 := by
      rw [← cells, Set.ncard_univ, Nat.card_eq_fintype_card, Fintype.card_prod]
      simp [frobeniusSq, answerKernel]
    rw [max_eq_left (sub_nonpos.mpr ((one_le_div norm_pos).mpr large.le)), zero_smul]
    exact minimal.mul_eq_zero_of_fitLoss norm_pos.le bounded large

/-- **The sharp weight decay of the full table**: when every question is seen, a decayed minimum
answers every question exactly when `λ < √903264 = 950.4…`. -/
theorem forall_answers_univ_iff (decay_pos : 0 < decay)
    (minimal : IsDecayedMin (fitLoss Set.univ answerKernel) decay U V) :
    (∀ question, Answers (U * Vᴴ) question) ↔ decay < √903264 := by
  have norm_pos := sqrt_cells_pos
  rw [mul_eq_smul_answerKernel_of_univ decay_pos minimal]
  constructor
  · intro answers
    by_contra! large
    rw [max_eq_left (sub_nonpos.mpr ((one_le_div norm_pos).mpr large)), zero_smul] at answers
    have wrong := answers ((0, 1), 0) 1 (by simp [answer])
    simp [score] at wrong
  · intro small question
    have shrink : 0 < 1 - decay / √903264 := sub_pos.mpr ((div_lt_one norm_pos).mpr small)
    rw [max_eq_right shrink.le, answers_smul_of_pos_iff shrink]
    exact answers_of_norm_sub_lt_mul_sin (size := 1) (by
      simpa [answerKernel] using sin_pi_div_pos)

/-- The plan `1` of the full table has the resistance `1` and no spread, so the weight decay `950`
satisfies the condition of `answers_of_decay_mul_lt_one`; decayed minima at `950` exist. -/
example : ∃ (U : Matrix Pair (Pair ⊕ ZMod 97) ℂ) (V : Matrix (ZMod 97) (Pair ⊕ ZMod 97) ℂ),
    IsDecayedMin (fitLoss Set.univ answerKernel) 950 U V ∧
      ∀ question, Answers (U * Vᴴ) question := by
  obtain ⟨U, V, minimal⟩ :=
    exists_isDecayedMin_fitLoss Set.univ answerKernel (lam := 950) (by norm_num)
  refine ⟨U, V, minimal, answers_of_decay_mul_lt_one (isTransportPlan_card_iff.mp
    isTransportPlan_one) isResistance_one (by norm_num) ?_ minimal⟩
  rw [planSpread_univ, Set.ncard_univ, Nat.card_eq_fintype_card, card_question]
  have ratio : √(903264 : ℝ) / (903264 : ℕ) = 1 / √903264 := by
    rw [div_eq_div_iff (by norm_num) sqrt_cells_pos.ne', Real.mul_self_sqrt (by norm_num)]
    norm_num
  rw [ratio, Real.sqrt_zero, zero_div, mul_zero, zero_mul, zero_div, add_zero, add_zero,
    mul_one_div, div_lt_one sqrt_cells_pos]
  exact lt_sqrt_cells

/-- On the full table at the weight decay `1`, every entry is within `1 / √903264` of the table. -/
example : ∃ (U : Matrix Pair (Pair ⊕ ZMod 97) ℂ) (V : Matrix (ZMod 97) (Pair ⊕ ZMod 97) ℂ),
    ∀ pair summand, ‖(U * Vᴴ) pair summand - answerKernel pair summand‖ ≤
      1 * √903264 / (Set.univ : Set Question).ncard := by
  obtain ⟨U, V, minimal⟩ := exists_isDecayedMin_fitLoss Set.univ answerKernel (lam := 1) one_pos
  refine ⟨U, V, fun pair summand => (norm_sub_answerKernel_le (isTransportPlan_card_iff.mp
    isTransportPlan_one) isResistance_one one_pos ?_ minimal pair summand).trans_eq ?_⟩
  · rw [Set.ncard_univ, Nat.card_eq_fintype_card, card_question, one_mul,
      div_le_one (by norm_num), Real.sqrt_le_left (by norm_num)]
    norm_num
  · rw [planSpread_univ]
    simp

example : ∃ (U : Matrix Pair (Pair ⊕ ZMod 97) ℂ) (V : Matrix (ZMod 97) (Pair ⊕ ZMod 97) ℂ),
    ¬ ∀ question, Answers (U * Vᴴ) question := by
  obtain ⟨U, V, minimal⟩ :=
    exists_isDecayedMin_fitLoss Set.univ answerKernel (lam := √903264) sqrt_cells_pos
  exact ⟨U, V, fun answers => lt_irrefl _
    ((forall_answers_univ_iff sqrt_cells_pos minimal).mp answers)⟩

example : ∃ (U : Matrix Pair (Pair ⊕ ZMod 97) ℂ) (V : Matrix (ZMod 97) (Pair ⊕ ZMod 97) ℂ),
    U * Vᴴ = max 0 (1 - 1 / √903264) • answerKernel := by
  obtain ⟨U, V, minimal⟩ := exists_isDecayedMin_fitLoss Set.univ answerKernel (lam := 1) one_pos
  exact ⟨U, V, mul_eq_smul_answerKernel_of_univ one_pos minimal⟩

end Transformer.Grokking.FlatSpectrum.DivisionSum
