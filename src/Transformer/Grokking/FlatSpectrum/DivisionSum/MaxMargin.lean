module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.MaxMarginCode
public import Transformer.Grokking.FlatSpectrum.DivisionSum.MaxMarginLearnable
public import Transformer.Grokking.FlatSpectrum.Training.CharacterCode
public import Transformer.Grokking.FlatSpectrum.Training.CrossEntropyRun
public import Transformer.Grokking.FlatSpectrum.Training.MarginDirection

/-!
# The table of `a / b + c` modulo 97 is the only model of largest margin

Source: `experiments/capri_milli_v3/README.md`, the task `(a / b + c) mod 97`, and
`review/flat_spectrum.md`, *Training with cross-entropy* (added), item XE11, for a learnable set
of seen questions in place of all questions (added). A model `X` is read with the code `ψ`: the
logit of the candidate `q` at the question `((a, b), c)` is `Re (conj ψ(q) X((a, b), c))`. The code
is mirrored at the gap `1 − cos (2π/97)` (`isMirroredCode_answers`), and the table
`K = ψ(a / b) ψ(c)` is of rank one with unimodular factors, so `‖K‖_S1 = √(9312 · 97) = √903264`.

Let the seen questions `Ω` be learnable. Then the largest margin of a product of nuclear norm at
most one is `(1 − cos (2π/97)) / √903264` (`maxMargin_answerKernel`), as if every question were
seen, and `K / ‖K‖_S1` is the only product that reaches it (`eq_inv_smul_answerKernel`,
`margin_eq_maxMargin_iff_eq_inv_smul_answerKernel`). The proof is that of `MaxMarginCode`: the plan
is a dual certificate of the nuclear norm, and equality spreads along the connected cells.

The witness is every question seen but `0 / 1 + 0` (`learnable_all_but_one`). There, as the weight
decay vanishes, the trained fits of the cross-entropy converge in direction to the whole table.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum

open Matrix Training

attribute [local instance] fact97

/-- The factor `ψ(a / b)` of the table is unimodular. -/
lemma pairFactor_unit (pair : Pair) :
    ‖(ZMod.stdAddChar (pair.1 / (pair.2 : ZMod 97)) : ℂ)‖ = 1 :=
  AddChar.norm_apply _ _

/-- The factor `ψ(c)` of the table is unimodular. -/
lemma summandFactor_unit (summand : ZMod 97) : ‖(ZMod.stdAddChar summand : ℂ)‖ = 1 :=
  AddChar.norm_apply _ _

/-- The code `ψ` of the answers is mirrored at the gap `1 − cos (2π/97)`. -/
lemma isMirroredCode_answers :
    IsMirroredCode (ZMod.stdAddChar : ZMod 97 → ℂ) (1 - Real.cos (2 * Real.pi / 97)) := by
  simpa using isMirroredCode_stdAddChar (p := 97) (by norm_num)

/-- The gap of the code `ψ` is positive. -/
lemma one_sub_cos_pos : 0 < 1 - Real.cos (2 * Real.pi / 97) := by
  simpa using one_sub_cos_two_pi_div_pos (p := 97) (by norm_num)

/-- The table shows the answer of every question of `Ω`. -/
lemma answerKernel_shows {Ω : Set Question} (question : Ω) :
    vecMulVec (fun pair : Pair => (ZMod.stdAddChar (pair.1 / (pair.2 : ZMod 97)) : ℂ))
      (fun summand => ZMod.stdAddChar summand) question.1.1 question.1.2 =
      ZMod.stdAddChar (answer question.1) := by
  rw [← answerKernel_eq_vecMulVec]
  rfl

section Learnable

variable {Ω : Set Question} (seen : Learnable Ω)

include seen

/-- **The largest margin on learnable questions** is `(1 − cos (2π/97)) / √903264`: the seen
questions `Ω` have the largest margin of all `903264` questions. -/
theorem maxMargin_answerKernel :
    maxMargin (codeProbe (ZMod.stdAddChar : ZMod 97 → ℂ) fun question : Ω => question.1)
        (fun question : Ω => answer question.1) =
      (1 - Real.cos (2 * Real.pi / 97)) / √903264 := by
  have := nonempty_of_learnable seen
  have := Fintype.ofFinite Ω
  obtain ⟨plan, transport⟩ := exists_plan_of_learnable seen
  rw [maxMargin_eq_of_transport isMirroredCode_answers one_sub_cos_pos pairFactor_unit
    summandFactor_unit answerKernel_shows transport, nuclearNorm_vecMulVec_unit pairFactor_unit
    summandFactor_unit, card_pair, ZMod.card, ← Real.sqrt_mul (Nat.cast_nonneg _)]
  norm_num

/-- The table scaled to nuclear norm one has the largest margin. -/
theorem margin_inv_smul_answerKernel_eq_maxMargin :
    margin (codeProbe (ZMod.stdAddChar : ZMod 97 → ℂ) fun question : Ω => question.1)
        (fun question : Ω => answer question.1) ((nuclearNorm answerKernel)⁻¹ • answerKernel) =
      maxMargin (codeProbe (ZMod.stdAddChar : ZMod 97 → ℂ) fun question : Ω => question.1)
        fun question : Ω => answer question.1 := by
  have := nonempty_of_learnable seen
  have := Fintype.ofFinite Ω
  obtain ⟨plan, transport⟩ := exists_plan_of_learnable seen
  rw [answerKernel_eq_vecMulVec]
  exact margin_inv_smul_eq_maxMargin isMirroredCode_answers one_sub_cos_pos pairFactor_unit
    summandFactor_unit answerKernel_shows transport

/-- **The scaled table is the only product of largest margin on learnable questions**: a product
with `‖Z‖_S1 ≤ 1` and `μ(Z) = μ*` is `K / ‖K‖_S1`. In this form it is the hypothesis `huniq` of
`Training.tendsto_inv_smul_of_unique`. -/
theorem eq_inv_smul_answerKernel {Z : Matrix Pair (ZMod 97) ℂ} (norm_le : nuclearNorm Z ≤ 1)
    (largest : margin (codeProbe (ZMod.stdAddChar : ZMod 97 → ℂ) fun question : Ω => question.1)
        (fun question : Ω => answer question.1) Z =
      maxMargin (codeProbe (ZMod.stdAddChar : ZMod 97 → ℂ) fun question : Ω => question.1)
        fun question : Ω => answer question.1) :
    Z = (nuclearNorm answerKernel)⁻¹ • answerKernel := by
  have := nonempty_of_learnable seen
  have := Fintype.ofFinite Ω
  obtain ⟨plan, transport⟩ := exists_plan_of_learnable seen
  rw [answerKernel_eq_vecMulVec]
  exact eq_inv_smul_of_margin_eq_maxMargin isMirroredCode_answers one_sub_cos_pos
    pairFactor_unit summandFactor_unit answerKernel_shows transport
    (by rw [Subtype.range_coe]; exact connected_of_learnable seen) norm_le largest

/-- **A matrix has nuclear norm at most one and the largest margin on learnable questions exactly
when it is the table `ψ(a / b + c)` scaled to nuclear norm one.** -/
theorem margin_eq_maxMargin_iff_eq_inv_smul_answerKernel (Z : Matrix Pair (ZMod 97) ℂ) :
    (nuclearNorm Z ≤ 1 ∧
      margin (codeProbe (ZMod.stdAddChar : ZMod 97 → ℂ) fun question : Ω => question.1)
          (fun question : Ω => answer question.1) Z =
        maxMargin (codeProbe (ZMod.stdAddChar : ZMod 97 → ℂ) fun question : Ω => question.1)
          fun question : Ω => answer question.1) ↔
      Z = (nuclearNorm answerKernel)⁻¹ • answerKernel := by
  refine ⟨fun largest => eq_inv_smul_answerKernel seen largest.1 largest.2, ?_⟩
  rintro rfl
  exact ⟨nuclearNorm_inv_smul_le _, margin_inv_smul_answerKernel_eq_maxMargin seen⟩

end Learnable

/-! The witness: every question seen but `0 / 1 + 0`. -/

example := maxMargin_answerKernel learnable_all_but_one

example := (margin_eq_maxMargin_iff_eq_inv_smul_answerKernel learnable_all_but_one _).mpr rfl

example := eq_inv_smul_answerKernel learnable_all_but_one (nuclearNorm_inv_smul_le _)
  (margin_inv_smul_answerKernel_eq_maxMargin learnable_all_but_one)

open Filter Topology in
/-- With `0 / 1 + 0` unseen and the weight decays `1 / (j + 1)`, the trained fits of width `97`
exist, and they converge in direction to the whole table. -/
example : ∃ (Us : ℕ → Matrix Pair (Fin 97) ℂ) (Vs : ℕ → Matrix (ZMod 97) (Fin 97) ℂ),
    Tendsto (fun step => (nuclearNorm (Us step * (Vs step)ᴴ))⁻¹ • (Us step * (Vs step)ᴴ)) atTop
      (𝓝 ((nuclearNorm answerKernel)⁻¹ • answerKernel)) := by
  classical
  have := nonempty_of_learnable learnable_all_but_one
  obtain ⟨Us, Vs, trained⟩ := exists_seq_isDecayedMin_ceLoss (k := Fin 97)
    (codeProbe (ZMod.stdAddChar : ZMod 97 → ℂ)
      fun question : {question : Question | question ≠ ((0, 1), 0)} => question.1)
    (fun question => answer question.1) (lams := fun step => 1 / ((step : ℝ) + 1))
    (fun step => by positivity) (Or.inr (by rw [ZMod.card, Fintype.card_fin]))
  refine ⟨Us, Vs, tendsto_inv_smul_of_unique (X₀ := answerKernel) ?_ (fun step => by positivity)
    tendsto_one_div_add_atTop_nhds_zero_nat trained
    fun _ norm_le largest => eq_inv_smul_answerKernel learnable_all_but_one norm_le largest⟩
  rw [margin_codeProbe_eq isMirroredCode_answers fun _ => rfl]
  exact one_sub_cos_pos

end Transformer.Grokking.FlatSpectrum.DivisionSum
