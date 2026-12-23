module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.CrossEntropySlack
public import Transformer.Grokking.FlatSpectrum.DivisionSum.CrossEntropyTable

/-!
# A trained fit of the cross-entropy answers every question of the task

Source: the task `(a / b + c) mod 97` of `experiments/capri_milli_v3/README.md`, trained with the
cross-entropy on its 97 candidates and weight decay.

The normalized product of a trained fit answers a question when its entry is within
`sin (π/97) / √903264` of the entry of the normalized table (`forall_answers_of_close`). A `slack`
of margin that keeps the unit ball this close gives an explicit weight decay, `decayThreshold`,
below which every trained fit of every width answers all 903264 questions, seen or not
(`forall_answers_of_isDecayedMin_of_slack`).

* If the normalized table is the only product of largest margin for the seen questions, such a
  slack exists by compactness, and so does the bound on the weight decay
  (`exists_decayBound_forall_answers_of_unique`).
* If every question is seen, the slack `(1 − cos (2π/97)) sin² (π/97) / (4 · 903264^(3/2))` serves
  (`forall_answers_of_isDecayedMin_of_all_seen`): the bound is a formula.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum

open Matrix Filter Topology Transformer.Grokking.FlatSpectrum.Training

local instance nontrivialCandidates : Nontrivial (ZMod 97) := ⟨0, 1, by decide⟩

/-- A product whose normalization is within `sin (π/97) / √903264` of the normalized table at
every entry answers every question. -/
lemma forall_answers_of_close {X : Matrix Pair (ZMod 97) ℂ} (norm_pos : 0 < nuclearNorm X)
    (close : ∀ pair summand, ‖((nuclearNorm X)⁻¹ • X -
      (nuclearNorm answerKernel)⁻¹ • answerKernel) pair summand‖ <
        (√903264)⁻¹ * Real.sin (Real.pi / 97)) (question : Question) : Answers X question := by
  refine (answers_smul_of_pos_iff (inv_pos.mpr norm_pos)).mp
    (answers_of_norm_sub_lt_mul_sin (size := (√903264)⁻¹) ?_)
  have entry := close question.1 question.2
  rw [Matrix.sub_apply, Matrix.smul_apply (nuclearNorm answerKernel)⁻¹ answerKernel,
    Complex.real_smul, nuclearNorm_answerKernel] at entry
  exact entry

example (question : Question) : Answers answerKernel question :=
  forall_answers_of_close (nuclearNorm_answerKernel ▸ by positivity) (fun pair summand => by
    rw [sub_self, Matrix.zero_apply, norm_zero]
    exact mul_pos (by positivity) sin_pi_div_pos) question

variable {Sample k : Type*} [Fintype Sample] [Nonempty Sample] [Fintype k]
  {seen : Sample → Question} {slack decay : ℝ} {U : Matrix Pair k ℂ} {V : Matrix (ZMod 97) k ℂ}

/-- **An explicit weight decay for a slack of the margin**: let every product of the unit ball
with the margin at least `(1 − cos (2π/97)) / √903264 − slack` on the seen questions be within
`sin (π/97) / √903264` of the normalized table at every entry. Then for
`0 < decay < decayThreshold κ 1 ((1 − cos (2π/97)) / √903264) slack`, `κ` the number of pairs of a
seen question and a wrong candidate, every trained fit of every width answers every question. -/
theorem forall_answers_of_isDecayedMin_of_slack (slack_pos : 0 < slack)
    (slack_le : slack ≤ codeGap / √903264)
    (near : ∀ Z : Matrix Pair (ZMod 97) ℂ, nuclearNorm Z ≤ 1 →
      codeGap / √903264 - slack ≤ margin (codeProbe (ZMod.stdAddChar : ZMod 97 → ℂ) seen)
        (fun sample => answer (seen sample)) Z →
      ∀ pair summand, ‖(Z - (nuclearNorm answerKernel)⁻¹ • answerKernel) pair summand‖ <
        (√903264)⁻¹ * Real.sin (Real.pi / 97))
    (decay_pos : 0 < decay)
    (decay_lt : decay < decayThreshold (wrongCount (Fintype.card Sample) (Fintype.card (ZMod 97)))
      1 (codeGap / √903264) slack)
    (trained : IsDecayedMin (ceLoss (codeProbe (ZMod.stdAddChar : ZMod 97 → ℂ) seen)
      fun sample => answer (seen sample)) decay U V) (question : Question) :
    Answers (U * Vᴴ) question := by
  obtain ⟨norm_pos, margin_ge⟩ := sub_slack_le_margin_of_isDecayedMin zero_le_one
    (fun sample candidate => by
      rw [frobeniusSq_codeProbe, show ‖(ZMod.stdAddChar candidate : ℂ)‖ = 1 from
        AddChar.norm_apply _ _])
    (nuclearNorm_inv_smul_le answerKernel)
    (fun sample candidate wrong => (margin_inv_smul_answerKernel seen).symm.trans_le
      (margin_le_gap _ wrong)) slack_pos slack_le decay_pos decay_lt trained
  exact forall_answers_of_close norm_pos (near _ (nuclearNorm_inv_smul_le _) margin_ge) question

/-- **Some bound on the weight decay works for every trained fit of every width**, if the
normalized table is the only product of the unit ball with the largest margin on the seen
questions: below it every factorization of least weight-decayed cross-entropy answers every
question, seen or not. -/
theorem exists_decayBound_forall_answers_of_unique
    (unique : ∀ Z : Matrix Pair (ZMod 97) ℂ, nuclearNorm Z ≤ 1 →
      margin (codeProbe (ZMod.stdAddChar : ZMod 97 → ℂ) seen) (fun sample => answer (seen sample))
        Z = maxMargin (codeProbe (ZMod.stdAddChar : ZMod 97 → ℂ) seen)
          (fun sample => answer (seen sample)) →
      Z = (nuclearNorm answerKernel)⁻¹ • answerKernel) :
    ∃ decayBound > 0, ∀ decay, 0 < decay → decay < decayBound →
      ∀ (k : Type*) [Fintype k] (U : Matrix Pair k ℂ) (V : Matrix (ZMod 97) k ℂ),
        IsDecayedMin (ceLoss (codeProbe (ZMod.stdAddChar : ZMod 97 → ℂ) seen)
          fun sample => answer (seen sample)) decay U V →
            ∀ question, Answers (U * Vᴴ) question := by
  have near_mem : {Z : Matrix Pair (ZMod 97) ℂ | ∀ pair summand,
      ‖(Z - (nuclearNorm answerKernel)⁻¹ • answerKernel) pair summand‖ <
        (√903264)⁻¹ * Real.sin (Real.pi / 97)} ∈
      𝓝 ((nuclearNorm answerKernel)⁻¹ • answerKernel) := by
    refine eventually_all.mpr fun pair => eventually_all.mpr fun summand => ?_
    have continuous_entry : Continuous fun Z : Matrix Pair (ZMod 97) ℂ =>
        ‖(Z - (nuclearNorm answerKernel)⁻¹ • answerKernel) pair summand‖ :=
      ((continuous_id.sub continuous_const).matrix_elem pair summand).norm
    refine (continuous_entry.tendsto _).eventually_lt_const ?_
    rw [sub_self, Matrix.zero_apply, norm_zero]
    exact mul_pos (by positivity) sin_pi_div_pos
  obtain ⟨decayBound, bound_pos, inside⟩ :=
    exists_decayBound_forall_isDecayedMin_mem (maxMargin_seen_pos seen) unique near_mem
  exact ⟨decayBound, bound_pos, fun decay decay_pos decay_lt k _ U V trained =>
    have fit := inside decay decay_pos decay_lt k U V trained
    forall_answers_of_close fit.1 fit.2⟩

/-- The slack of the margin that serves when every question is seen. -/
noncomputable def fullSlack : ℝ :=
  codeGap / √903264 * (Real.sin (Real.pi / 97) ^ 2 / (4 * 903264))

lemma fullSlack_pos : 0 < fullSlack :=
  mul_pos (div_pos codeGap_pos (by positivity)) (div_pos (pow_pos sin_pi_div_pos 2) (by norm_num))

lemma fullSlack_le : fullSlack ≤ codeGap / √903264 := by
  refine mul_le_of_le_one_right (div_pos codeGap_pos (by positivity)).le ?_
  rw [div_le_one (by norm_num)]
  linarith [Real.sin_sq_le_one (Real.pi / 97)]

omit [Nonempty Sample] in
/-- With every question seen, `fullSlack` keeps the unit ball within `sin (π/97) / √903264` of the
normalized table: the squared distance is at most `sin² (π/97) / (2 · 903264)`. -/
lemma close_of_margin_ge_sub_fullSlack (all_seen : Function.Surjective seen)
    (Z : Matrix Pair (ZMod 97) ℂ) (ball : nuclearNorm Z ≤ 1)
    (margin_ge : codeGap / √903264 - fullSlack ≤
      margin (codeProbe (ZMod.stdAddChar : ZMod 97 → ℂ) seen) (fun sample => answer (seen sample))
        Z) (pair : Pair) (summand : ZMod 97) :
    ‖(Z - (nuclearNorm answerKernel)⁻¹ • answerKernel) pair summand‖ <
      (√903264)⁻¹ * Real.sin (Real.pi / 97) := by
  have total_sq : √903264 ^ 2 = 903264 := Real.sq_sqrt (by norm_num)
  refine (norm_apply_le_sqrt_frobeniusSq _ pair summand).trans_lt
    ((Real.sqrt_lt' (mul_pos (by positivity) sin_pi_div_pos)).mpr
      ((frobeniusSq_sub_le_of_margin_seen all_seen ball margin_ge).trans_lt ?_))
  have distance_eq : 2 * (fullSlack * √903264 / codeGap) =
      Real.sin (Real.pi / 97) ^ 2 / (2 * 903264) := by
    rw [fullSlack]
    field_simp [codeGap_pos.ne']
    ring
  rw [distance_eq, mul_pow, inv_pow, total_sq]
  linarith [pow_pos sin_pi_div_pos 2]

/-- **With every question seen the weight decay is a formula**: for
`0 < decay < decayThreshold κ 1 ((1 − cos (2π/97)) / √903264) fullSlack`, `κ = 96` times the
number of samples, every trained fit of every width answers every question. -/
theorem forall_answers_of_isDecayedMin_of_all_seen (all_seen : Function.Surjective seen)
    (decay_pos : 0 < decay)
    (decay_lt : decay < decayThreshold (wrongCount (Fintype.card Sample) (Fintype.card (ZMod 97)))
      1 (codeGap / √903264) fullSlack)
    (trained : IsDecayedMin (ceLoss (codeProbe (ZMod.stdAddChar : ZMod 97 → ℂ) seen)
      fun sample => answer (seen sample)) decay U V) (question : Question) :
    Answers (U * Vᴴ) question :=
  forall_answers_of_isDecayedMin_of_slack fullSlack_pos fullSlack_le
    (close_of_margin_ge_sub_fullSlack all_seen) decay_pos decay_lt trained question

example := close_of_margin_ge_sub_fullSlack Function.surjective_id
  ((nuclearNorm answerKernel)⁻¹ • answerKernel) (nuclearNorm_inv_smul_le _) (by
    rw [margin_inv_smul_answerKernel]
    exact sub_le_self _ fullSlack_pos.le) (0, 1) 0

/-- The largest margin belongs to the normalized table alone, so some bound on the weight decay
works for every width. -/
example := exists_decayBound_forall_answers_of_unique (seen := (id : Question → Question))
  fun _ => eq_inv_smul_answerKernel_of_margin_eq Function.surjective_id

/-- At half of the threshold there is a trained fit of width `97`. -/
lemma exists_isDecayedMin_half_threshold :
    ∃ (decay : ℝ) (U : Matrix Pair (Fin 97) ℂ) (V : Matrix (ZMod 97) (Fin 97) ℂ), 0 < decay ∧
      decay < decayThreshold (wrongCount (Fintype.card Question) (Fintype.card (ZMod 97))) 1
        (codeGap / √903264) fullSlack ∧
      IsDecayedMin (ceLoss (codeProbe (ZMod.stdAddChar : ZMod 97 → ℂ) (id : Question → Question))
        fun question => answer (id question)) decay U V := by
  have threshold_pos := decayThreshold_pos (one_le_wrongCount Question (ZMod 97)) zero_le_one
    (div_pos codeGap_pos (by positivity : 0 < √903264)) fullSlack_pos
  obtain ⟨U, V, trained⟩ := exists_isDecayedMin_ceLoss (k := Fin 97)
    (codeProbe (ZMod.stdAddChar : ZMod 97 → ℂ) (id : Question → Question))
    (fun question => answer (id question)) (half_pos threshold_pos)
    (Or.inr (by rw [ZMod.card, Fintype.card_fin]))
  exact ⟨_, U, V, half_pos threshold_pos, half_lt_self threshold_pos, trained⟩

example : ∃ (U : Matrix Pair (Fin 97) ℂ) (V : Matrix (ZMod 97) (Fin 97) ℂ),
    ∀ question, Answers (U * Vᴴ) question := by
  obtain ⟨decay, U, V, decay_pos, decay_lt, trained⟩ := exists_isDecayedMin_half_threshold
  exact ⟨U, V, forall_answers_of_isDecayedMin_of_slack fullSlack_pos fullSlack_le
    (close_of_margin_ge_sub_fullSlack Function.surjective_id) decay_pos decay_lt trained⟩

example : ∃ (U : Matrix Pair (Fin 97) ℂ) (V : Matrix (ZMod 97) (Fin 97) ℂ),
    ∀ question, Answers (U * Vᴴ) question := by
  obtain ⟨decay, U, V, decay_pos, decay_lt, trained⟩ := exists_isDecayedMin_half_threshold
  exact ⟨U, V, forall_answers_of_isDecayedMin_of_all_seen Function.surjective_id decay_pos
    decay_lt trained⟩

end Transformer.Grokking.FlatSpectrum.DivisionSum
