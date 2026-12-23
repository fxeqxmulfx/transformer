module

public import Transformer.TwoBases.SelfFound.TrainingTakeOut

/-!
# One unit after another: every character is found, and the labels are reproduced

Source: the question whether product units find the two bases of `a / b + c` by themselves, for the
training of `TrainingDefs`. The labels are a table of `TrainingForm`: a sum over the characters `i`
of the group of second inputs, each times an orthogonal projection `part i`. Suppose that every
unit, trained on what the units before it left, ends with a single wave of that residual. This is
the statement about one unit; the files `TrainingAlternate*` prove it for almost every start of the
rule `alternate`.

`trained_units` draws the conclusions for the whole layer, when it has as many units as the
dimensions of the parts add up to.

* Every trained unit has a single character.
* A character is found by exactly as many units as its part has dimensions. When these are all `1`,
  every new unit takes a character that no unit has taken before.
* Nothing is left of the labels, so the layer reproduces them exactly.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix
open scoped ComplexConjugate ComplexOrder

variable {A B D I : Type*} [Fintype A] [DecidableEq I]

lemma trace_nonneg_of_isParts {part : I → Matrix A A ℂ} (parts : IsParts part)
    (i : I) : 0 ≤ (part i).trace := by
  have h := (posSemidef_conjTranspose_mul_self (part i)).trace_nonneg
  rwa [parts.adjoint, parts.mul_self] at h

/-- When the dimensions add up to `0`, every part is `0`. -/
lemma IsParts.eq_zero_of_sum_trace [Fintype I] {part : I → Matrix A A ℂ} (parts : IsParts part)
    (h : ∑ i, (part i).trace = 0) : part = 0 := by
  funext i
  exact parts.eq_zero_of_trace
    ((sum_eq_zero_iff_of_nonneg fun i _ => trace_nonneg_of_isParts parts i).mp h i (mem_univ i))

omit [Fintype A] in
lemma card_before_succ {N : ℕ} (character : Fin N → I) (j : Fin N) (i : I) :
    #{l : Fin N | l.castSucc < j.succ ∧ character l = i} =
      #{l : Fin N | l.castSucc < j.castSucc ∧ character l = i} +
        if i = character j then 1 else 0 := by
  have before (l : Fin N) : l.castSucc < j.succ ↔ l = j ∨ l.castSucc < j.castSucc := by
    simp only [Fin.lt_def, Fin.ext_iff, Fin.val_succ, Fin.val_castSucc]
    omega
  split_ifs with h
  · rw [← card_insert_of_notMem (a := j) (by simp)]
    congr 1
    ext l
    simp only [mem_filter, mem_univ, true_and, mem_insert, before]
    grind
  · rw [add_zero]
    congr 1
    ext l
    simp only [mem_filter, mem_univ, true_and, before]
    grind

variable [Fintype B] [Fintype D] [Fintype I] [DecidableEq A] {wave : I → B → ℂ}
  {part : I → Matrix A A ℂ} {features : D → A → ℂ} {mass featureMass : ℝ} {N : ℕ}
  {find : Fin N → (A → B → A → ℂ) → ProductUnit A B A}

/-- Unit `j`, trained on what the units before it left, ends with a single wave of that residual, as
long as the residual has the form of the labels and is not zero. -/
def Settles (features : D → A → ℂ) (wave : I → B → ℂ) (labels : D → B → A → ℂ)
    (find : Fin N → (A → B → A → ℂ) → ProductUnit A B A) (j : Fin N) : Prop :=
  ∀ part, IsParts part → part ≠ 0 →
    leftover features labels find j.castSucc = formData features wave part →
      ∃ i, SingleWave wave part i (find j (seen features (formData features wave part)))

/-- **The residual keeps its form all along.** Before unit `j`, when the units before it have
settled, the residual is again a sum over the characters, with parts that have lost one dimension
for each unit with their character. -/
theorem exists_parts (waves : IsOrthogonal wave mass)
    (orthogonal : IsOrthogonal (fun i d => features d i) featureMass) (parts : IsParts part)
    (dimensions : ∑ i, (part i).trace = N) :
    ∃ (rest : Fin (N + 1) → I → Matrix A A ℂ) (character : Fin N → I),
      ∀ j, (∀ l : Fin N, l.castSucc < j →
          Settles features wave (formData features wave part) find l) →
        IsParts (rest j) ∧
        leftover features (formData features wave part) find j = formData features wave (rest j) ∧
        (∀ i, part i * rest j i = rest j i) ∧
        (∀ i, (rest j i).trace + #{l : Fin N | l.castSucc < j ∧ character l = i} =
          (part i).trace) ∧
        ∑ i, (rest j i).trace = N - (j : ℕ) ∧
        ∀ l : Fin N, l.castSucc < j → SingleWave wave (rest l.castSucc) (character l)
          (find l (seen features (formData features wave (rest l.castSucc)))) := by
  classical
  by_cases hN : N = 0
  · subst hN
    refine ⟨fun _ => part, finZeroElim, fun j _ => ⟨parts, ?_, parts.mul_self, ?_, ?_, finZeroElim⟩⟩
    · rw [show j = 0 from Fin.fin_one_eq_zero j]; rfl
    · simp
    · rw [dimensions, show j = 0 from Fin.fin_one_eq_zero j]; simp
  have nonempty : Nonempty I := by
    by_contra h
    rw [not_nonempty_iff] at h
    simp at dimensions
    exact hN (by exact_mod_cast dimensions.symm)
  let unit (j : Fin N) (now : I → Matrix A A ℂ) := find j (seen features (formData features wave now))
  let next (j : Fin N) (now : I → Matrix A A ℂ) : I :=
    Classical.epsilon fun i => SingleWave wave now i (unit j now)
  let rest : Fin (N + 1) → I → Matrix A A ℂ :=
    Fin.induction part fun j now => takeOut now (next j now) (unit j now).1
  have rest_succ (j : Fin N) : rest j.succ =
    takeOut (rest j.castSucc) (next j (rest j.castSucc)) (unit j (rest j.castSucc)).1 := rfl
  refine ⟨rest, fun j => next j (rest j.castSucc), fun j => ?_⟩
  induction j using Fin.induction with
  | zero => exact fun _ => ⟨parts, rfl, parts.mul_self, by simp [rest],
      by simpa [rest] using dimensions, fun l h => absurd h (Fin.not_lt_zero _)⟩
  | succ j ih =>
    intro settles
    have before (l : Fin N) : l.castSucc < j.succ ↔ l = j ∨ l.castSucc < j.castSucc := by
      simp only [Fin.lt_def, Fin.ext_iff, Fin.val_succ, Fin.val_castSucc]
      omega
    obtain ⟨h, form, within, found, count, singles⟩ :=
      ih fun l hl => settles l ((before l).mpr (.inr hl))
    have settled : SingleWave wave (rest j.castSucc) (next j (rest j.castSucc))
        (unit j (rest j.castSucc)) := by
      refine Classical.epsilon_spec (settles j ((before j).mpr (.inl rfl)) _ h (fun zero => ?_) form)
      rw [zero, Fin.val_castSucc] at count
      simp only [Pi.zero_apply, trace_zero, sum_const_zero] at count
      have : (N : ℂ) = (j : ℕ) := by linear_combination -count
      exact j.isLt.ne' (by exact_mod_cast this)
    refine ⟨h.takeOut settled.within settled.nonzero, ?_, fun i => ?_, fun i => ?_, ?_,
      fun l hl => ?_⟩
    · rw [leftover_succ, trained, form]
      exact formData_sub_contribution waves orthogonal settled
    · rw [rest_succ, ← h.mul_takeOut settled.within, ← mul_assoc, within]
    · rw [← found i, rest_succ, card_before_succ (fun l => next l (rest l.castSucc)),
        trace_takeOut _ _ _ settled.nonzero]
      push_cast
      ring
    · rw [rest_succ, sum_trace_takeOut _ _ settled.nonzero, count, Fin.val_succ, Fin.val_castSucc]
      push_cast
      ring
    · rcases (before l).mp hl with rfl | hl
      · exact settled
      · exact singles l hl

/-- While units are left to train, the residual is a nonzero table of the same form. -/
lemma exists_unfinished (waves : IsOrthogonal wave mass)
    (orthogonal : IsOrthogonal (fun i d => features d i) featureMass) (parts : IsParts part)
    (dimensions : ∑ i, (part i).trace = N) (j : Fin N)
    (settles : ∀ l < j, Settles features wave (formData features wave part) find l) :
    ∃ rest, IsParts rest ∧ rest ≠ 0 ∧
      leftover features (formData features wave part) find j.castSucc =
        formData features wave rest := by
  obtain ⟨rest, character, all⟩ := exists_parts (find := find) waves orthogonal parts dimensions
  obtain ⟨h, form, -, -, count, -⟩ := all j.castSucc fun l hl => settles l (by simpa using hl)
  refine ⟨rest j.castSucc, h, fun zero => ?_, form⟩
  rw [zero, Fin.val_castSucc] at count
  simp only [Pi.zero_apply, trace_zero, sum_const_zero] at count
  have : (N : ℂ) = (j : ℕ) := by linear_combination -count
  exact j.isLt.ne' (by exact_mod_cast this)

/-- **Units trained one after another find the characters and reproduce the labels.** Let the
labels be a table whose parts have `N` dimensions in all, and let every one of `N` units, trained on
what the units before it left, end with a single wave. Then every trained unit has a single
character of the group, a character is found by as many units as its part has dimensions, and
nothing is left of the labels. -/
theorem trained_units (waves : IsOrthogonal wave mass)
    (orthogonal : IsOrthogonal (fun i d => features d i) featureMass) (parts : IsParts part)
    (dimensions : ∑ i, (part i).trace = N)
    (settles : ∀ j, Settles features wave (formData features wave part) find j) :
    ∃ character : Fin N → I,
      (∀ j, SingleWave wave part (character j)
        (trained features (formData features wave part) find j)) ∧
      (∀ i, (#{j | character j = i} : ℂ) = (part i).trace) ∧
      ∑ j, contribution features (trained features (formData features wave part) find j) =
        formData features wave part := by
  obtain ⟨rest, character, all'⟩ := exists_parts (find := find) waves orthogonal parts dimensions
  have all (j : Fin (N + 1)) := all' j fun l _ => settles l
  have single (j : Fin N) := (all (Fin.last N)).2.2.2.2.2 j (Fin.castSucc_lt_last j)
  have empty : rest (Fin.last N) = 0 := by
    refine (all _).1.eq_zero_of_sum_trace ?_
    have total : ∑ i, (#{l : Fin N | l.castSucc < Fin.last N ∧ character l = i} : ℂ) = N := by
      have h := card_eq_sum_card_fiberwise (f := character) (s := univ) (t := univ) (by simp)
      simp only [Fin.castSucc_lt_last, true_and]
      rw [← Nat.cast_sum, ← h, card_univ, Fintype.card_fin]
    have h := sum_congr rfl fun i (_ : i ∈ univ) => (all (Fin.last N)).2.2.2.1 i
    rw [sum_add_distrib, total, dimensions] at h
    simpa using h
  refine ⟨character, fun j => ?_, fun i => ?_, ?_⟩
  · have h := (single j).scaled waves orthogonal
    rw [← (all j.castSucc).2.1] at h
    refine ⟨?_, h.nonzero, h.right, h.out⟩
    calc _ = part (character j) *ᵥ (rest j.castSucc (character j) *ᵥ _) := by rw [h.within]; rfl
      _ = _ := by rw [mulVec_mulVec, (all j.castSucc).2.2.1, h.within]; rfl
  · have h := (all (Fin.last N)).2.2.2.1 i
    simpa [empty, Fin.castSucc_lt_last] using h
  · have h := sum_contribution_add_leftover features (formData features wave part) find
    have zero : formData features wave (0 : I → Matrix A A ℂ) = 0 := by
      funext d b c
      simp [formData, formTable]
    rwa [(all (Fin.last N)).2.1, empty, zero, add_zero] at h

end Transformer.TwoBases.SelfFound
