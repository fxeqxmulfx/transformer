module

public import Transformer.Grokking.FiniteRecovery.PrimeDivision.NoiseRecurrence

/-!
# Freshness of the next noisy batch

A state after t updates is a measurable function of the first t batch
pairs. Independence over epochs makes the next pair independent of
both that state and any earlier state.
-/

@[expose] public section

open MeasureTheory ProbabilityTheory Finset

namespace Transformer.Grokking.FiniteRecovery

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}

private theorem measurable_noisyQuotientError97 (A Z : ℕ → Ω → ℝ) (e₀ : ℝ)
    (hA : ∀ t, Measurable (A t)) (hZ : ∀ t, Measurable (Z t)) (t : ℕ) :
    Measurable (noisyQuotientError97 A Z e₀ t) := by
  induction t with
  | zero => exact measurable_const
  | succ t ih => exact ((hA t).mul ih).add (hZ t)

/-- The new multiplier and innovation are independent of all pairs of earlier
coordinate errors, including the error they are about to update. -/
theorem indepFun_noisyQuotientError97_past_pair (A Z : ℕ → Ω → ℝ) (e₀ : ℝ)
    (hA : ∀ t, Measurable (A t)) (hZ : ∀ t, Measurable (Z t))
    (hind : iIndepFun (fun t ω => (A t ω, Z t ω)) μ) {s t : ℕ} (hst : s ≤ t) :
    IndepFun (fun ω => (noisyQuotientError97 A Z e₀ s ω, noisyQuotientError97 A Z e₀ t ω))
      (fun ω => (A t ω, Z t ω)) μ := by
  let P := (i : Finset.range t) → ℝ × ℝ
  let U (j : ℕ) (x : P) := if hj : j < t then (x ⟨j, Finset.mem_range.mpr hj⟩).1 else 0
  let V (j : ℕ) (x : P) := if hj : j < t then (x ⟨j, Finset.mem_range.mpr hj⟩).2 else 0
  have hU (j : ℕ) : Measurable (U j) := by
    dsimp [U]
    split
    · exact measurable_fst.comp (measurable_pi_apply _)
    · exact measurable_const
  have hV (j : ℕ) : Measurable (V j) := by
    dsimp [V]
    split
    · exact measurable_snd.comp (measurable_pi_apply _)
    · exact measurable_const
  have heq (j : ℕ) (hj : j ≤ t) (ω : Ω) :
      noisyQuotientError97 U V e₀ j (fun i => (A i ω, Z i ω)) =
        noisyQuotientError97 A Z e₀ j ω := by
    induction j with
    | zero => rfl
    | succ j ih =>
      have hlt : j < t := hj
      simp only [noisyQuotientError97, U, V, dite_eq_left hlt, ih hlt.le]
  let f (x : P) := (noisyQuotientError97 U V e₀ s x, noisyQuotientError97 U V e₀ t x)
  have hf : Measurable f :=
    (measurable_noisyQuotientError97 U V e₀ hU hV s).prodMk
      (measurable_noisyQuotientError97 U V e₀ hU hV t)
  have hr : Disjoint (Finset.range t) {t} := Finset.disjoint_singleton_right.mpr Finset.notMem_range_self
  have h := (hind.indepFun_finset (Finset.range t) {t} hr (fun i => (hA i).prodMk (hZ i))).comp
    hf (measurable_pi_apply ⟨t, Finset.mem_singleton_self t⟩)
  convert h using 1
  · funext ω
    simp only [Function.comp_def, f, heq s hst ω, heq t le_rfl ω]
  · rfl

/-- In particular the state being updated is independent of the next pair. -/
theorem indepFun_noisyQuotientError97_step (A Z : ℕ → Ω → ℝ) (e₀ : ℝ)
    (hA : ∀ t, Measurable (A t)) (hZ : ∀ t, Measurable (Z t))
    (hind : iIndepFun (fun t ω => (A t ω, Z t ω)) μ) (t : ℕ) :
    IndepFun (noisyQuotientError97 A Z e₀ t) (fun ω => (A t ω, Z t ω)) μ :=
  (indepFun_noisyQuotientError97_past_pair A Z e₀ hA hZ hind (s := t) le_rfl).comp
    measurable_fst measurable_id

end Transformer.Grokking.FiniteRecovery
