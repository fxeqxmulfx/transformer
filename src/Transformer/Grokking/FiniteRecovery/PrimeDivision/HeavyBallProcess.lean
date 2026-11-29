module

public import Transformer.Grokking.FiniteRecovery.PrimeDivision.HeavyBallMoments
import Mathlib.Probability.Independence.InfinitePi
import Mathlib.Probability.Independence.Integration

/-!
# The heavy-ball moment recursion for independent batches

The actual pair of errors is a measurable function of the finite past.
Independence of the new coefficient splits each mixed integral, yielding
the three-moment update.
-/

@[expose] public section

open Finset MeasureTheory ProbabilityTheory Filter
open scoped ENNReal Topology

namespace Transformer.Grokking.FiniteRecovery

/-- The current and previous error of a scalar heavy-ball iterate. -/
def heavyBallErrorState {Ω : Type*} (β : ℝ) (A : ℕ → Ω → ℝ) (x y : ℝ) :
    ℕ → Ω → ℝ × ℝ
  | 0 => fun _ => (x, y)
  | n + 1 => fun ω =>
    let z := heavyBallErrorState β A x y n ω
    (A n ω * z.1 - β * z.2, z.1)

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]

private theorem heavyBallErrorState_measurable (β : ℝ) (A : ℕ → Ω → ℝ) (x y : ℝ)
    (hm : ∀ n, Measurable (A n)) (n : ℕ) : Measurable (heavyBallErrorState β A x y n) := by
  induction n with
  | zero => exact measurable_const
  | succ n ih =>
    have hx := measurable_fst.comp ih
    have hy := measurable_snd.comp ih
    exact (((hm n).mul hx).sub (hy.const_mul β)).prodMk hx

omit [IsProbabilityMeasure μ] in
private theorem heavyBallErrorState_indep (β : ℝ) (A : ℕ → Ω → ℝ) (x y : ℝ)
    (hm : ∀ n, Measurable (A n)) (hi : iIndepFun A μ) (n : ℕ) :
    IndepFun (heavyBallErrorState β A x y n) (A n) μ := by
  let P := (i : range n) → ℝ
  let U (j : ℕ) (z : P) := if h : j < n then z ⟨j, Finset.mem_range.mpr h⟩ else 0
  have hU (j : ℕ) : Measurable (U j) := by
    unfold U
    split
    · exact measurable_pi_apply _
    · exact measurable_const
  have he (j : ℕ) (hj : j ≤ n) (ω : Ω) :
      heavyBallErrorState β U x y j (fun i => A i ω) = heavyBallErrorState β A x y j ω := by
    induction j with
    | zero => rfl
    | succ j ih =>
      have hlt : j < n := hj
      simp only [heavyBallErrorState, U, dite_eq_left hlt, ih hlt.le]
  have hDisjoint : Disjoint (range n) {n} := Finset.disjoint_singleton_right.mpr Finset.notMem_range_self
  have h := (hi.indepFun_finset (range n) {n} hDisjoint hm).comp
    (heavyBallErrorState_measurable β U x y hU n)
    (measurable_pi_apply ⟨n, Finset.mem_singleton_self n⟩)
  convert h using 1
  · funext ω
    exact (he n le_rfl ω).symm
  · rfl

private theorem heavyBallErrorState_memLp (β : ℝ) (A : ℕ → Ω → ℝ) (x y : ℝ)
    (hA : ∀ n, MemLp (A n) ⊤ μ) (n : ℕ) :
    MemLp (fun ω => (heavyBallErrorState β A x y n ω).1) 2 μ ∧
      MemLp (fun ω => (heavyBallErrorState β A x y n ω).2) 2 μ := by
  induction n with
  | zero => exact ⟨memLp_const _, memLp_const _⟩
  | succ n ih => exact ⟨((hA n).fun_mul ih.1).sub (ih.2.const_mul β), ih.1⟩

/-- The second moments of a random pair. -/
noncomputable def heavyBallPairMoments (μ : Measure Ω) (Z : Ω → ℝ × ℝ) : HeavyBallMoments :=
  ⟨∫ ω, (Z ω).1 ^ 2 ∂μ, ∫ ω, (Z ω).1 * (Z ω).2 ∂μ, ∫ ω, (Z ω).2 ^ 2 ∂μ⟩

omit [IsProbabilityMeasure μ] in
private theorem heavyBallPairMoments_step (β : ℝ) (A : Ω → ℝ) (Z : Ω → ℝ × ℝ)
    (hAm : Measurable A) (hZm : Measurable Z) (hInd : IndepFun Z A μ)
    (hA : MemLp A ⊤ μ) (hX : MemLp (fun ω => (Z ω).1) 2 μ)
    (hY : MemLp (fun ω => (Z ω).2) 2 μ)
    {c v : ℝ} (h₁ : (∫ ω, A ω ∂μ) = c) (h₂ : (∫ ω, A ω ^ 2 ∂μ) = c ^ 2 + v) :
    heavyBallPairMoments μ (fun ω => (A ω * (Z ω).1 - β * (Z ω).2, (Z ω).1)) =
      heavyBallMomentStep β c v (heavyBallPairMoments μ Z) := by
  let X (ω : Ω) := (Z ω).1
  let Y (ω : Ω) := (Z ω).2
  have hAx : MemLp (fun ω => A ω * X ω) 2 μ := hA.fun_mul hX
  have hXX : Integrable (fun ω => A ω ^ 2 * X ω ^ 2) μ := by
    simpa only [mul_pow] using hAx.integrable_sq
  have hXY : Integrable (fun ω => A ω * (X ω * Y ω)) μ := by
    simpa only [mul_assoc] using (memLp_one_iff_integrable.mp (hAx.fun_mul hY))
  have hCross : Integrable (fun ω => X ω * Y ω) μ :=
    memLp_one_iff_integrable.mp (hX.fun_mul hY)
  have hAXX : Integrable (fun ω => A ω * X ω ^ 2) μ := by
    simpa only [← mul_assoc, pow_two] using (memLp_one_iff_integrable.mp (hAx.fun_mul hX))
  have hI (f : ℝ → ℝ) (g : ℝ × ℝ → ℝ) (hf : Measurable f) (hg : Measurable g) :
      (∫ ω, f (A ω) * g (Z ω) ∂μ) = (∫ ω, f (A ω) ∂μ) * (∫ ω, g (Z ω) ∂μ) :=
    (hInd.symm.comp hf hg).integral_fun_mul_eq_mul_integral
      (hf.comp hAm).aestronglyMeasurable (hg.comp hZm).aestronglyMeasurable
  have hSquare₀ : (∫ ω, A ω ^ 2 * X ω ^ 2 ∂μ) = (c ^ 2 + v) * ∫ ω, X ω ^ 2 ∂μ := by
    rw [← h₂]
    exact hI (fun a => a ^ 2) (fun z => z.1 ^ 2)
      (measurable_id.pow_const 2) (measurable_fst.pow_const 2)
  have hCross₀ : (∫ ω, A ω * (X ω * Y ω) ∂μ) = c * ∫ ω, X ω * Y ω ∂μ := by
    simpa only [id_eq, h₁] using hI id (fun z => z.1 * z.2)
      measurable_id (measurable_fst.mul measurable_snd)
  have hSq₁ : (∫ ω, A ω * X ω ^ 2 ∂μ) = c * ∫ ω, X ω ^ 2 ∂μ := by
    simpa only [id_eq, h₁] using hI id (fun z => z.1 ^ 2) measurable_id (measurable_fst.pow_const 2)
  change HeavyBallMoments.mk (∫ ω, (A ω * X ω - β * Y ω) ^ 2 ∂μ)
    (∫ ω, (A ω * X ω - β * Y ω) * X ω ∂μ) (∫ ω, X ω ^ 2 ∂μ) = _
  change _ = HeavyBallMoments.mk
    ((c ^ 2 + v) * (∫ ω, X ω ^ 2 ∂μ) - 2 * β * c * (∫ ω, X ω * Y ω ∂μ) +
      β ^ 2 * (∫ ω, Y ω ^ 2 ∂μ))
    (c * (∫ ω, X ω ^ 2 ∂μ) - β * (∫ ω, X ω * Y ω ∂μ)) (∫ ω, X ω ^ 2 ∂μ)
  congr 1
  · have he (ω : Ω) : (A ω * X ω - β * Y ω) ^ 2 =
        A ω ^ 2 * X ω ^ 2 - (2 * β) * (A ω * (X ω * Y ω)) + β ^ 2 * Y ω ^ 2 := by ring
    simp_rw [he]
    have hY₂ : Integrable (fun ω => β ^ 2 * Y ω ^ 2) μ := hY.integrable_sq.const_mul _
    have hSub : Integrable (fun ω => A ω ^ 2 * X ω ^ 2 - 2 * β * (A ω * (X ω * Y ω))) μ :=
      hXX.sub (hXY.const_mul _)
    rw [integral_add hSub hY₂, integral_sub hXX (hXY.const_mul _),
      integral_const_mul, integral_const_mul, hSquare₀, hCross₀]
    ring
  · have he (ω : Ω) : (A ω * X ω - β * Y ω) * X ω =
        A ω * X ω ^ 2 - β * (X ω * Y ω) := by ring
    simp_rw [he]
    rw [integral_sub hAXX (hCross.const_mul _), integral_const_mul, hSq₁]

/-- Fresh coefficients with common first two moments realize the heavy-ball
moment recurrence for every deterministic initialization. -/
theorem heavyBallPairMoments_heavyBallErrorState (β : ℝ) (A : ℕ → Ω → ℝ) (x y : ℝ)
    (hm : ∀ n, Measurable (A n)) (hi : iIndepFun A μ) (hA : ∀ n, MemLp (A n) ⊤ μ)
    {c v : ℝ} (hc : ∀ n, (∫ ω, A n ω ∂μ) = c)
    (hv : ∀ n, (∫ ω, A n ω ^ 2 ∂μ) = c ^ 2 + v) (n : ℕ) :
    heavyBallPairMoments μ (heavyBallErrorState β A x y n) = heavyBallMomentRun β c v x y n := by
  induction n with
  | zero => simp [heavyBallPairMoments, heavyBallErrorState, heavyBallMomentRun]
  | succ n ih =>
    have hM := heavyBallErrorState_memLp β A x y hA n
    rw [heavyBallErrorState, heavyBallMomentRun,
      heavyBallPairMoments_step β (A n) (heavyBallErrorState β A x y n) (hm n)
        (heavyBallErrorState_measurable β A x y hm n) (heavyBallErrorState_indep β A x y hm hi n)
        (hA n) hM.1 hM.2 (hc n) (hv n), ih]

example :=
  let ν : Measure ℝ := Measure.dirac 0
  letI : IsProbabilityMeasure ν := by dsimp [ν]; infer_instance
  let P := fun _ : ℕ => ν
  let μ := Measure.infinitePi P
  let A : ℕ → (ℕ → ℝ) → ℝ := fun _ _ => 1
  let hi : iIndepFun A μ :=
    iIndepFun_infinitePi (P := P) (X := fun _ _ => (1 : ℝ)) (fun _ => measurable_const)
  heavyBallPairMoments_heavyBallErrorState (μ := μ) (1 / 2) A 2 1
    (fun _ => measurable_const) hi (fun _ => memLp_const _)
    (c := 1) (v := 0) (by simp [A]) (by simp [A]) 3

end Transformer.Grokking.FiniteRecovery
