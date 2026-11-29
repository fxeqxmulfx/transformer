module

public import Transformer.Grokking.FiniteRecovery.PrimeDivision.UniformSGD
public import Mathlib.Probability.Distributions.Binomial
import Mathlib.Data.Finset.Powerset

/-!
# Binomial count of quotient hits in a fresh batch

Independence makes the probability of an exact hit set the product of the
success and failure probabilities. Summing over all k-element subsets
gives the binomial coefficient.
-/

@[expose] public section

open Finset MeasureTheory ProbabilityTheory Set
open scoped ENNReal

namespace Transformer.Grokking.FiniteRecovery

local notation "Units97" => (ZMod 97)ˣ
attribute [local instance] unitQuotientMeasurableSpace97 primeNumeratorMeasurableSpace97
local instance instMeasurableSingletonClassUnits97Binomial : MeasurableSingletonClass Units97 :=
  ⟨fun _ => trivial⟩

/-- The number of batch rows whose quotient is q. -/
def primeBatchHits97 {m : ℕ} (batch : Fin m → Units97) (q : Units97) : ℕ :=
  (Finset.univ.filter fun i => batch i = q).card

theorem primeDivisionBatchFrequency97_eq_hits {m : ℕ} (batch : Fin m → Units97) (q : Units97) :
    primeDivisionBatchFrequency97 batch q = (primeBatchHits97 batch q : ℝ) / m := rfl

theorem primeBatchHits97_le {m : ℕ} (batch : Fin m → Units97) (q : Units97) :
    primeBatchHits97 batch q ≤ m := by
  simpa only [primeBatchHits97, Finset.card_univ, Fintype.card_fin] using
    Finset.card_filter_le (s := Finset.univ) (fun i => batch i = q)

/-- Independent quotient draws with a common mass at q yield a binomial count. -/
theorem hasLaw_primeBatchHits97 {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}
    [IsProbabilityMeasure μ] {m : ℕ} (draw : Fin m → Ω → Units97) (hind : iIndepFun draw μ)
    (hmeas : ∀ i, Measurable (draw i)) (q : Units97) (p : Set.Icc (0 : ℝ) 1)
    (hlaw : ∀ i, μ.real {ω | draw i ω = q} = p) :
    HasLaw (fun ω => primeBatchHits97 (fun i => draw i ω) q) (ProbabilityTheory.binomial m p) μ := by
  classical
  let H (ω : Ω) := Finset.univ.filter fun i => draw i ω = q
  have hH : Measurable H :=
    (measurable_of_countable fun a : Fin m → Units97 => Finset.univ.filter fun i => a i = q).comp
      (Measurable.of_eval hmeas)
  have hC : Measurable (fun ω => (H ω).card) := (measurable_of_countable (Finset.card : Finset (Fin m) → ℕ)).comp hH
  refine ⟨hC.aemeasurable, Measure.ext_of_singleton fun k => ?_⟩
  change μ.map (fun ω => (H ω).card) {k} = _
  rw [Measure.map_apply hC (measurableSet_singleton k)]
  apply (ENNReal.toReal_eq_toReal_iff' (measure_ne_top _ _) (measure_ne_top _ _)).mp
  change μ.real ((fun ω => (H ω).card) ⁻¹' {k}) = (ProbabilityTheory.binomial m p).real {k}
  rw [ProbabilityTheory.binomial_real_singleton]
  let S := (Finset.univ : Finset (Fin m)).powersetCard k
  let E (s : Finset (Fin m)) := H ⁻¹' {s}
  have hE (s : Finset (Fin m)) : MeasurableSet (E s) := (measurableSet_singleton s).preimage hH
  have heq : (fun ω => (H ω).card) ⁻¹' {k} = ⋃ s ∈ S, E s := by
    ext ω
    simp only [Set.mem_preimage, Set.mem_singleton_iff, Set.mem_iUnion, E]
    constructor
    · intro h
      exact ⟨H ω, Finset.mem_powersetCard.mpr ⟨subset_univ _, h⟩, rfl⟩
    · rintro ⟨s, hs, hω⟩
      rw [hω]
      exact (Finset.mem_powersetCard.mp hs).2
  have hEdis : (S : Set (Finset (Fin m))).PairwiseDisjoint E := by
    intro s _ t _ hst
    exact (Set.disjoint_singleton.mpr hst).preimage H
  have hprob (s : Finset (Fin m)) (hs : s ∈ S) :
      μ.real (E s) = (p : ℝ) ^ k * (1 - p) ^ (m - k) := by
    let B (i : Fin m) : Set Units97 := if i ∈ s then {q} else {q}ᶜ
    have hB (i : Fin m) : MeasurableSet (B i) := by
      dsimp [B]
      split
      · exact measurableSet_singleton q
      · exact (measurableSet_singleton q).compl
    have hEb : E s = ⋂ i ∈ (Finset.univ : Finset (Fin m)), draw i ⁻¹' B i := by
      ext ω
      simp only [E, Set.mem_preimage, Set.mem_singleton_iff, Finset.ext_iff, H, Finset.mem_filter,
        Finset.mem_univ, true_and, Set.mem_iInter, forall_const]
      apply forall_congr'
      intro i
      by_cases hi : i ∈ s <;> simp [B, hi]
    have hLawPreimage (i : Fin m) : μ.real (draw i ⁻¹' {q}) = p := by
      rw [show draw i ⁻¹' {q} = {ω | draw i ω = q} by ext ω; simp]
      exact hlaw i
    have hLawB (i : Fin m) : μ.real (draw i ⁻¹' B i) = if i ∈ s then (p : ℝ) else 1 - p := by
      by_cases hi : i ∈ s
      · simpa only [B, ite_eq_left hi] using hLawPreimage i
      · simp only [B, ite_eq_right hi, Set.preimage_compl]
        rw [measureReal_compl ((measurableSet_singleton q).preimage (hmeas i)), hLawPreimage]
        simp [measureReal_def]
    rw [hEb, measureReal_def, hind.measure_inter_preimage_eq_mul Finset.univ (fun i _ => hB i),
      ENNReal.toReal_prod]
    change (∏ i, μ.real (draw i ⁻¹' B i)) = _
    simp_rw [hLawB, Finset.prod_ite]
    have hk : s.card = k := (Finset.mem_powersetCard.mp hs).2
    have hf : Finset.univ.filter (fun i => i ∈ s) = s := by ext i; simp
    have hn : (Finset.univ.filter fun i : Fin m => i ∉ s).card = m - k := by
      have hcard := Finset.card_filter_add_card_filter_not (s := Finset.univ) (fun i => i ∈ s)
      rw [hf, hk, Finset.card_univ, Fintype.card_fin] at hcard
      omega
    simp only [Finset.prod_const, hf, hk, hn]
  rw [heq, measureReal_biUnion_finset hEdis (fun s _ => hE s) (fun _ _ => measure_ne_top _ _)]
  calc
    _ = ∑ _s ∈ S, ((p : ℝ) ^ k * (1 - p) ^ (m - k)) := Finset.sum_congr rfl hprob
    _ = _ := by
      simp only [Finset.sum_const, nsmul_eq_mul, S, Finset.card_powersetCard,
        Finset.card_univ, Fintype.card_fin]
      ring

example :=
  let hx : (2 : ℝ) ≤ 100 := by norm_num
  letI := isProbabilityMeasure_primeDivisionBatchMeasure97 (m := 2) hx
  hasLaw_primeBatchHits97 _ (iIndepFun_primeDivisionBatchQuotient97 (m := 2) hx 1)
    (measurable_primeDivisionBatchQuotient97 1) 1
    ⟨primeDivisionFrequency97 1 1 100, by
      rw [← measureReal_primeDivisionBatchQuotient97 hx 1 1 (0 : Fin 2)]
      exact ⟨measureReal_nonneg, measureReal_le_one⟩⟩
    (measureReal_primeDivisionBatchQuotient97 hx 1 1)

end Transformer.Grokking.FiniteRecovery
