module

public import Transformer.Rotate90.CapriMicro.DivisionSeedMatchingFamily
public import Transformer.Rotate90.CapriMicro.DivisionMaskWeightedHall
public import Transformer.Rotate90.CapriMicro.DivisionMatchingLoss
public import Transformer.Grokking.FlatSpectrum.TransportAlignment

/-!
# Weighted rank-one references on the exact division splits

Source: `review/flat_spectrum.md`, *Weighted rank-one references on the two division splits*.
A rank-one comparison may have different row and column amplitudes.
The verified mask supports their squared norms as transport marginals.
A full-table residual and a signed observed residual then bound the
nuclear excess on the native continuation.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset Matrix Grokking.FlatSpectrum

/-- Near-uniform rank-one factor masses can be transported on either
exact observed split. The zero numerator has zero reference mass. -/
theorem divisionSeed_transport_rankOne {seed : UInt32} (hseed : seed = 11 ∨ seed = 17)
    {table : Vector (Fin 9312) 9312} (htable : Reference.splitOrder seed = some table)
    (a : Token → ℂ) (b : Fin 96 → ℂ) {mass : ℝ} (hmass : 0 ≤ mass) (ha₀ : a 0 = 0)
    (ha : ∀ i : Fin 96, 4 * mass / 5 ≤ ‖a i.succ‖ ^ 2 ∧ ‖a i.succ‖ ^ 2 ≤ 6 * mass / 5)
    (hb : ∀ j, 4 * mass / 5 ≤ ‖b j‖ ^ 2 ∧ ‖b j‖ ^ 2 ≤ 6 * mass / 5)
    (hsum : ∑ i, ‖a i‖ ^ 2 = ∑ j, ‖b j‖ ^ 2) :
    ∃ T, IsTransportPlan (divisionObserved table : Set (Token × Fin 96))
      (fun i => ‖a i‖ ^ 2) (fun j => ‖b j‖ ^ 2) T := by
  obtain ⟨N, group, hseen, hcol, hrow, hcolPair, hrowPair⟩ :=
    divisionSeed_observed_grouped_pairs hseed htable
  have hsum' : (∑ i : Fin 96, ‖a i.succ‖ ^ 2) = ∑ j, ‖b j‖ ^ 2 := by
    simpa only [Fin.sum_univ_succ (n := 96), ha₀, norm_zero,
      zero_pow (by decide : 2 ≠ 0), zero_add]
      using hsum
  obtain ⟨T, hT⟩ := divisionMask_transport_of_grouped_pairs N group group hcol hrow
    hcolPair hrowPair _ _ hmass ha hb hsum'
  let plan (i : Token) (j : Fin 96) : ℝ := Fin.cases 0 (fun k : Fin 96 => T k j) i
  refine ⟨plan, ?_, ?_, ?_, ?_⟩
  · intro i j
    refine Fin.cases (by simp only [plan, Fin.cases_zero, le_rfl]) (fun k => ?_) i
    simpa only [plan, Fin.cases_succ] using hT.1 k j
  · intro i j
    refine Fin.cases (fun _ => rfl) (fun k h => ?_) i
    exact hT.2.1 k j (fun hm => h (hseen j k hm))
  · intro i
    refine Fin.cases (by simp [plan, ha₀]) (fun k => ?_) i
    simpa only [plan, Fin.cases_succ] using hT.2.2.1 k
  · intro j
    simpa only [Fin.sum_univ_succ, plan, Fin.cases_zero, Fin.cases_succ, zero_add] using hT.2.2.2 j

/-- On a reachable continuation state, the fixed table is the one
returned by the original seed's split stream. -/
theorem divisionAdamWContinuation_split {seed : UInt32} {rate : ℕ → ℝ} {t : ℕ}
    {s : DivisionAdamWState} (hs : divisionAdamWContinuation rate t seed = some s) :
    Reference.splitOrder seed = some s.table := by
  let fullRate := divisionAdamWExtendedRate rate
  choose full hfull using fun k => scheduledRun_total fullRate k seed
  have hbase : divisionAdamWRun 2000 seed = some (full 2000) :=
    (scheduledRun_tail rate 0 seed).symm.trans (hfull 2000)
  have hstate : s = full (2000 + t) := Option.some.inj
    (hs.symm.trans ((scheduledRun_tail rate t seed).symm.trans (hfull (2000 + t))))
  have htable : (full (2000 + t)).table = (full 2000).table :=
    (scheduledRun_table hfull (2000 + t)).trans (scheduledRun_table hfull 2000).symm
  rw [hstate, htable]
  exact divisionAdamWRun_split hbase

/-- On either exact continuation, a weighted rank-one fit gives a
uniform excess bound over all completions of the actual observed values. -/
theorem division_nuclearGap_le_of_continuation_fit {seed : UInt32} (hseed : seed = 11 ∨ seed = 17)
    {rate : ℕ → ℝ} {t : ℕ} {s : DivisionAdamWState}
    (hs : divisionAdamWContinuation rate t seed = some s) (χ : MulChar (ZMod 97) ℂ)
    (a : Token → ℂ) (b : Fin 96 → ℂ) {mass : ℝ} (hmass : 0 ≤ mass) (ha₀ : a 0 = 0)
    (ha : ∀ i : Fin 96, 4 * mass / 5 ≤ ‖a i.succ‖ ^ 2 ∧ ‖a i.succ‖ ^ 2 ≤ 6 * mass / 5)
    (hb : ∀ j, 4 * mass / 5 ≤ ‖b j‖ ^ 2 ∧ ‖b j‖ ^ 2 ≤ 6 * mass / 5)
    (hsum : ∑ i, ‖a i‖ ^ 2 = ∑ j, ‖b j‖ ^ 2) :
    let Ω := divisionObserved s.table
    let X := divisionFeature χ s.weights
    let K := vecMulVec a b
    ∃ T, IsTransportPlan (Ω : Set (Token × Fin 96)) (fun i => ‖a i‖ ^ 2) (fun j => ‖b j‖ ^ 2) T ∧
      ∀ Y : Matrix Token (Fin 96) ℂ, (∀ cell ∈ Ω, Y cell.1 cell.2 = X cell.1 cell.2) →
        nuclearNorm X ≤ nuclearNorm Y +
          (√(96 * frobeniusSq (X - K)) + (nuclearNorm K - transportAlignment a b T X)) := by
  obtain ⟨T, hT⟩ := divisionSeed_transport_rankOne hseed (divisionAdamWContinuation_split hs)
    a b hmass ha₀ ha hb hsum
  refine ⟨T, hT, fun Y hY => ?_⟩
  have h := nuclearGap_le_of_transportAlignment hT (divisionFeature χ s.weights) Y hY
  have hR := division_nuclearNorm_le_sqrt_frobenius (divisionFeature χ s.weights - vecMulVec a b)
  linarith only [h, hR]

example {s : DivisionAdamWState} (h : divisionAdamWContinuation (fun _ => 1) 0 11 = some s) :
    Reference.splitOrder 11 = some s.table :=
  divisionAdamWContinuation_split h

example {table : Vector (Fin 9312) 9312} (htable : Reference.splitOrder 11 = some table) :
    ∃ (a : Token → ℂ) (T : Token → Fin 96 → ℝ),
      ‖a (Fin.succ (0 : Fin 96))‖ ^ 2 = 6 / 5 ∧
      ‖a (Fin.succ (Fin.succ (0 : Fin 95)))‖ ^ 2 = 4 / 5 ∧
      IsTransportPlan (divisionObserved table : Set (Token × Fin 96))
        (fun i => ‖a i‖ ^ 2) (fun _ => 1) T := by
  let α : Fin 96 → ℝ := Fin.cases (6 / 5) (fun j : Fin 95 => Fin.cases (4 / 5) (fun _ => 1) j)
  let a : Token → ℂ := Fin.cases 0 (fun i => (√(α i) : ℂ))
  let b : Fin 96 → ℂ := fun _ => 1
  have hα (i : Fin 96) : 4 / 5 ≤ α i ∧ α i ≤ 6 / 5 := by
    refine Fin.cases ?_ (fun j : Fin 95 => Fin.cases ?_ (fun _ => ?_) j) i <;>
      simp only [α, Fin.cases_zero, Fin.cases_succ] <;> norm_num
  have hsq (i : Fin 96) : ‖a i.succ‖ ^ 2 = α i := by
    have hp : 0 ≤ α i := (by norm_num : (0 : ℝ) ≤ 4 / 5).trans (hα i).1
    rw [show a i.succ = ((√(α i) : ℝ) : ℂ) by simp [a], Complex.norm_real,
      Real.norm_of_nonneg (Real.sqrt_nonneg _), Real.sq_sqrt hp]
  have hsum : (∑ i, ‖a i‖ ^ 2) = ∑ j, ‖b j‖ ^ 2 := by
    rw [Fin.sum_univ_succ]
    simp only [show a 0 = 0 from rfl, norm_zero, zero_pow (by decide : 2 ≠ 0),
      zero_add, hsq, b, norm_one, one_pow]
    rw [Fin.sum_univ_succ (n := 95), Fin.sum_univ_succ (n := 94)]
    simp only [α, Fin.cases_zero, Fin.cases_succ, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
    norm_num
  obtain ⟨T, hT⟩ := divisionSeed_transport_rankOne (Or.inl rfl) htable a b
    (mass := 1) (by norm_num) rfl
    (fun i => by rw [hsq]; norm_num; exact hα i)
    (fun _ => by norm_num [b]) hsum
  refine ⟨a, T, ?_, ?_, ?_⟩
  · simpa only [α, Fin.cases_zero] using hsq 0
  · simpa only [α, Fin.cases_succ, Fin.cases_zero] using hsq (Fin.succ (0 : Fin 95))
  · simpa only [b, norm_one, one_pow] using hT

end Transformer.Rotate90.CapriMicro
