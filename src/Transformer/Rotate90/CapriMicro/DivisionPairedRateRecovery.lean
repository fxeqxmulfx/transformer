module

public import Transformer.Rotate90.CapriMicro.DivisionPairedRates
public import Transformer.Rotate90.CapriMicro.ZeroEpsilonRowBounds
public import Transformer.Rotate90.CapriMicro.DivisionAffineContinuation

/-!
# Paired native rates for the division limit certificate

Source: `review/flat_spectrum.md`, *A large rate followed by near-cancellation
of decay*. Regularity on the second scheduled batch alone makes its gradient
vanish in the large-rate limit. A point of the resulting affine line in the
strict recovery region gives a native convergent continuation.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Asymptotics Set
open scoped Topology

private theorem boundedNear_sum_map {α ι : Type*} [TopologicalSpace α] {p : α}
    {f : ι → α → ℝ} (l : List ι) (hf : ∀ j ∈ l, f j =O[𝓝 p] (fun _ => (1 : ℝ))) :
    (fun t => (l.map fun j => f j t).sum) =O[𝓝 p] (fun _ => (1 : ℝ)) := by
  induction l with
  | nil => exact isBigO_const_one ℝ 0 _
  | cons j l ih =>
    exact (hf j (List.mem_cons_self ..)).add (ih fun j hj => hf j (List.mem_cons_of_mem _ hj))

/-- Regularity at the realized batch rows suffices for local boundedness
of the minibatch gradient in the weights and RMS epsilon together. -/
theorem boundedNear_zeroEpsilonBatchGradient {α : Type*} [TopologicalSpace α]
    {p : α} {eps : α → ℝ} {v : α → Weights 8 16 4}
    (heps : ContinuousAt eps p) (hzero : eps p = 0) (hv : ContinuousAt v p)
    (batch : List (Fin 9312))
    (hreg : ∀ slot ∈ batch, let (a, b) := Reference.operands slot
      ZeroEpsilonRegular (v p) a b) (i : Coordinate 8 16 4) :
    (fun x => divisionBatchGradient (eps x) (v x) batch i) =O[𝓝 p] (fun _ => (1 : ℝ)) := by
  let g (slot : Fin 9312) (δ : α) :=
    let (a, b) := Reference.operands slot
    CapriNorm.WithEpsilon.rowGradient (eps δ) (v δ) a b (division97Label a b) i
  have hg (slot : Fin 9312) (hslot : slot ∈ batch) :
      g slot =O[𝓝 p] (fun _ => (1 : ℝ)) := by
    rcases hrow : Reference.operands slot with ⟨a, b⟩
    have hr : ZeroEpsilonRegular (v p) a b := by
      simpa only [hrow] using hreg slot hslot
    simp only [g, hrow]
    exact boundedNear_zeroEpsilonRowGradient (eps := eps) (w := v)
      heps hzero hv a b (division97Label a b) hr i
  simp only [divisionBatchGradient, div_eq_mul_inv]
  exact boundedNear_mul (boundedNear_sum_map batch hg) (isBigO_const_one ℝ _ _)

/-- On the reciprocal-rate path the RMS epsilon tends to zero. Only
the scheduled rows of this batch enter the regularity condition. -/
theorem divisionBatchGradient_bounded_of_zeroEpsilonRegular (w d : Weights 8 16 4)
    (batch : List (Fin 9312))
    (hreg : ∀ slot ∈ batch, let (a, b) := Reference.operands slot
      ZeroEpsilonRegular (divisionReciprocalRateWeights w d 0) a b)
    (i : Coordinate 8 16 4) :
    ∃ C : ℝ, ∀ᶠ δ in 𝓝[>] (0 : ℝ),
      |divisionBatchGradient (CapriMini.epsilon * δ ^ 2) (divisionReciprocalRateWeights w d δ) batch i| ≤ C := by
  let eps (δ : ℝ) := CapriMini.epsilon * δ ^ 2
  let v := divisionReciprocalRateWeights w d
  have heps : Continuous eps := continuous_const.mul (continuous_id.pow 2)
  have hw : Continuous v := continuous_pi fun j => continuous_const.sub (continuous_id.mul_const (w j))
  have hb := boundedNear_zeroEpsilonBatchGradient (eps := eps) (v := v) heps.continuousAt
    (by simp [eps]) hw.continuousAt batch hreg i
  obtain ⟨C, h⟩ := isBigO_iff.mp (hb.mono nhdsWithin_le_nhds)
  exact ⟨C, by simpa only [v, eps, Real.norm_eq_abs, norm_one, mul_one] using h⟩

/-- A point of the affine line that satisfies the strict spectral and signed
recovery conditions yields both budgets and a uniform held-out native margin
at one limit. The two rates operate on the supplied seed's own state. -/
theorem division_adamW_limit_of_paired_rate_checkpoint {seed : UInt32} {s u : DivisionAdamWState}
    (hs : divisionAdamWRun 2000 seed = some s) (hu : divisionAdamWStepWithRate 1 2000 s = some u)
    (χ : MulChar (ZMod 97) ℂ) (κ : ℝ)
    (hreg : ∀ slot ∈ (divisionContinuationSample u 1).2, let (a, b) := Reference.operands slot
      ZeroEpsilonRegular (divisionReciprocalRateWeights s.weights (divisionNativeDirection s 0) 0) a b)
    (hcert : let observed := divisionObserved s.table
      let point i := κ * divisionReciprocalRateWeights s.weights (divisionNativeDirection s 0) 0 i -
        100 * divisionZeroGradientDirection u i
      point ∈ divisionStrictSpectralBounds observed χ ∧ HasDivisionAffineRecovery χ observed point) :
    ∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (w : Weights 8 16 4),
      (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rate t seed = some (state t)) ∧
      Tendsto (fun t => (state t).weights) atTop (𝓝 w) ∧
      let observed := divisionObserved (state 0).table
      w ∈ divisionStrictSpectralBounds observed χ ∧ HasDivisionAffineRecovery χ observed w ∧
      ∃ margin > 0, HasDivisionHeldoutMarginOn observed w margin := by
  let observed := divisionObserved s.table
  let S := divisionStrictSpectralBounds observed χ ∩ {w | HasDivisionAffineRecovery χ observed w}
  have hS : IsOpen S :=
    (isOpen_divisionStrictSpectralBounds observed χ).inter (isOpen_divisionAffineRecovery χ observed)
  have hbounded :=
    divisionBatchGradient_bounded_of_zeroEpsilonRegular s.weights (divisionNativeDirection s 0)
      (divisionContinuationSample u 1).2 hreg
  obtain ⟨_, rate, state, w, _, _, _, _, hpos, hzero, hpath, hlim, hmem⟩ :=
    divisionContinuation_limit_mem_of_paired_rates (oldRate := fun _ => 0) (anchor := 0) hs hu
      (fun _ ht => (Nat.not_lt_zero _ ht).elim) κ hbounded hS hcert
  have hstate : state 0 = s := Option.some.inj ((hpath 0).symm.trans hs)
  have hrec : HasDivisionAffineRecovery χ observed w := hmem.2
  exact ⟨rate, state, w, hpos, hzero, hpath, hlim, by
    rw [hstate]
    exact ⟨hmem.1, hrec, division_heldoutMargin_of_affine_recovery χ observed w hrec⟩⟩

example (w d : Weights 8 16 4) (i : Coordinate 8 16 4) :=
  divisionBatchGradient_bounded_of_zeroEpsilonRegular w d [] (by simp) i

end Transformer.Rotate90.CapriMicro
