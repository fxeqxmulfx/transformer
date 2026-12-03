module

public import Transformer.Rotate90.CapriMicro.DivisionAdamWNegation
public import Transformer.Rotate90.CapriMicro.DivisionCycleSteeringPath

/-!
# Reflected phase paths in the native division continuation

Source: `review/flat_spectrum.md`, *A positive rate in the opposite adaptive
direction*. A trial path may choose the sign used to display its weights.
Its genuine realization always follows the unreflected optimizer update.
The two unit budgets and both kinds of held-out checks agree for the
two possible signs of the endpoint.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Set
open scoped Topology

/-- A finite path allowing sign changes in the representation of its
weights between actual positive-rate phase steps. -/
inductive DivisionReflectedPhasePath (R : Set (Weights 8 16 4))
    (p : ℕ) (batch : ℕ → List (Fin 9312)) : Weights 8 16 4 → Weights 8 16 4 → Prop
  | refl (w : Weights 8 16 4) : DivisionReflectedPhasePath R p batch w w
  | step {start w : Weights 8 16 4} (path : DivisionReflectedPhasePath R p batch start w)
      (hw : w ∈ R) (phase : ℕ) {jump : ℝ} (hjump : 0 < jump) :
      DivisionReflectedPhasePath R p batch start (divisionFrozenPhaseStep w p batch phase jump)
  | reflect {start w : Weights 8 16 4} (path : DivisionReflectedPhasePath R p batch start w) :
      DivisionReflectedPhasePath R p batch start (-w)

theorem DivisionReflectedPhasePath.mono {R U : Set (Weights 8 16 4)} {p : ℕ}
    {batch : ℕ → List (Fin 9312)} {start w : Weights 8 16 4}
    (hpath : DivisionReflectedPhasePath R p batch start w) (hRU : R ⊆ U) :
    DivisionReflectedPhasePath U p batch start w := by
  induction hpath with
  | refl => exact .refl _
  | step _ hw phase hjump ih => exact .step ih (hRU hw) phase hjump
  | reflect _ ih => exact .reflect ih

/-- Keeping the physical sign at every step produces the either-sign
endpoint of the reflected description. -/
theorem divisionFrozenPhasePath_of_reflected {R : Set (Weights 8 16 4)}
    (hRneg : ∀ w ∈ R, -w ∈ R) {p : ℕ} {batch : ℕ → List (Fin 9312)}
    {start target : Weights 8 16 4}
    (hpath : DivisionReflectedPhasePath R p batch start target) :
    DivisionFrozenPhasePath R p batch start target ∨
      DivisionFrozenPhasePath R p batch start (-target) := by
  induction hpath with
  | refl => exact Or.inl (.refl _)
  | step _ hw phase hjump ih =>
    rcases ih with h | h
    · exact Or.inl (.step h hw phase hjump)
    · exact Or.inr (by
        simpa only [divisionFrozenPhaseStep_neg] using
          DivisionFrozenPhasePath.step h (hRneg _ hw) phase hjump)
  | reflect _ ih =>
    rcases ih with h | h
    · exact Or.inr (by simpa only [neg_neg] using h)
    · exact Or.inl h

/-- The opposite adaptive direction can be used as a step in the
reflected description through a genuine positive rate of 200. -/
theorem divisionReflectedPhasePath_step_opposite {R : Set (Weights 8 16 4)}
    {p : ℕ} {batch : ℕ → List (Fin 9312)} {start w : Weights 8 16 4}
    (hpath : DivisionReflectedPhasePath R p batch start w) (hw : w ∈ R) (phase : ℕ) :
    DivisionReflectedPhasePath R p batch start
      (w + (200 : ℝ) • (fun i => divisionFrozenCycleDirection w p batch i phase)) := by
  rw [← divisionFrozenPhaseStep_reflected_twoHundred]
  exact .reflect (.step hpath hw phase (by norm_num))

/-- A reflected path into an open sign-invariant target gives a limit
of the exact seeded optimizer inside that target. All updates retain
the starting rates, split, sampler, clock and buffers of the native run
through the anchor. -/
theorem divisionContinuation_limit_mem_of_reflected_phase_path {seed : UInt32}
    {oldRate : ℕ → ℝ} {old : ℕ → DivisionAdamWState}
    (hold : ∀ t, divisionAdamWContinuation oldRate t seed = some (old t))
    {anchor : ℕ} (hpositive : ∀ t < anchor, 0 < oldRate t)
    {p : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)}
    (hperiod : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (old t) t).2) =ᶠ[atTop] batch)
    {R : Set (Weights 8 16 4)} (hR : IsOpen R)
    (hgrad : ∀ w ∈ R, ∀ b : List (Fin 9312), ContinuousAt
      (fun v => divisionBatchGradient CapriMini.epsilon v b) w)
    {target : Weights 8 16 4} (hpath : DivisionReflectedPhasePath R p batch (old anchor).weights target)
    {S : Set (Weights 8 16 4)} (hS : IsOpen S) (hSneg : ∀ w ∈ S, -w ∈ S) (htarget : target ∈ S) :
    ∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (w : Weights 8 16 4),
      (∀ t < anchor, rate t = oldRate t) ∧ (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rate t seed = some (state t)) ∧
      Tendsto (fun t => (state t).weights) atTop (𝓝 w) ∧
      (∀ t, (state t).table = (old anchor).table) ∧ w ∈ S := by
  let U := R ∪ (fun v : Weights 8 16 4 => -v) ⁻¹' R
  have hU : IsOpen U := hR.union (hR.preimage continuous_neg)
  have hUneg (v : Weights 8 16 4) (hv : v ∈ U) : -v ∈ U := by
    rcases hv with hv | hv
    · right
      change -(-v) ∈ R
      rwa [neg_neg]
    · exact Or.inl hv
  have hUgrad (v : Weights 8 16 4) (hv : v ∈ U) (b : List (Fin 9312)) :
      ContinuousAt (fun a => divisionBatchGradient CapriMini.epsilon a b) v := by
    rcases hv with hv | hv
    · exact hgrad v hv b
    · exact (continuousAt_divisionBatchGradient_neg_iff CapriMini.epsilon v b).mp (hgrad (-v) hv b)
  obtain ⟨w, hw, hnative⟩ :
      ∃ w ∈ S, DivisionFrozenPhasePath U p batch (old anchor).weights w := by
    rcases divisionFrozenPhasePath_of_reflected hUneg (hpath.mono subset_union_left) with hn | hn
    · exact ⟨target, htarget, hn⟩
    · exact ⟨-target, hSneg target htarget, hn⟩
  exact divisionContinuation_limit_mem_of_frozen_phase_path hold hpositive hp hperiod hbatch
    hU hUgrad hnative hS hw

/-- A reflected move evaluated from the actual state at the anchor can
be followed by a positive vanishing tail in the same sign-invariant
target. The test uses the actual next batch and requires no warmup or
minibatch-gradient regularity. -/
theorem divisionContinuation_limit_mem_of_native_opposite
    {seed : UInt32} {oldRate : ℕ → ℝ} {anchor : ℕ} {s : DivisionAdamWState}
    (hold : divisionAdamWContinuation oldRate anchor seed = some s)
    (hpositive : ∀ t < anchor, 0 < oldRate t)
    {S : Set (Weights 8 16 4)} (hS : IsOpen S) (hneg : ∀ w ∈ S, -w ∈ S)
    {jump : ℝ} (hjump : 0 < jump)
    (htarget : (fun i => (jump / 100 - 1) * s.weights i + jump * divisionNativeDirection s anchor i) ∈ S) :
    ∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (w : Weights 8 16 4),
      (∀ t < anchor, rate t = oldRate t) ∧ rate anchor = jump ∧ (∀ t, 0 < rate t) ∧
      Tendsto rate atTop (𝓝 0) ∧ (∀ t, divisionAdamWContinuation rate t seed = some (state t)) ∧
      Tendsto (fun t => (state t).weights) atTop (𝓝 w) ∧ w ∈ S := by
  let jumpRate (t : ℕ) := if t < anchor then oldRate t else jump
  have hprefix : ∀ t < anchor, jumpRate t = oldRate t := fun _ ht => ite_eq_left ht
  have hrate : jumpRate anchor = jump := ite_eq_right (Nat.lt_irrefl _)
  choose p hp using fun t => divisionAdamWContinuation_total jumpRate t seed
  have hs : p anchor = s := Option.some.inj <| (hp anchor).symm.trans <|
    (divisionAdamWContinuation_eq_of_rates anchor hprefix seed).trans hold
  have hflip : -(p (anchor + 1)).weights ∈ S := by
    rw [divisionAdamWContinuation_neg_weights_succ hp, hrate, hs]
    exact htarget
  have hnext : (p (anchor + 1)).weights ∈ S := by
    simpa only [neg_neg] using hneg _ hflip
  have hpos (t : ℕ) : 0 < jumpRate t := by
    by_cases ht : t < anchor
    · simpa only [jumpRate, ite_eq_left ht] using hpositive t ht
    · simpa only [jumpRate, ite_eq_right ht] using hjump
  obtain ⟨rate, state, w, hagree, hrun, _, _, hpositive', hzero, hlim, hw⟩ :=
    division_adamW_limit_mem_of_reached_open hS (hp (anchor + 1)) (fun t _ => hpos t) hnext
  exact ⟨rate, state, w, fun t ht => (hagree t (ht.trans (Nat.lt_succ_self _))).trans (hprefix t ht),
    (hagree anchor (Nat.lt_succ_self _)).trans hrate, hpositive', hzero, hrun, hlim, hw⟩

theorem divisionFeature_neg (χ : MulChar (ZMod 97) ℂ) (w : Weights 8 16 4) :
    divisionFeature χ (-w) = divisionFeature χ w := by
  funext a b
  unfold divisionFeature
  rw [CapriNorm.logits_neg]

/-- The open target for the two strict spectral budgets has both signs. -/
theorem divisionStrictSpectralBounds_neg_iff (χ : MulChar (ZMod 97) ℂ)
    (observed : Finset (Token × Fin 96)) (w : Weights 8 16 4) :
    -w ∈ divisionStrictSpectralBounds observed χ ↔ w ∈ divisionStrictSpectralBounds observed χ := by
  simp only [divisionStrictSpectralBounds, Set.mem_ofPred_eq, divisionFeature_neg]

/-- The open target using the native held-out logit margin has both signs. -/
theorem divisionStrictBounds_neg_iff (χ : MulChar (ZMod 97) ℂ)
    (observed : Finset (Token × Fin 96)) (w : Weights 8 16 4) :
    -w ∈ divisionStrictBounds observed χ ↔ w ∈ divisionStrictBounds observed χ := by
  simp only [divisionStrictBounds, Set.mem_ofPred_eq, divisionFeature_neg,
    HasDivisionHeldoutMarginOn, CapriNorm.logits_neg]

/-- The signed phase-and-principal conditions, including the zero label,
also agree at the two signs of the packed weights. -/
theorem divisionAffineRecovery_neg_iff (χ : MulChar (ZMod 97) ℂ)
    (observed : Finset (Token × Fin 96)) (w : Weights 8 16 4) :
    HasDivisionAffineRecovery χ observed (-w) ↔ HasDivisionAffineRecovery χ observed w := by
  simp only [HasDivisionAffineRecovery, divisionFeature_neg]

example (w : Weights 8 16 4) (batch : ℕ → List (Fin 9312)) (phase : ℕ) :
    DivisionReflectedPhasePath univ 10 batch w
      (w + (200 : ℝ) • (fun i => divisionFrozenCycleDirection w 10 batch i phase)) :=
  divisionReflectedPhasePath_step_opposite (.refl w) (mem_univ _) phase

example (χ : MulChar (ZMod 97) ℂ) {s : DivisionAdamWState}
    (hold : divisionAdamWRun 2000 17 = some s)
    (h : (fun i => s.weights i + 200 * divisionNativeDirection s 0 i) ∈
      divisionStrictBounds (divisionObserved s.table) χ) :=
  divisionContinuation_limit_mem_of_native_opposite (oldRate := fun _ => 0) (anchor := 0)
    hold (fun t ht => (Nat.not_lt_zero t ht).elim)
    (isOpen_divisionStrictBounds (divisionObserved s.table) χ)
    (fun w hw => (divisionStrictBounds_neg_iff χ _ w).mpr hw)
    (jump := 200) (by norm_num) (by norm_num; exact h)

end Transformer.Rotate90.CapriMicro
