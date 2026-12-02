module

public import Transformer.Rotate90.CapriMicro.DivisionAdamWPrefixTangent

/-!
# A finite AdamW prefix can separate held-out logit ties

Source: `review/flat_spectrum.md`, *Minibatch AdamW on the same split*.
A linear combination of the frozen-weight directions gives the tangent
of a native positive-rate prefix. At a weakly correct checkpoint,
every held-out tie must acquire a positive directional gap. Strict
spectral bounds persist under the resulting small displacement.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Set
open scoped Topology

/-- The native correct-minus-competitor gap of a single division row. -/
noncomputable def divisionCorrectLogitGap (w : Weights 8 16 4) (cell : Token × Fin 96) (q : Token) : ℝ :=
  let b := divisionDenominator cell.2
  let y := division97Label cell.1 b
  CapriNorm.logits w cell.1 b y - CapriNorm.logits w cell.1 b q

/-- The right tangent of a correct-minus-competitor gap. -/
noncomputable def divisionCorrectLogitGapTangent (w dw : Weights 8 16 4)
    (cell : Token × Fin 96) (q : Token) : ℝ :=
  let b := divisionDenominator cell.2
  let y := division97Label cell.1 b
  CapriNorm.logitRightTangent w dw cell.1 b y - CapriNorm.logitRightTangent w dw cell.1 b q

/-- A scalar inequality becomes strict on the right if its slope points
into the positive side whenever its starting value is zero. -/
theorem eventually_pos_of_right_tangent {f : ℝ → ℝ} {d : ℝ}
    (hd : HasDerivWithinAt f d (Ioi 0) 0) (hb : 0 ≤ f 0) (htie : f 0 = 0 → 0 < d) :
    ∀ᶠ t in 𝓝[>] (0 : ℝ), 0 < f t := by
  by_cases hz : f 0 = 0
  · have he := (hasDerivWithinAt_iff_tendsto_slope' (lt_irrefl _) |>.mp hd).eventually_const_lt (htie hz)
    filter_upwards [he, self_mem_nhdsWithin] with t hs ht
    have ht' : 0 < t := ht
    rw [slope_def_field, hz, sub_zero, sub_zero] at hs
    have hm := mul_pos hs ht'
    rwa [div_mul_cancel₀ _ ht'.ne'] at hm
  · exact hd.continuousWithinAt.tendsto.eventually_const_lt (lt_of_le_of_ne hb (Ne.symm hz))

example : ∀ᶠ t in 𝓝[>] (0 : ℝ), 0 < t :=
  eventually_pos_of_right_tangent (f := fun t => t) ((hasDerivAt_id 0).hasDerivWithinAt)
    le_rfl (fun _ => zero_lt_one)

/-- Finitely many strictly positive gaps have a common positive margin. -/
theorem division_heldoutMargin_of_pos_gaps (observed : Finset (Token × Fin 96)) (w : Weights 8 16 4)
    (h : ∀ cell ∉ observed, ∀ q : Token, q ≠ division97Label cell.1 (divisionDenominator cell.2) →
      0 < divisionCorrectLogitGap w cell q) :
    ∃ margin > 0, HasDivisionHeldoutMarginOn observed w margin := by
  let Valid := {cell : (Token × Fin 96) × Token //
    cell.1 ∉ observed ∧ cell.2 ≠ division97Label cell.1.1 (divisionDenominator cell.1.2)}
  let gap (cell : Valid) := divisionCorrectLogitGap w cell.1.1 cell.1.2
  have he : ∀ᶠ m in 𝓝[>] (0 : ℝ), ∀ cell : Valid, m < gap cell :=
    eventually_all.mpr fun cell => nhdsWithin_le_nhds
      (Iio_mem_nhds (h cell.1.1 cell.2.1 cell.1.2 cell.2.2))
  let _ : (𝓝[>] (0 : ℝ)).NeBot := nhdsWithin_Ioi_neBot le_rfl
  have ht : ∀ᶠ m in 𝓝[>] (0 : ℝ), 0 < m := self_mem_nhdsWithin
  obtain ⟨margin, hm, hgap⟩ := (ht.and he).exists
  refine ⟨margin, hm, ?_⟩
  intro cell hc
  dsimp only
  intro q hq
  exact (hgap ⟨(cell, q), hc, hq⟩).le

/-- With nonnegative starting gaps, a strictly positive right tangent
at every tied comparison gives a uniform positive margin for all
sufficiently small positive displacements along the weight curve. -/
theorem eventually_division_margin_of_right_tangents (observed : Finset (Token × Fin 96))
    {weights : ℝ → Weights 8 16 4} {velocity : Weights 8 16 4}
    (hw : ∀ i, HasDerivWithinAt (fun t => weights t i) (velocity i) (Ioi 0) 0)
    (hweak : HasDivisionHeldoutMarginOn observed (weights 0) 0)
    (hties : ∀ cell ∉ observed, ∀ q : Token, q ≠ division97Label cell.1 (divisionDenominator cell.2) →
      divisionCorrectLogitGap (weights 0) cell q = 0 →
      0 < divisionCorrectLogitGapTangent (weights 0) velocity cell q) :
    ∀ᶠ t in 𝓝[>] (0 : ℝ), ∃ margin > 0, HasDivisionHeldoutMarginOn observed (weights t) margin := by
  have he : ∀ᶠ t in 𝓝[>] (0 : ℝ), ∀ cell : Token × Fin 96, cell ∉ observed →
      ∀ q : Token, q ≠ division97Label cell.1 (divisionDenominator cell.2) →
        0 < divisionCorrectLogitGap (weights t) cell q := by
    apply eventually_all.mpr
    intro cell
    by_cases hc : cell ∉ observed
    · have hq : ∀ᶠ t in 𝓝[>] (0 : ℝ), ∀ q : Token,
          q ≠ division97Label cell.1 (divisionDenominator cell.2) →
            0 < divisionCorrectLogitGap (weights t) cell q := by
        apply eventually_all.mpr
        intro q
        let b := divisionDenominator cell.2
        let y := division97Label cell.1 b
        by_cases hq : q ≠ y
        · have hd : HasDerivWithinAt (fun t => divisionCorrectLogitGap (weights t) cell q)
              (divisionCorrectLogitGapTangent (weights 0) velocity cell q) (Ioi 0) 0 :=
            (CapriNorm.hasDerivWithinAt_logits_right hw cell.1 b y).sub
              (CapriNorm.hasDerivWithinAt_logits_right hw cell.1 b q)
          exact (eventually_pos_of_right_tangent hd (hweak cell hc q hq) (hties cell hc q hq)).mono
            (fun _ h _ => h)
        · exact Eventually.of_forall fun _ h => (hq h).elim
      exact hq.mono fun _ h _ => h
    · exact Eventually.of_forall fun _ h => (hc h).elim
  exact he.mono fun t ht => division_heldoutMargin_of_pos_gaps observed (weights t) ht

/-- Resolve held-out ties using several native AdamW directions and
preserve both strict spectral budgets. The first optimizer batch needs
no preactivation condition. The final forward tangent includes ties. -/
theorem division_adamW_limit_of_prefix_ties (χ : MulChar (ZMod 97) ℂ)
    (hχ : Function.Injective χ) (hfive : χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I))
    (coeff : ℕ → ℝ) (n : ℕ) (hc : ∀ k < n, 0 ≤ coeff k)
    (hgate : ∀ k < n, 0 < k → divisionBatchNonzeroPreactivations
      (divisionAdamWFrozenState 0).weights (divisionAdamWFrozenSample k).2)
    (hspec : (divisionAdamWFrozenState 0).weights ∈
      divisionStrictSpectralBounds (divisionObserved (divisionAdamWFrozenState 0).table) χ)
    (hweak : HasDivisionHeldoutMarginOn (divisionObserved (divisionAdamWFrozenState 0).table)
      (divisionAdamWFrozenState 0).weights 0)
    (hties : ∀ cell ∉ divisionObserved (divisionAdamWFrozenState 0).table,
      ∀ q : Token, q ≠ division97Label cell.1 (divisionDenominator cell.2) →
        divisionCorrectLogitGap (divisionAdamWFrozenState 0).weights cell q = 0 →
        0 < divisionCorrectLogitGapTangent (divisionAdamWFrozenState 0).weights
          (divisionAdamWPrefixVelocity coeff n) cell q) :
    ∃ scale > 0, ∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (w : Weights 8 16 4),
      (∀ k < n, rate k = divisionAdamWPrefixRate coeff scale k) ∧
      (∀ k, 0 < rate k) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ k, divisionAdamWContinuation rate k = some (state k)) ∧
      Tendsto (fun k => (state k).weights) atTop (𝓝 w) ∧
      Function.Injective χ ∧ χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I) ∧
      w ∈ divisionStrictBounds (divisionObserved (state 0).table) χ := by
  let observed := divisionObserved (divisionAdamWFrozenState 0).table
  obtain ⟨path, hpath, hzero, hpos, hd⟩ := divisionAdamW_exists_positive_prefix_tangent coeff n hc
    (fun k hk hk₀ => continuousAt_divisionBatchGradient _ (hgate k hk hk₀))
  have hw : ContinuousAt (fun x => (path x n).weights) 0 :=
    continuousAt_pi.mpr fun i => (hd i).continuousAt
  have hspec₀ : (path 0 n).weights ∈ divisionStrictSpectralBounds observed χ := by
    rw [hzero]
    exact hspec
  have hs : ∀ᶠ x in 𝓝[>] (0 : ℝ), (path x n).weights ∈ divisionStrictSpectralBounds observed χ :=
    hw.continuousWithinAt.eventually_mem
      ((isOpen_divisionStrictSpectralBounds observed χ).mem_nhds hspec₀)
  have hm := eventually_division_margin_of_right_tangents observed
    (weights := fun x => (path x n).weights) (fun i => (hd i).hasDerivWithinAt)
    (by simpa only [hzero] using hweak) (by simpa only [hzero] using hties)
  have he : ∀ᶠ x in 𝓝[>] (0 : ℝ), 0 < x ∧ (path x n).weights ∈ divisionStrictBounds observed χ := by
    filter_upwards [self_mem_nhdsWithin, hs, hm] with x hx hspec' hmargin
    exact ⟨hx, hspec'.1, hspec'.2, hmargin⟩
  let _ : (𝓝[>] (0 : ℝ)).NeBot := nhdsWithin_Ioi_neBot le_rfl
  obtain ⟨scale, hscale, hmem⟩ := he.exists
  obtain ⟨rate, state, w, hrate, hrun, _, _, hp, hlim, hweights, hstrict⟩ :=
    division_adamW_limit_mem_of_reached_open (isOpen_divisionStrictBounds observed χ)
      (hpath scale n) (hpos scale hscale) hmem
  have hstate₀ : state 0 = divisionAdamWFrozenState 0 :=
    Option.some.inj ((hrun 0).symm.trans (divisionAdamWFrozenState_spec 0))
  have hstartTable : (state 0).table = (divisionAdamWFrozenState 0).table :=
    congrArg DivisionAdamWState.table hstate₀
  exact ⟨scale, hscale, rate, state, w, hrate, hp, hlim, hrun, hweights,
    hχ, hfive, hstartTable ▸ hstrict⟩

example (w : Weights 8 16 4) :
    ∃ margin > 0, HasDivisionHeldoutMarginOn Finset.univ w margin := by
  apply division_heldoutMargin_of_pos_gaps
  intro cell hc
  exact (hc (by simp only [Finset.mem_univ])).elim

end Transformer.Rotate90.CapriMicro
