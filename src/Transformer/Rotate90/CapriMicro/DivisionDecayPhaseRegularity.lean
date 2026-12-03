module

public import Transformer.Rotate90.CapriMicro.DivisionDecayPhaseSteering
public import Transformer.Rotate90.CapriMicro.ZeroEpsilonRowAdjoint

/-!
# Forward regularity for the large-weight windows

Source: `review/flat_spectrum.md`, *Forward regularity for the large-weight windows*.
One regular zero-epsilon forward pass with strict gates on every row
supplies the gradient continuity needed in the decay-window argument.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Set Landscape.Neural
open scoped Topology

/-- The full native batch has nonzero ReLU preactivations on an open set. -/
theorem isOpen_divisionNativeNonzeroGates :
    IsOpen {w : Weights 8 16 4 | divisionBatchNonzeroPreactivations w (List.finRange 9312)} := by
  apply isOpen_iff_mem_nhds.mpr
  intro w hw
  have hnear : ∀ᶠ v in 𝓝 w, ∀ slot : Fin 9312, let (a, b) := Reference.operands slot
      ∀ j i, CapriNorm.reluPreactivation v a b j i ≠ 0 := by
    apply eventually_all.mpr
    intro slot
    apply eventually_all.mpr
    intro j
    apply eventually_all.mpr
    intro i
    exact (CapriNorm.continuous_reluPreactivation _ _ j i).continuousAt.tendsto.eventually_ne
      (hw slot (List.mem_finRange slot) j i)
  exact hnear.mono fun _ h slot _ => h slot

/-- With regular zero-epsilon rows and strict realized gates on a batch,
the actual batch gradient is continuous in RMS epsilon and weights. -/
theorem continuousAt_divisionBatchGradient_zeroEpsilon {w : Weights 8 16 4} (batch : List (Fin 9312))
    (hreg : ∀ slot ∈ batch, let (a, b) := Reference.operands slot
      ZeroEpsilonRegular w a b ∧ ZeroEpsilonRowNonzeroGates w a b)
    (i : Coordinate 8 16 4) :
    ContinuousAt (fun z : ℝ × Weights 8 16 4 => divisionBatchGradient z.1 z.2 batch i) (0, w) := by
  let g (slot : Fin 9312) (z : ℝ × Weights 8 16 4) : ℝ :=
    let row := Reference.operands slot
    CapriNorm.WithEpsilon.rowGradient z.1 z.2 row.1 row.2 (division97Label row.1 row.2) i
  have hg (slot : Fin 9312) (hs : slot ∈ batch) : ContinuousAt (g slot) (0, w) := by
    let row := Reference.operands slot
    have hr : ZeroEpsilonRegular w row.1 row.2 ∧ ZeroEpsilonRowNonzeroGates w row.1 row.2 := hreg slot hs
    have h := continuousAt_zeroEpsilonRowGradient (p := ((0 : ℝ), w))
      continuous_fst.continuousAt rfl continuous_snd.continuousAt row.1 row.2
      (division97Label row.1 row.2) hr.1 hr.2
    exact continuousAt_pi.mp h i
  have hsum : ContinuousAt (fun z => (batch.map fun slot => g slot z).sum) (0, w) := by
    clear hreg
    induction batch with
    | nil => exact continuousAt_const
    | cons slot rest ih =>
      exact (hg slot (List.mem_cons_self ..)).add (ih fun s hs => hg s (List.mem_cons_of_mem _ hs))
  exact hsum.div_const _

/-- Under the same forward conditions, every sufficiently large rescaling
along a convergent normalized path has strict native gates. -/
theorem eventually_divisionNativeNonzeroGates_of_normalized {T : Type*} {l : Filter T}
    {c : T → ℝ} (hc : Tendsto c l (𝓝 0)) (hc' : ∀ᶠ t in l, 0 < c t)
    {weight : T → Weights 8 16 4} {w : Weights 8 16 4} (hw : Tendsto weight l (𝓝 w))
    (hreg : ∀ slot : Fin 9312, let (a, b) := Reference.operands slot
      ZeroEpsilonRegular w a b ∧ ZeroEpsilonRowNonzeroGates w a b) :
    ∀ᶠ t in l, divisionBatchNonzeroPreactivations ((c t)⁻¹ • weight t) (List.finRange 9312) := by
  have heps : Tendsto (fun t => CapriMini.epsilon * c t ^ 2) l (𝓝 0) := by
    simpa only [zero_pow (by decide : (2 : ℕ) ≠ 0), mul_zero] using (hc.pow 2).const_mul CapriMini.epsilon
  have hnear : ∀ᶠ t in l, ∀ slot : Fin 9312, let (a, b) := Reference.operands slot
      ∀ j i, dense (CapriNorm.layer (weight t) j).up
        (CapriNorm.WithEpsilon.layerInput (CapriMini.epsilon * c t ^ 2) (weight t) a b j) i ≠ 0 := by
    apply eventually_all.mpr
    intro slot
    apply eventually_all.mpr
    intro j
    apply eventually_all.mpr
    intro i
    let row := Reference.operands slot
    have hr : ZeroEpsilonRegular w row.1 row.2 ∧ ZeroEpsilonRowNonzeroGates w row.1 row.2 := hreg slot
    exact (heps.prodMk_nhds hw).eventually (eventually_nonzero_preactivation_zeroEpsilon
      continuous_fst.continuousAt rfl continuous_snd.continuousAt row.1 row.2 hr.1 hr.2 j i)
  filter_upwards [hc', hnear] with t hpos ht
  intro slot _
  change ∀ j i, CapriNorm.reluPreactivation ((c t)⁻¹ • weight t)
    (Reference.operands slot).1 (Reference.operands slot).2 j i ≠ 0
  intro j i
  rw [native_reluPreactivation_uniformScale (inv_pos.mpr hpos), inv_pow, div_inv_eq_mul]
  exact mul_ne_zero (inv_ne_zero hpos.ne') (ht slot j i)

/-- Strict forward regularity at the single normalized base point supplies
all gradient continuity for the factor-two native phase comparison. -/
theorem divisionReached_line_decreases_score_of_regular_decay_window {seed : UInt32}
    {prefixRate referenceRate : ℕ → ℝ} {anchor : ℕ} {reference : ℕ → DivisionAdamWState}
    (href : ∀ t, divisionAdamWContinuation referenceRate t seed = some (reference t))
    {p : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)} (hperiod : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (reference t) t).2) =ᶠ[atTop] batch)
    {w : Weights 8 16 4} (hline : ∀ c : ℝ, c • w ∈ closure (divisionReachedWeights seed prefixRate anchor))
    (first second : ℕ)
    (hreg : ∀ slot : Fin 9312, let (a, b) := Reference.operands slot
      ZeroEpsilonRegular w a b ∧ ZeroEpsilonRowNonzeroGates w a b)
    {score : Weights 8 16 4 → ℝ} {D : Weights 8 16 4 →L[ℝ] ℝ}
    (hscore : HasFDerivAt score D w)
    (hdown : 2 * D (divisionZeroEpsilonPhaseMoment w p batch second) <
      D (divisionZeroEpsilonPhaseMoment w p batch first)) :
    ∃ z : Weights 8 16 4, score z < score w ∧
      ∀ c : ℝ, c • z ∈ closure (divisionReachedWeights seed prefixRate anchor) := by
  let R := {v : Weights 8 16 4 | divisionBatchNonzeroPreactivations v (List.finRange 9312)}
  have hgrad (v : Weights 8 16 4) (hv : v ∈ R) (b : List (Fin 9312)) :
      ContinuousAt (fun u => divisionBatchGradient CapriMini.epsilon u b) v :=
    continuousAt_divisionBatchGradient b (fun slot _ => hv slot (List.mem_finRange slot))
  have hzero (t i) := continuousAt_divisionBatchGradient_zeroEpsilon (batch t) (fun slot _ => hreg slot) i
  have hregular (a : ℝ) (ha : a ∈ Ioo (0 : ℝ) 1) (n : ℕ) : ∀ᶠ δ : ℝ in 𝓝[>] (0 : ℝ),
      ∀ k ≤ n, divisionDecayPhaseWindow w p batch first a δ k ∈ R := by
    have hδ : Tendsto (fun δ : ℝ => δ) (𝓝[>] (0 : ℝ)) (𝓝 0) := continuous_id.continuousAt.continuousWithinAt
    have hpos : ∀ᶠ δ : ℝ in 𝓝[>] (0 : ℝ), 0 < δ := self_mem_nhdsWithin
    have hfinite : ∀ᶠ δ : ℝ in 𝓝[>] (0 : ℝ), ∀ k ∈ Finset.range (n + 1),
        divisionDecayPhaseWindow w p batch first a δ k ∈ R := by
      apply (eventually_all_finset _).mpr
      intro k _
      have hc : Tendsto (fun δ : ℝ => δ / a ^ k) (𝓝[>] (0 : ℝ)) (𝓝 0) := by
        simpa only [zero_div] using hδ.div_const (a ^ k)
      have hc' := hpos.mono fun _ h => div_pos h (pow_pos ha.1 k)
      have hwindow := tendsto_divisionDecayPhaseWindow_normalized w p batch first ha.1 hzero k
      have hnear := eventually_divisionNativeNonzeroGates_of_normalized hc hc' hwindow hreg
      filter_upwards [hc', hnear] with δ hδ' h
      rw [smul_smul, inv_mul_cancel₀ hδ'.ne', one_smul] at h
      exact h
    exact hfinite.mono fun _ h k hk => h k (Finset.mem_range_succ_iff.mpr hk)
  exact divisionReached_line_decreases_score_of_decay_window href hp hperiod hbatch isOpen_divisionNativeNonzeroGates
    hgrad hline first second hregular (fun slot => (hreg slot).1) hzero hscore hdown

/-- Every scale of the restored direction is in the same native reached
closure when the input curves are reached lines and the restored
direction tends to the regular base. -/
theorem eventually_divisionReached_line_of_decay_window {T : Type*} {l : Filter T}
    {seed : UInt32} {prefixRate referenceRate : ℕ → ℝ} {anchor : ℕ} {reference : ℕ → DivisionAdamWState}
    (href : ∀ t, divisionAdamWContinuation referenceRate t seed = some (reference t))
    {p : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)} (hperiod : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (reference t) t).2) =ᶠ[atTop] batch)
    {u : T → Weights 8 16 4} {w : Weights 8 16 4} (hu : Tendsto u l (𝓝 w))
    (hline : ∀ᶠ t in l, ∀ c : ℝ, c • u t ∈ closure (divisionReachedWeights seed prefixRate anchor))
    (hreg : ∀ slot : Fin 9312, let (x, y) := Reference.operands slot
      ZeroEpsilonRegular w x y ∧ ZeroEpsilonRowNonzeroGates w x y)
    {δ : T → ℝ} (hδ : Tendsto δ l (𝓝 0)) (hpos : ∀ᶠ t in l, 0 < δ t)
    (first second : ℕ) {a : ℝ} (ha : a ∈ Ioo (0 : ℝ) 1) (n : ℕ)
    (hout : Tendsto (fun t => divisionRescaledPhaseWindow (u t) p batch first second a (δ t) n) l (𝓝 w)) :
    ∀ᶠ t in l, ∀ c : ℝ, c • divisionRescaledPhaseWindow (u t) p batch first second a (δ t) n ∈
      closure (divisionReachedWeights seed prefixRate anchor) := by
  let R := {v : Weights 8 16 4 | divisionBatchNonzeroPreactivations v (List.finRange 9312)}
  let win (t : T) := divisionDecayPhaseWindow (u t) p batch first a (δ t)
  have hgrad (v : Weights 8 16 4) (hv : v ∈ R) (b : List (Fin 9312)) :
      ContinuousAt (fun x => divisionBatchGradient CapriMini.epsilon x b) v :=
    continuousAt_divisionBatchGradient b (fun slot _ => hv slot (List.mem_finRange slot))
  have hzero (t i) := continuousAt_divisionBatchGradient_zeroEpsilon (batch t) (fun slot _ => hreg slot) i
  have hregular : ∀ᶠ t in l, ∀ k ∈ Finset.range (n + 1), win t k ∈ R := by
    apply (eventually_all_finset _).mpr
    intro k _
    have hc : Tendsto (fun t => δ t / a ^ k) l (𝓝 0) := by
      simpa only [zero_div] using hδ.div_const (a ^ k)
    have hc' := hpos.mono fun _ ht => div_pos ht (pow_pos ha.1 k)
    have hnorm := tendsto_divisionDecayPhaseWindow_normalized_of_base hu hδ hpos p batch first ha.1 hzero k
    filter_upwards [hc', eventually_divisionNativeNonzeroGates_of_normalized hc hc' hnorm hreg] with t ht h
    rw [smul_smul, inv_mul_cancel₀ ht.ne', one_smul] at h
    exact h
  have hend := hout.eventually_mem (isOpen_divisionRegularDirection.mem_nhds fun slot => (hreg slot).1)
  filter_upwards [hline, hpos, hregular, hend] with t hlinet ht hregular hregt
  have hready (k : ℕ) (hk : k ≤ n) : win t k ∈ closure (divisionReachedWeights seed prefixRate anchor) := by
    induction k with
    | zero => exact hlinet (δ t)⁻¹
    | succ k ih =>
      have hk' : k ≤ n := Nat.le_of_succ_le hk
      exact closure_divisionReachedWeights_frozen_step href hp hperiod hbatch isOpen_divisionNativeNonzeroGates
        hgrad (hregular k (Finset.mem_range_succ_iff.mpr hk')) (ih hk') first (by have := ha.2; positivity)
  let scale := 100 * (δ t / a ^ n)
  have hscale : 0 < scale := by dsimp [scale]; have := ha.1; positivity
  have hd :
      scale⁻¹ • divisionRescaledPhaseWindow (u t) p batch first second a (δ t) n =
        win t n - divisionFrozenPhaseStep (win t n) p batch second 1 := by
    rw [divisionRescaledPhaseWindow]
    change scale⁻¹ • (scale • _) = _
    rw [smul_smul, inv_mul_cancel₀ hscale.ne', one_smul]
  have hregdir (slot : Fin 9312) := hd ▸ zeroEpsilonRegular_smul (inv_pos.mpr hscale) (hregt slot)
  intro c
  change c • (scale • _) ∈ _
  rw [smul_smul]
  exact closure_divisionReachedWeights_smul_frozen_direction href hp hperiod hbatch
    isOpen_divisionNativeNonzeroGates hgrad (hregular n (Finset.mem_range_succ_iff.mpr le_rfl))
    (hready n le_rfl) second (c * scale) hregdir

example (w : Weights 8 16 4) (i : Coordinate 8 16 4) :
    ContinuousAt (fun z : ℝ × Weights 8 16 4 => divisionBatchGradient z.1 z.2 [] i) (0, w) :=
  continuousAt_divisionBatchGradient_zeroEpsilon [] (fun _ h => (List.not_mem_nil h).elim) i

end Transformer.Rotate90.CapriMicro
