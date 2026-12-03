module

public import Transformer.Grokking.AdamW.PhaseHullSteering
public import Transformer.Rotate90.CapriMicro.DivisionCycleSteeringPath
public import Transformer.Rotate90.CapriMicro.DivisionCycleFiniteHistory

/-!
# A connected phase-velocity criterion for Capri Micro

Source: `review/flat_spectrum.md`, *Reaching a region by selected AdamW phases*.
Convex hulls of approximate native velocities suffice to reach a target
along a connected set of weights with continuous minibatch gradients.
The comparison runs in Euclidean norm on the original packed weights.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Set Grokking.AdamW
open scoped Topology

/-- The native AdamW velocity including weight decay, with the retained
moments at their frozen periodic values. -/
noncomputable def divisionFrozenPhaseVelocity (w : Weights 8 16 4) (p : ℕ)
    (batch : ℕ → List (Fin 9312)) (r : Fin p) : Weights 8 16 4 :=
  fun i => -(w i / 100) - divisionFrozenCycleDirection w p batch i r

/-- The frozen step is linear in its own learning rate at fixed weights. -/
theorem divisionFrozenPhaseStep_eq_add_velocity (w : Weights 8 16 4) (p : ℕ)
    (batch : ℕ → List (Fin 9312)) (r : Fin p) (η : ℝ) :
    divisionFrozenPhaseStep w p batch r η = w + η • divisionFrozenPhaseVelocity w p batch r := by
  funext i
  change (1 - η / 100) * w i - η * divisionFrozenCycleDirection w p batch i r =
    w i + η * (-(w i / 100) - divisionFrozenCycleDirection w p batch i r)
  ring

/-- The frozen velocity is continuous wherever the scheduled gradients are continuous. -/
theorem continuousAt_divisionFrozenPhaseVelocity (w : Weights 8 16 4) (p : ℕ)
    (batch : ℕ → List (Fin 9312)) (r : Fin p)
    (hgrad : ∀ t, ContinuousAt (fun v => divisionBatchGradient CapriMini.epsilon v (batch t)) w) :
    ContinuousAt (fun v => divisionFrozenPhaseVelocity v p batch r) w := by
  have he (v : Weights 8 16 4) : divisionFrozenPhaseStep v p batch r 1 - v =
      divisionFrozenPhaseVelocity v p batch r := by
    rw [divisionFrozenPhaseStep_eq_add_velocity, one_smul, add_sub_cancel_left]
  have h : ContinuousAt (fun v => divisionFrozenPhaseStep v p batch r 1 - v) w :=
    (continuousAt_divisionFrozenPhaseStep w p batch r 1 hgrad).sub
      (show ContinuousAt (fun v : Weights 8 16 4 => v) w from continuousAt_id)
  simpa only [he] using h

/-- In the native phase model of `review/flat_spectrum.md`, a connected
set admitting a hull ball at every point can be traversed to any open
tolerance using finitely many positive frozen-phase steps. The ball
and the reference velocities can vary along the set. -/
theorem divisionFrozenPhasePath_exists_mem_of_preconnected_hulls
    {R K : Set (Weights 8 16 4)} (hR : IsOpen R) (hK : IsPreconnected K) (hKR : K ⊆ R)
    {start target : Weights 8 16 4} (hstart : start ∈ K) (htarget : target ∈ K)
    {p : ℕ} (batch : ℕ → List (Fin 9312)) {ι : Type*} [Finite ι] (phase : ι → Fin p)
    (hgrad : ∀ w ∈ R, ∀ b : List (Fin 9312), ContinuousAt
      (fun v => divisionBatchGradient CapriMini.epsilon v b) w)
    (hhull : ∀ w ∈ K, ∃ σ > 0, ∃ reference : ι → EuclideanSpace ℝ (Coordinate 8 16 4),
      Metric.ball 0 σ ⊆ convexHull ℝ (range reference) ∧
      ∀ r, ‖WithLp.toLp 2 (divisionFrozenPhaseVelocity w p batch (phase r)) - reference r‖ < σ / 2)
    {U : Set (Weights 8 16 4)} (hU : IsOpen U) (htU : target ∈ U) :
    ∃ w ∈ U, DivisionFrozenPhasePath R p batch start w := by
  let E := EuclideanSpace ℝ (Coordinate 8 16 4)
  let f := (PiLp.continuousLinearEquiv 2 ℝ (fun _ : Coordinate 8 16 4 => ℝ)).toHomeomorph
  let S : Set E := f ⁻¹' {w | DivisionFrozenPhasePath R p batch start w}
  let velocity (r : ι) (w : E) : E :=
    WithLp.toLp 2 (divisionFrozenPhaseVelocity (f w) p batch (phase r))
  have hvelocity (w : E) (hw : w ∈ f ⁻¹' R) (r : ι) :
      ContinuousAt (velocity r) w :=
    (PiLp.continuous_toLp 2 (fun _ : Coordinate 8 16 4 => ℝ)).continuousAt.comp
      ((continuousAt_divisionFrozenPhaseVelocity (f w) p batch (phase r)
        (fun t => hgrad (f w) hw (batch t))).comp f.continuous.continuousAt)
  have hstep (w : E) (hw : w ∈ closure S) (hwR : w ∈ f ⁻¹' R) (r : ι) (η : ℝ)
      (hη : η ∈ Ioo (0 : ℝ) 1) : w + η • velocity r w ∈ closure S := by
    let update (v : E) := v + η • velocity r v
    have hcont : ContinuousAt update w := continuousAt_id.add ((hvelocity w hwR r).const_smul η)
    apply mem_closure_iff_nhds.mpr
    intro T hT
    have hnear : update ⁻¹' T ∩ f ⁻¹' R ∈ 𝓝 w :=
      inter_mem (hcont.preimage_mem_nhds hT) ((hR.preimage f.continuous).mem_nhds hwR)
    obtain ⟨v, hv, hvS⟩ := mem_closure_iff_nhds.mp hw _ hnear
    refine ⟨update v, hv.1, ?_⟩
    change DivisionFrozenPhasePath R p batch start (f (update v))
    have hvalue : f (update v) = divisionFrozenPhaseStep (f v) p batch (phase r) η := by
      rw [divisionFrozenPhaseStep_eq_add_velocity]
      rfl
    rw [hvalue]
    exact .step hvS hv.2 (phase r) hη.1
  have hsub : f ⁻¹' K ⊆ closure S :=
    subset_closure_of_preconnected_phase_hulls (hR.preimage f.continuous)
      (f.isPreconnected_preimage.mpr hK) (fun _ hw => hKR hw)
      (center := f.symm start) (by simpa only [mem_preimage, f.apply_symm_apply] using hstart)
      (subset_closure (by
        change DivisionFrozenPhasePath R p batch start (f (f.symm start))
        rw [f.apply_symm_apply]
        exact .refl _))
      velocity hvelocity hstep (fun w hw => hhull (f w) hw)
  have hclos : f.symm target ∈ closure S :=
    hsub (by simpa only [mem_preimage, f.apply_symm_apply] using htarget)
  have hnear : f ⁻¹' U ∈ 𝓝 (f.symm target) :=
    (hU.preimage f.continuous).mem_nhds (by simpa only [mem_preimage, f.apply_symm_apply] using htU)
  obtain ⟨w, hwU, hw⟩ := mem_closure_iff_nhds.mp hclos _ hnear
  exact ⟨f w, hwU, hw⟩

/-- For the native limit conjectures in `review/flat_spectrum.md`,
a connected set with the phase-velocity hull condition gives a native
continuation into any open target it meets. The tail preserves that
target at one common limit, using the original seed's split throughout. -/
theorem divisionContinuation_limit_mem_of_preconnected_phase_hulls {seed : UInt32}
    {oldRate : ℕ → ℝ} {old : ℕ → DivisionAdamWState}
    (hold : ∀ t, divisionAdamWContinuation oldRate t seed = some (old t))
    {anchor : ℕ} (hpositive : ∀ t < anchor, 0 < oldRate t)
    {p : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)}
    (hperiod : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (old t) t).2) =ᶠ[atTop] batch)
    {ι : Type*} [Finite ι] (phase : ι → Fin p)
    {R K : Set (Weights 8 16 4)} (hR : IsOpen R) (hK : IsPreconnected K) (hKR : K ⊆ R)
    (hstart : (old anchor).weights ∈ K)
    (hgrad : ∀ w ∈ R, ∀ b : List (Fin 9312), ContinuousAt
      (fun v => divisionBatchGradient CapriMini.epsilon v b) w)
    (hhull : ∀ w ∈ K, ∃ σ > 0, ∃ reference : ι → EuclideanSpace ℝ (Coordinate 8 16 4),
      Metric.ball 0 σ ⊆ convexHull ℝ (range reference) ∧
      ∀ r, ‖WithLp.toLp 2 (divisionFrozenPhaseVelocity w p batch (phase r)) - reference r‖ < σ / 2)
    {U : Set (Weights 8 16 4)} (hU : IsOpen U) (htarget : (K ∩ U).Nonempty) :
    ∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (w : Weights 8 16 4),
      (∀ t < anchor, rate t = oldRate t) ∧ (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rate t seed = some (state t)) ∧
      Tendsto (fun t => (state t).weights) atTop (𝓝 w) ∧
      (∀ t, (state t).table = (old anchor).table) ∧ w ∈ U := by
  obtain ⟨target, htargetK, htargetU⟩ := htarget
  obtain ⟨w, hw, hpath⟩ := divisionFrozenPhasePath_exists_mem_of_preconnected_hulls
    hR hK hKR hstart htargetK batch phase hgrad hhull hU htargetU
  exact divisionContinuation_limit_mem_of_frozen_phase_path hold hpositive hp hperiod hbatch
    hR hgrad hpath hU hw

/-- The frozen velocity with the adaptive direction estimated from one
finite window of the native periodic sampler. -/
noncomputable def divisionFrozenPhaseWindowVelocity (w : Weights 8 16 4) (p : ℕ)
    (batch : ℕ → List (Fin 9312)) (r : Fin p) (length : ℕ) : Weights 8 16 4 :=
  fun i => -(w i / 100) - divisionFrozenCycleWindowDirection w p batch i r length

/-- The finite-window velocity error in each coordinate. The exact and
window velocities have the same weight-decay term. -/
theorem abs_divisionFrozenPhaseVelocity_sub_window (w : Weights 8 16 4)
    {p : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)} (hperiod : Function.Periodic batch p)
    (i : Coordinate 8 16 4) {B : ℝ}
    (hB : ∀ t, |divisionBatchGradient CapriMini.epsilon w (batch t) i| ≤ B)
    (r : Fin p) (length : ℕ) :
    |divisionFrozenPhaseVelocity w p batch r i - divisionFrozenPhaseWindowVelocity w p batch r length i| ≤
      divisionCycleWindowDirectionError B length := by
  unfold divisionFrozenPhaseVelocity divisionFrozenPhaseWindowVelocity
  rw [sub_sub_sub_cancel_left, abs_sub_comm]
  exact divisionFrozenCycleDirection_window_error w hp hperiod i hB r length

/-- The finite history bound from `review/flat_spectrum.md` (*A finite
history for each selected phase*) transfers to Euclidean velocity error.
The factor is the square root of the 3,600 native packed coordinates. -/
theorem divisionFrozenPhaseVelocity_window_error (w : Weights 8 16 4)
    {p : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)} (hperiod : Function.Periodic batch p)
    {B : ℝ} (hB : ∀ i t, |divisionBatchGradient CapriMini.epsilon w (batch t) i| ≤ B)
    (r : Fin p) (length : ℕ) :
    ‖(WithLp.toLp 2 (divisionFrozenPhaseVelocity w p batch r) :
        EuclideanSpace ℝ (Coordinate 8 16 4)) -
      WithLp.toLp 2 (divisionFrozenPhaseWindowVelocity w p batch r length)‖ ≤
      60 * divisionCycleWindowDirectionError B length := by
  let err := divisionCycleWindowDirectionError B length
  let diff : Weights 8 16 4 :=
    divisionFrozenPhaseVelocity w p batch r - divisionFrozenPhaseWindowVelocity w p batch r length
  have hdiff (i : Coordinate 8 16 4) : |diff i| ≤ err :=
    abs_divisionFrozenPhaseVelocity_sub_window w hp hperiod i (hB i) r length
  have herr : 0 ≤ err := (abs_nonneg _).trans (hdiff (.inl (0, (0, 0))))
  have hcount : Fintype.card (Coordinate 8 16 4) = 3600 := by
    rw [CapriMini.Projected.card_coordinate]
    decide
  change CapriNorm.l2 diff ≤ 60 * err
  rw [CapriNorm.l2_eq]
  calc
    _ ≤ Real.sqrt (∑ _ : Coordinate 8 16 4, err ^ 2) := by
      apply Real.sqrt_le_sqrt (Finset.sum_le_sum fun i _ => ?_)
      rw [← sq_abs (diff i)]
      exact pow_le_pow_left₀ (abs_nonneg _) (hdiff i) _
    _ = 60 * err := by
      rw [Finset.sum_const, Finset.card_univ, hcount, nsmul_eq_mul, Nat.cast_ofNat,
        show (3600 : ℝ) * err ^ 2 = (60 * err) ^ 2 by ring, Real.sqrt_sq_eq_abs,
        abs_of_nonneg (mul_nonneg (by norm_num) herr)]

example (w : Weights 8 16 4) (r : Fin 1) :
    ContinuousAt (fun v => divisionFrozenPhaseVelocity v 1 (fun _ => []) r) w :=
  continuousAt_divisionFrozenPhaseVelocity w 1 (fun _ => []) r
    (fun _ => continuousAt_divisionBatchGradient [] (by simp [divisionBatchNonzeroPreactivations]))

example (w : Weights 8 16 4) (length : ℕ) :=
  divisionFrozenPhaseVelocity_window_error w (p := 1) zero_lt_one
    (batch := fun _ => []) (fun _ => rfl)
    (B := 0) (fun _ _ => by simp [divisionBatchGradient]) 0 length

end Transformer.Rotate90.CapriMicro
