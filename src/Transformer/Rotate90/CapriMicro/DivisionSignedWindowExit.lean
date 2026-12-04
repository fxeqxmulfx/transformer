module

public import Transformer.Rotate90.CapriMicro.DivisionCancellationTangent
public import Transformer.Grokking.AdamW.PeriodicSignedControl

/-!
# Exit from a controlled window of signed scales

Source: `review/flat_spectrum.md`, *Canceling the incoming moment over two periods*.
The actual finite window retains the clock and both optimizer buffers.
The rate ratios preserve a common normalized base and the exit uses
the first-moment response through its own scheduled minibatch.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Grokking.AdamW
open scoped Topology

private theorem batchGradient_eq_signedScale {c : ℝ} (hc : c ≠ 0) (eps : ℝ)
    (w : Weights 8 16 4) (batch : List (Fin 9312)) (i : Coordinate 8 16 4) :
    divisionBatchGradient eps (c • w) batch i = divisionBatchGradient (eps / c ^ 2) w batch i / c := by
  rcases lt_or_gt_of_ne hc with h | h
  · rw [show c • w = -((-c) • w) by rw [neg_smul, neg_neg], divisionBatchGradient_neg, Pi.neg_apply]
    rw [show divisionBatchGradient eps ((-c) • w) batch i =
      divisionBatchGradient (eps / (-c) ^ 2) w batch i / (-c) from
      divisionBatchGradient_uniformScale (neg_pos.mpr h) eps w batch i, neg_sq, div_neg, neg_neg]
  · exact divisionBatchGradient_uniformScale h eps w batch i

/-- Dividing the native batch gradient by the reciprocal weight scale
gives the signed zero-RMS-epsilon limiting gradient. -/
theorem tendsto_divisionBatchGradient_div_of_signedScale {a : ℝ} (ha : a ≠ 0)
    {x : ℝ → Weights 8 16 4} {w : Weights 8 16 4}
    (hx : Tendsto (fun δ => (δ * a) • x δ) (𝓝[>] (0 : ℝ)) (𝓝 w)) (batch : List (Fin 9312))
    (hreg : ∀ slot ∈ batch, let (u, v) := Reference.operands slot
      ZeroEpsilonRegular w u v ∧ ZeroEpsilonRowNonzeroGates w u v) (i : Coordinate 8 16 4) :
    Tendsto (fun δ => divisionBatchGradient CapriMini.epsilon (x δ) batch i / δ) (𝓝[>] (0 : ℝ))
      (𝓝 (a * divisionBatchGradient 0 w batch i)) := by
  have hδ : Tendsto (fun δ : ℝ => δ) (𝓝[>] (0 : ℝ)) (𝓝 0) := nhdsWithin_le_nhds
  have hc : Tendsto (fun δ : ℝ => δ * a) (𝓝[>] (0 : ℝ)) (𝓝 0) := by
    simpa only [zero_mul] using hδ.mul_const a
  have heps : Tendsto (fun δ : ℝ => CapriMini.epsilon * (δ * a) ^ 2) (𝓝[>] (0 : ℝ)) (𝓝 0) := by
    simpa only [zero_pow (by decide : (2 : ℕ) ≠ 0), mul_zero] using (hc.pow 2).const_mul CapriMini.epsilon
  have hg := ((continuousAt_divisionBatchGradient_zeroEpsilon batch hreg i).tendsto.comp
    (heps.prodMk_nhds hx)).const_mul a
  apply hg.congr'
  filter_upwards [self_mem_nhdsWithin (s := Set.Ioi 0) (a := (0 : ℝ))] with δ hδ
  have hδpos : 0 < δ := hδ
  have hne : δ * a ≠ 0 := mul_ne_zero hδpos.ne' ha
  have hscale : x δ = (δ * a)⁻¹ • ((δ * a) • x δ) := by rw [smul_smul, inv_mul_cancel₀ hne, one_smul]
  change a * divisionBatchGradient (CapriMini.epsilon * (δ * a) ^ 2) ((δ * a) • x δ) batch i =
    divisionBatchGradient CapriMini.epsilon (x δ) batch i / δ
  conv_rhs => rw [hscale]
  rw [batchGradient_eq_signedScale (inv_ne_zero hne), inv_pow, div_inv_eq_mul, div_inv_eq_mul]
  field_simp [hδpos.ne']

/-- Given a family of actual prepared anchors, the signed decay ratios
and the final near-100 rate give the prescribed first-order exit.
The hypotheses on the anchors are the normalized weight, first-buffer,
variance and clock limits. The last minibatch belongs to the window. -/
theorem divisionContinuation_signedWindowExit_tendsto {seed : UInt32}
    {rate : ℝ → ℕ → ℝ} {path : ℝ → ℕ → DivisionAdamWState}
    (hpath : ∀ δ t, divisionAdamWContinuation (rate δ) t seed = some (path δ t))
    (start : ℝ → ℕ) (hstart : Tendsto start (𝓝[>] (0 : ℝ)) atTop)
    (a : ℕ → ℝ) (k : ℕ) (ha : ∀ j ≤ k, a j ≠ 0)
    (hrate : ∀ δ j, j < k → rate δ (start δ + j) = 100 * (1 - a j / a (j + 1)))
    (hexit : ∀ δ, rate δ (start δ + k) = 100 * (1 - δ * a k))
    (batch : ℕ → List (Fin 9312))
    (hbatch : ∀ j ≤ k, ∀ᶠ δ in 𝓝[>] (0 : ℝ),
      (divisionContinuationSample (path δ (start δ + j)) (start δ + j)).2 = batch j)
    (w initialMoment : Weights 8 16 4)
    (hreg : ∀ j ≤ k, ∀ slot ∈ batch j, let (u, v) := Reference.operands slot
      ZeroEpsilonRegular w u v ∧ ZeroEpsilonRowNonzeroGates w u v)
    (hw : Tendsto (fun δ i => (δ * a 0 * (path δ (start δ)).weights i - w i) / δ)
      (𝓝[>] (0 : ℝ)) (𝓝 0))
    (hm : Tendsto (fun δ i => ((path δ (start δ)).optimizer i).moment / δ)
      (𝓝[>] (0 : ℝ)) (𝓝 initialMoment))
    (hv : Tendsto (fun δ i => ((path δ (start δ)).optimizer i).variance)
      (𝓝[>] (0 : ℝ)) (𝓝 0)) :
    Tendsto (fun δ i => ((path δ (start δ + (k + 1))).weights i - w i) / δ)
      (𝓝[>] (0 : ℝ)) (𝓝 (fun i =>
        -100 * momentAt (9 / 10) (fun j => a j * divisionBatchGradient 0 w (batch j) i)
          (initialMoment i) (k + 1) / (1 / 100000000))) := by
  let s (δ : ℝ) (j : ℕ) := path δ (start δ + j)
  let norm (j : ℕ) (δ : ℝ) (i : Coordinate 8 16 4) := (δ * a j * (s δ j).weights i - w i) / δ
  let m (j : ℕ) (δ : ℝ) (i : Coordinate 8 16 4) := ((s δ j).optimizer i).moment / δ
  let v (j : ℕ) (δ : ℝ) (i : Coordinate 8 16 4) := ((s δ j).optimizer i).variance
  let d (j : ℕ) (δ : ℝ) (i : Coordinate 8 16 4) := divisionNativeDirection (s δ j) (start δ + j) i
  let g (j : ℕ) (i : Coordinate 8 16 4) := a j * divisionBatchGradient 0 w (batch j) i
  let M (j : ℕ) (i : Coordinate 8 16 4) := momentAt (9 / 10) (fun l => g l i) (initialMoment i) j
  have ht : Tendsto (fun δ : ℝ => δ) (𝓝[>] (0 : ℝ)) (𝓝 0) := nhdsWithin_le_nhds
  have htpos : ∀ᶠ δ : ℝ in 𝓝[>] (0 : ℝ), 0 < δ := self_mem_nhdsWithin
  have step (j : ℕ) (hj : j ≤ k) (hW : Tendsto (norm j) (𝓝[>] (0 : ℝ)) (𝓝 0))
      (hM : Tendsto (m j) (𝓝[>] (0 : ℝ)) (𝓝 (M j)))
      (hV : Tendsto (v j) (𝓝[>] (0 : ℝ)) (𝓝 0)) :
      Tendsto (m (j + 1)) (𝓝[>] (0 : ℝ)) (𝓝 (M (j + 1))) ∧
      Tendsto (v (j + 1)) (𝓝[>] (0 : ℝ)) (𝓝 0) ∧
      ∀ i, Tendsto (fun δ => d j δ i / δ) (𝓝[>] (0 : ℝ)) (𝓝 (M (j + 1) i / (1 / 100000000))) := by
    have hy : Tendsto (fun δ => (δ * a j) • (s δ j).weights) (𝓝[>] (0 : ℝ)) (𝓝 w) := by
      apply tendsto_pi_nhds.mpr
      intro i
      have h := ((tendsto_pi_nhds.mp hW i).mul ht).add (tendsto_const_nhds (x := w i))
      simp only [Pi.zero_apply, mul_zero, zero_add] at h
      apply h.congr'
      filter_upwards [htpos] with δ hδ
      change (δ * a j * (s δ j).weights i - w i) / δ * δ + w i = _
      rw [div_mul_cancel₀ _ hδ.ne', sub_add_cancel]
      rfl
    let grad (δ : ℝ) (i : Coordinate 8 16 4) := divisionContinuationGradient (s δ j) (start δ + j) i
    have hgrad (i : Coordinate 8 16 4) : Tendsto (fun δ => grad δ i / δ) (𝓝[>] (0 : ℝ)) (𝓝 (g j i)) := by
      apply (tendsto_divisionBatchGradient_div_of_signedScale (ha j hj) hy (batch j) (hreg j hj) i).congr'
      exact (hbatch j hj).mono fun δ hδ =>
        congrArg (fun b => divisionBatchGradient CapriMini.epsilon (s δ j).weights b i / δ) hδ.symm
    have hg₀ (i : Coordinate 8 16 4) : Tendsto (fun δ => grad δ i) (𝓝[>] (0 : ℝ)) (𝓝 0) := by
      have h := (hgrad i).mul ht
      rw [mul_zero] at h
      refine h.congr' (htpos.mono fun δ hδ => div_mul_cancel₀ _ hδ.ne')
    have hnM : Tendsto (m (j + 1)) (𝓝[>] (0 : ℝ)) (𝓝 (M (j + 1))) := by
      apply tendsto_pi_nhds.mpr
      intro i
      apply (((tendsto_pi_nhds.mp hM i).const_mul (9 / 10)).add ((hgrad i).const_mul (1 - 9 / 10))).congr'
      apply Eventually.of_forall
      intro δ
      change (9 / 10) * m j δ i + (1 - 9 / 10) * (grad δ i / δ) = m (j + 1) δ i
      simp only [m, s]
      rw [← Nat.add_assoc (start δ) j 1, divisionContinuation_optimizer (hpath δ)]
      dsimp only [scalarNativeStep, grad, s]
      ring
    have hnV : Tendsto (v (j + 1)) (𝓝[>] (0 : ℝ)) (𝓝 0) := by
      apply tendsto_pi_nhds.mpr
      intro i
      have h := ((tendsto_pi_nhds.mp hV i).const_mul (98 / 100)).add
        (((hg₀ i).pow 2).const_mul (1 - 98 / 100))
      simp only [Pi.zero_apply, zero_pow (by decide : (2 : ℕ) ≠ 0), mul_zero, zero_add] at h
      apply h.congr'
      exact Eventually.of_forall fun δ => by
        change (98 / 100) * v j δ i + (1 - 98 / 100) * grad δ i ^ 2 = v (j + 1) δ i
        simp only [v, s, ← Nat.add_assoc, divisionContinuation_optimizer (hpath δ), scalarNativeStep, grad]
    refine ⟨hnM, hnV, fun i => ?_⟩
    let clock (δ : ℝ) := ((s δ (j + 1)).optimizer i).clock
    have hc : Tendsto clock (𝓝[>] (0 : ℝ)) atTop := by
      apply tendsto_atTop_mono (fun δ => ?_) hstart
      change start δ ≤ ((path δ (start δ + (j + 1))).optimizer i).clock
      rw [divisionContinuation_clock_eq (hpath δ)]
      omega
    have hfirst : Tendsto (fun δ => 1 - (9 / 10 : ℝ) ^ clock δ) (𝓝[>] (0 : ℝ)) (𝓝 1) := by
      simpa only [Function.comp_apply, sub_zero] using (tendsto_const_nhds (x := (1 : ℝ))).sub
        ((tendsto_pow_atTop_nhds_zero_of_lt_one (by norm_num : (0 : ℝ) ≤ 9 / 10) (by norm_num)).comp hc)
    have hsecond : Tendsto (fun δ => 1 - (98 / 100 : ℝ) ^ clock δ) (𝓝[>] (0 : ℝ)) (𝓝 1) := by
      simpa only [Function.comp_apply, sub_zero] using (tendsto_const_nhds (x := (1 : ℝ))).sub
        ((tendsto_pow_atTop_nhds_zero_of_lt_one (by norm_num : (0 : ℝ) ≤ 98 / 100) (by norm_num)).comp hc)
    have hdiv : Tendsto (fun δ => divisionMomentDivisor ((s δ (j + 1)).optimizer i))
        (𝓝[>] (0 : ℝ)) (𝓝 (1 / 100000000)) := by
      simpa only [clock, v, divisionMomentDivisor, Pi.div_apply, Pi.zero_apply, zero_div,
        Real.sqrt_zero, zero_add, one_mul] using
        hfirst.mul ((((tendsto_pi_nhds.mp hnV i).div hsecond one_ne_zero).sqrt).add_const (1 / 100000000))
    apply ((tendsto_pi_nhds.mp hnM i).div hdiv (by norm_num)).congr'
    exact Eventually.of_forall fun δ => by
      change ((s δ (j + 1)).optimizer i).moment / δ / divisionMomentDivisor ((s δ (j + 1)).optimizer i) =
        divisionNativeDirection (s δ j) (start δ + j) i / δ
      simp only [s, ← Nat.add_assoc, divisionContinuation_optimizer (hpath δ),
        scalarNativeStep, divisionMomentDivisor, divisionNativeDirection, nextBufferDirection, div_div]
      ring
  have hold (j : ℕ) (hj : j ≤ k) :
      Tendsto (norm j) (𝓝[>] (0 : ℝ)) (𝓝 0) ∧
      Tendsto (m j) (𝓝[>] (0 : ℝ)) (𝓝 (M j)) ∧ Tendsto (v j) (𝓝[>] (0 : ℝ)) (𝓝 0) := by
    induction j with
    | zero => simpa only [norm, m, v, s, Nat.add_zero, M, momentAt] using And.intro hw (And.intro hm hv)
    | succ j ih =>
      have hj' : j < k := by omega
      obtain ⟨hW, hM, hV⟩ := ih hj'.le
      obtain ⟨hnM, hnV, hD⟩ := step j hj'.le hW hM hV
      refine ⟨tendsto_pi_nhds.mpr fun i => ?_, hnM, hnV⟩
      have hd := (hD i).mul ht
      simp only [mul_zero] at hd
      have hzero : Tendsto (fun δ => d j δ i) (𝓝[>] (0 : ℝ)) (𝓝 0) :=
        hd.congr' (htpos.mono fun _ hδ => div_mul_cancel₀ _ hδ.ne')
      have h := (tendsto_pi_nhds.mp hW i).sub
        (hzero.const_mul (a (j + 1) * (100 * (1 - a j / a (j + 1)))))
      simp only [Pi.zero_apply, mul_zero, sub_zero] at h
      apply h.congr'
      filter_upwards [htpos] with δ hδ
      simp only [norm, s, ← Nat.add_assoc, divisionAdamW_weight_succ (hpath δ), hrate δ j hj']
      dsimp only [d, s]
      field_simp [hδ.ne', ha _ hj]
      ring
  obtain ⟨hW, hM, hV⟩ := hold k le_rfl
  have hD := (step k le_rfl hW hM hV).2.2
  have hr : Tendsto (fun δ => rate δ (start δ + k)) (𝓝[>] (0 : ℝ)) (𝓝 100) := by
    simpa only [hexit, zero_mul, sub_zero, mul_one] using
      ((tendsto_const_nhds (x := (1 : ℝ))).sub (ht.mul_const (a k))).const_mul (100 : ℝ)
  apply tendsto_pi_nhds.mpr
  intro i
  have h := (tendsto_pi_nhds.mp hW i).sub (hr.mul (hD i))
  simp only [Pi.zero_apply, zero_sub] at h
  have hlim : -(100 * (M (k + 1) i / (1 / 100000000))) =
      -100 * M (k + 1) i / (1 / 100000000) := by ring
  rw [hlim] at h
  apply h.congr'
  apply Eventually.of_forall
  intro δ
  simp only [norm, s, d, ← Nat.add_assoc, divisionAdamW_weight_succ (hpath δ), hexit]
  ring

end Transformer.Rotate90.CapriMicro
