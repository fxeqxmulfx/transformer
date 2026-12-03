module

public import Transformer.Rotate90.CapriMicro.DivisionTrainingGradientTangent
public import Mathlib.Geometry.Convex.Cone.Basic

/-!
# Directions obtained by composing decay windows

Source: `review/flat_spectrum.md`, *Changing the training tangent within
the sampler span*. Positive sums of restored phase differences are
exact native tangents. An epoch identity leaves positive slack in the
incoming phase, allowing the training gradient to be perturbed in
either direction along any of the ten phase moments.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Finset Set
open scoped Topology

/-- Finite nonnegative combinations of the windows at one decay share. -/
noncomputable def divisionDecayWindowCone (w : Weights 8 16 4) (p : ℕ)
    (batch : ℕ → List (Fin 9312)) (a : ℝ) (n : ℕ) : ConvexCone ℝ (Weights 8 16 4) where
  carrier := {v | ∃ windows : List (ℕ × ℕ × ℝ),
    (∀ j ∈ windows, 0 ≤ j.2.2) ∧
    (windows.map (fun (r, s, gain) => gain • divisionDecayWindowDirection w p batch r s a n)).sum = v}
  smul_mem' := by
    intro c hc u hu
    obtain ⟨windows, hgain, rfl⟩ := hu
    let adjust (j : ℕ × ℕ × ℝ) := (j.1, j.2.1, c * j.2.2)
    refine ⟨windows.map adjust, ?_, ?_⟩
    · intro j hj
      obtain ⟨k, hk, rfl⟩ := List.mem_map.mp hj
      exact mul_nonneg hc.le (hgain k hk)
    · clear hgain
      rw [List.map_map]
      induction windows with
      | nil => simp
      | cons j rest ih =>
        simp only [List.map_cons, List.sum_cons, Function.comp_apply, adjust]
        rw [mul_smul, smul_add, ih]
  add_mem' := by
    intro x hx y hy
    obtain ⟨u, hu, rfl⟩ := hx
    obtain ⟨v, hv, rfl⟩ := hy
    refine ⟨u ++ v, ?_, by rw [List.map_append, List.sum_append]⟩
    intro j hj
    exact (List.mem_append.mp hj).elim (hu j) (hv j)

/-- Every vector in the cone is one tangent of native reached lines. -/
theorem divisionDecayWindowCone_tangent {seed : UInt32}
    {prefixRate referenceRate : ℕ → ℝ} {anchor : ℕ} {reference : ℕ → DivisionAdamWState}
    (href : ∀ t, divisionAdamWContinuation referenceRate t seed = some (reference t))
    {p : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)} (hperiod : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (reference t) t).2) =ᶠ[atTop] batch)
    {w : Weights 8 16 4} (hline : ∀ c : ℝ, c • w ∈ closure (divisionReachedWeights seed prefixRate anchor))
    (hreg : ∀ slot : Fin 9312, let (x, y) := Reference.operands slot
      ZeroEpsilonRegular w x y ∧ ZeroEpsilonRowNonzeroGates w x y)
    {a : ℝ} (ha : a ∈ Ioo (0 : ℝ) 1) (n : ℕ) {v : Weights 8 16 4}
    (hv : v ∈ divisionDecayWindowCone w p batch a n) :
    HasDivisionReachedLineTangent (closure (divisionReachedWeights seed prefixRate anchor)) w v := by
  obtain ⟨windows, hgain, rfl⟩ := hv
  exact hasDivisionReachedLineTangent_decay_mixture href hp hperiod hbatch hline hreg ha n windows hgain

private theorem zero_mem_divisionDecayWindowCone (w : Weights 8 16 4) (p : ℕ)
    (batch : ℕ → List (Fin 9312)) (a : ℝ) (n : ℕ) :
    0 ∈ divisionDecayWindowCone w p batch a n :=
  ⟨[], fun _ h => (List.not_mem_nil h).elim, rfl⟩

private theorem divisionDecayWindowDifference_mem (w : Weights 8 16 4) (p : ℕ)
    (batch : ℕ → List (Fin 9312)) (a : ℝ) (n r s : ℕ) :
    let M := divisionZeroEpsilonPhaseMoment w p batch
    M s - divisionDecayPhaseShare a n • M r ∈ divisionDecayWindowCone w p batch a n := by
  refine ⟨[(r, s, 1 / 100000000)], ?_, ?_⟩
  · intro j hj
    obtain rfl := List.mem_singleton.mp hj
    norm_num
  · funext i
    simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero, divisionDecayWindowDirection,
      Pi.smul_apply, Pi.sub_apply, smul_eq_mul]
    ring

/-- Choosing a decay share strictly above the inherited share leaves
slack in each of the two coefficients used to perturb an epoch phase. -/
theorem divisionDecayWindowCone_around_epochPhase {seed : UInt32}
    {referenceRate : ℕ → ℝ} {reference : ℕ → DivisionAdamWState}
    (href : ∀ t, divisionAdamWContinuation referenceRate t seed = some (reference t))
    {p cut : ℕ} {batch : ℕ → List (Fin 9312)}
    (hbatch : ∀ t, cut ≤ t → (divisionContinuationSample (reference t) t).2 = batch t)
    (epoch : ℕ) (hstart : cut ≤ 10 * epoch) (hepoch : 0 < epoch) (w : Weights 8 16 4)
    {a : ℝ} (n : ℕ) (hshare : (96 / 193 : ℝ) < divisionDecayPhaseShare a n)
    (hsmall : divisionDecayPhaseShare a n < 1) (j : Fin 10) :
    ∃ radius > (0 : ℝ), ∀ t : ℝ, |t| ≤ radius →
      divisionTrainingMeanGradient (reference 0).table w +
        t • divisionZeroEpsilonPhaseMoment w p batch (10 * epoch + j.val) ∈
        divisionDecayWindowCone w p batch a n := by
  let M := divisionZeroEpsilonPhaseMoment w p batch
  let start := 10 * epoch
  let incoming := M (start - 1)
  let share := divisionDecayPhaseShare a n
  let gain (k : ℕ) := (193 / 97 : ℝ) * divisionEpochRateShare k
  let slack := (193 / 97 : ℝ) * (share - 96 / 193)
  let V (k : ℕ) := M (start + k) - share • incoming
  let C := divisionDecayWindowCone w p batch a n
  have hV (k : ℕ) : V k ∈ C := divisionDecayWindowDifference_mem w p batch a n (start - 1) (start + k)
  have hM : incoming ∈ C := by
    have h := C.smul_mem (inv_pos.mpr (sub_pos.mpr hsmall))
      (divisionDecayWindowDifference_mem w p batch a n (start - 1) (start - 1))
    change (1 - share)⁻¹ • (incoming - share • incoming) ∈ C at h
    have hsub : incoming - share • incoming = (1 - share) • incoming := by rw [sub_smul, one_smul]
    rwa [hsub, smul_smul, inv_mul_cancel₀ (sub_pos.mpr hsmall).ne', one_smul] at h
  have hg (k : ℕ) (hk : k < 10) : 0 < gain k :=
    mul_pos (by norm_num) (divisionEpochRateShare_pos hk)
  have hs : 0 < slack := mul_pos (by norm_num) (sub_pos.mpr hshare)
  have hdecomp : divisionTrainingMeanGradient (reference 0).table w =
      (∑ k ∈ range 10, gain k • V k) + slack • incoming := by
    funext i
    have h := congrArg (fun x : Weights 8 16 4 => x i)
      (divisionEpochRateShare_phaseMean_eq_training (p := p) href hbatch epoch hstart hepoch w)
    simp only [Finset.sum_apply, Pi.add_apply, Pi.smul_apply, Pi.sub_apply, smul_eq_mul, gain, V, slack]
      at h ⊢
    simp_rw [mul_assoc]
    rw [← mul_sum]
    have hsum : (∑ k ∈ range 10, divisionEpochRateShare k * (M (start + k) i - share * incoming i)) =
        (∑ k ∈ range 10, divisionEpochRateShare k * M (start + k) i) - share * incoming i := by
      simp_rw [mul_sub]
      rw [sum_sub_distrib, ← sum_mul, divisionEpochRateShare_sum, one_mul]
    rw [hsum]
    rw [show (∑ k ∈ range 10, divisionEpochRateShare k * M (start + k) i) = _ from h]
    ring
  have hrest : (∑ k ∈ (range 10).erase j.val, gain k • V k) ∈ C := by
    suffices ∀ s ⊆ range 10, (∑ k ∈ s, gain k • V k) ∈ C from this _ (erase_subset _ _)
    intro s
    induction s using Finset.induction_on with
    | empty =>
      intro _
      simpa only [sum_empty] using zero_mem_divisionDecayWindowCone w p batch a n
    | insert k s hk ih =>
      intro hsub
      rw [sum_insert hk]
      exact C.add_mem (C.smul_mem (hg k (mem_range.mp (hsub (mem_insert_self _ _)))) (hV k))
        (ih ((Finset.subset_insert _ _).trans hsub))
  refine ⟨min (gain j) slack, lt_min (hg j j.isLt) hs, fun t ht => ?_⟩
  have hgj : 0 ≤ gain j + t := by
    have h := (abs_le.mp (ht.trans (min_le_left _ _))).1
    linarith only [h]
  have hshare₀ : 0 ≤ share := (show (0 : ℝ) ≤ 96 / 193 by norm_num).trans hshare.le
  have hsj : 0 ≤ slack + share * t := by
    have h := (abs_le.mp (ht.trans (min_le_right _ _))).1
    have hl := mul_le_mul_of_nonneg_left h hshare₀
    have hu := mul_le_mul_of_nonneg_right hsmall.le hs.le
    linarith only [hl, hu]
  have scaled {x : Weights 8 16 4} (hx : x ∈ C) {c : ℝ} (hc : 0 ≤ c) : c • x ∈ C := by
    rcases hc.eq_or_lt with h | h
    · rw [← h, zero_smul]
      exact zero_mem_divisionDecayWindowCone w p batch a n
    · exact C.smul_mem h hx
  have h := C.add_mem (C.add_mem hrest (scaled (hV j) hgj)) (scaled hM hsj)
  convert h using 1
  rw [hdecomp, ← sum_erase_add _ _ (mem_range.mpr j.isLt)]
  funext i
  simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul, V, Pi.sub_apply]
  ring

end Transformer.Rotate90.CapriMicro
