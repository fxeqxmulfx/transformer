module

public import Transformer.Rotate90.CapriMicro.DivisionCycleFiniteTracking
public import Transformer.Rotate90.CapriMicro.DivisionAdamWReachability

/-!
# A compact graph of exact AdamW step directions

Source: `review/flat_spectrum.md`, *Compact descent with exact next-batch directions*.
The current weights and their exact next-step velocity vary together as
the positive rate prefix varies. Taking their joint closure preserves the
affine step rule even at a gate where the batch gradient is discontinuous.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Set

/-- The exact velocity per unit rate, including native decoupled decay. -/
noncomputable def divisionNativeStepVelocity (s : DivisionAdamWState) (t : ℕ) :
    Weights 8 16 4 :=
  -(1 / 100 : ℝ) • s.weights - divisionNativeDirection s t

/-- Pairs of reached weights and next-step velocities with one fixed rate prefix. -/
def divisionReachedStepGraph (seed : UInt32) (oldRate : ℕ → ℝ) (anchor : ℕ) (B : ℝ) :
    Set (Weights 8 16 4 × Weights 8 16 4) :=
  {z | ∃ (rate : ℕ → ℝ) (n : ℕ) (s : DivisionAdamWState),
    anchor ≤ n ∧ (∀ t < anchor, rate t = oldRate t) ∧ (∀ t < n, 0 < rate t) ∧
    divisionAdamWContinuation rate n seed = some s ∧ ‖s.weights‖ ≤ B ∧
    z = (s.weights, divisionNativeStepVelocity s n)}

private theorem divisionNativeDirection_norm_le {seed : UInt32} {rate : ℕ → ℝ}
    {n : ℕ} {s : DivisionAdamWState} (hs : divisionAdamWContinuation rate n seed = some s) :
    ‖(divisionNativeDirection s n : Weights 8 16 4)‖ ≤ 17 / 10 := by
  choose path hpath using fun t => divisionAdamWContinuation_total rate t seed
  have heq := Option.some.inj (hs.symm.trans (hpath n))
  apply (pi_norm_le_iff_of_nonneg (by norm_num)).mpr
  intro i
  rw [heq, Real.norm_eq_abs]
  exact divisionNativeDirection_abs_le hpath n i

private theorem divisionNativeStepVelocity_norm_le {seed : UInt32} {rate : ℕ → ℝ}
    {n : ℕ} {s : DivisionAdamWState} (hs : divisionAdamWContinuation rate n seed = some s) :
    ‖divisionNativeStepVelocity s n‖ ≤ (1 / 100) * ‖s.weights‖ + 17 / 10 := by
  unfold divisionNativeStepVelocity
  calc
    _ ≤ ‖-(1 / 100 : ℝ) • s.weights‖ + ‖(divisionNativeDirection s n : Weights 8 16 4)‖ :=
      norm_sub_le _ _
    _ ≤ _ := by
      rw [norm_smul, norm_neg, Real.norm_of_nonneg (by norm_num : (0 : ℝ) ≤ 1 / 100)]
      have hd := divisionNativeDirection_norm_le hs
      linarith only [hd]

/-- A positive rate at most 100 gives a point on the native ray and preserves
the weight ball of radius at least 170. The preceding rates and seed are fixed. -/
theorem divisionReachedStepGraph_jump {seed : UInt32} {oldRate : ℕ → ℝ} {anchor : ℕ}
    {B α : ℝ} (hB : 170 ≤ B) (ha : 0 < α) (ha' : α ≤ 100)
    {z : Weights 8 16 4 × Weights 8 16 4} (hz : z ∈ divisionReachedStepGraph seed oldRate anchor B) :
    z.1 + α • z.2 ∈ Prod.fst '' divisionReachedStepGraph seed oldRate anchor B := by
  obtain ⟨rate, n, s, hn, hprefix, hrate, hs, hnorm, rfl⟩ := hz
  let r (t : ℕ) := if t < n then rate t else α
  choose path hpath using fun t => divisionAdamWContinuation_total r t seed
  have hsame : path n = s := Option.some.inj
    ((hpath n).symm.trans ((divisionAdamWContinuation_eq_of_rates n
      (fun t ht => ite_eq_left ht) seed).trans hs))
  have hstep : (path (n + 1)).weights = s.weights + α • divisionNativeStepVelocity s n := by
    funext i
    rw [divisionAdamW_weight_succ hpath n i, hsame, show r n = α by simp [r]]
    simp only [divisionNativeStepVelocity, Pi.add_apply, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
    ring
  have hdecay : 0 ≤ 1 - α / 100 := by linarith
  have ha0 : 0 ≤ α := ha.le
  have hball : ‖(path (n + 1)).weights‖ ≤ B := by
    have hform : (path (n + 1)).weights = (1 - α / 100) • s.weights -
        α • (divisionNativeDirection s n : Weights 8 16 4) := by
      rw [hstep]
      funext i
      simp only [divisionNativeStepVelocity, Pi.add_apply, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
      ring
    rw [hform]
    calc
      _ ≤ ‖(1 - α / 100) • s.weights‖ +
          ‖α • (divisionNativeDirection s n : Weights 8 16 4)‖ := norm_sub_le _ _
      _ = (1 - α / 100) * ‖s.weights‖ +
          α * ‖(divisionNativeDirection s n : Weights 8 16 4)‖ := by
        rw [norm_smul, norm_smul, Real.norm_of_nonneg hdecay, Real.norm_of_nonneg ha0]
      _ ≤ (1 - α / 100) * B + α * (17 / 10) :=
        add_le_add (mul_le_mul_of_nonneg_left hnorm hdecay)
          (mul_le_mul_of_nonneg_left (divisionNativeDirection_norm_le hs) ha0)
      _ ≤ B := by nlinarith only [mul_nonneg ha0 (sub_nonneg.mpr hB)]
  refine ⟨((path (n + 1)).weights, divisionNativeStepVelocity (path (n + 1)) (n + 1)),
    ⟨r, n + 1, path (n + 1), by omega, ?_, ?_, hpath (n + 1), hball, rfl⟩, hstep⟩
  · intro t ht
    exact (ite_eq_left (ht.trans_le hn)).trans (hprefix t ht)
  · intro t ht
    by_cases h : t < n
    · simpa only [r, ite_eq_left h] using hrate t h
    · simpa only [r, ite_eq_right h] using ha

/-- Both projections of the reached graph are bounded, so its closure is compact. -/
theorem isCompact_closure_divisionReachedStepGraph (seed : UInt32) (oldRate : ℕ → ℝ)
    (anchor : ℕ) (B : ℝ) : IsCompact (closure (divisionReachedStepGraph seed oldRate anchor B)) := by
  let ball₁ := Metric.closedBall (0 : Weights 8 16 4) B
  let ball₂ := Metric.closedBall (0 : Weights 8 16 4) ((1 / 100) * B + 17 / 10)
  have hcompact : IsCompact (ball₁ ×ˢ ball₂) :=
    (isCompact_closedBall _ _).prod (isCompact_closedBall _ _)
  apply hcompact.of_isClosed_subset isClosed_closure
  apply closure_minimal _ hcompact.isClosed
  rintro z ⟨rate, n, s, _, _, _, hs, hnorm, rfl⟩
  refine ⟨by simpa only [ball₁, Metric.mem_closedBall, dist_zero_right] using hnorm, ?_⟩
  simpa only [ball₂, Metric.mem_closedBall, dist_zero_right] using
    (divisionNativeStepVelocity_norm_le hs).trans
      (add_le_add_left (mul_le_mul_of_nonneg_left hnorm (by norm_num : (0 : ℝ) ≤ 1 / 100)) _)

/-- Joint limits of reached pairs still permit the same affine jump in
the projected weight closure. This requires continuity only of the affine map. -/
theorem closure_divisionReachedStepGraph_jump {seed : UInt32} {oldRate : ℕ → ℝ} {anchor : ℕ}
    {B α : ℝ} (hB : 170 ≤ B) (ha : 0 < α) (ha' : α ≤ 100)
    {z : Weights 8 16 4 × Weights 8 16 4}
    (hz : z ∈ closure (divisionReachedStepGraph seed oldRate anchor B)) :
    z.1 + α • z.2 ∈ Prod.fst '' closure (divisionReachedStepGraph seed oldRate anchor B) := by
  let jump : Weights 8 16 4 × Weights 8 16 4 → Weights 8 16 4 := fun x => x.1 + α • x.2
  let K := Prod.fst '' closure (divisionReachedStepGraph seed oldRate anchor B)
  have hK : IsClosed K :=
    ((isCompact_closure_divisionReachedStepGraph seed oldRate anchor B).image continuous_fst).isClosed
  have hc : Continuous jump := continuous_fst.fun_add (continuous_const.fun_smul continuous_snd)
  have hmap : divisionReachedStepGraph seed oldRate anchor B ⊆ jump ⁻¹' K := by
    intro x hx
    obtain ⟨y, hy, heq⟩ := divisionReachedStepGraph_jump hB ha ha' hx
    exact ⟨y, subset_closure hy, heq⟩
  exact closure_minimal hmap (hK.preimage hc) hz

example :
    IsCompact (closure (divisionReachedStepGraph 11 (fun _ => 1 / 5) 0 170)) :=
  isCompact_closure_divisionReachedStepGraph _ _ _ _

end Transformer.Rotate90.CapriMicro
