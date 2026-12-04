module

public import Transformer.Rotate90.CapriMicro.DivisionMixedPhasePath

/-!
# Invariant weight balls for frozen AdamW phases

Source: `review/flat_spectrum.md`, *A bounded region for phase descent*.
The periodic adaptive direction inherits the native coordinate bound.
With decoupled decay, a small positive phase step preserves each
closed weight ball of radius at least 170.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Set Grokking.AdamW
open scoped Topology

/-- The exact periodic reference retains the finite native direction bound. -/
theorem abs_divisionFrozenCycleDirection_le (w : Weights 8 16 4) {p : ℕ} (hp : 0 < p)
    {batch : ℕ → List (Fin 9312)} (hperiod : Function.Periodic batch p) (i : Coordinate 8 16 4)
    (phase : ℕ) : |divisionFrozenCycleDirection w p batch i phase| ≤ (17 / 10 : ℝ) := by
  unfold divisionFrozenCycleDirection
  rw [show (98 / 100 : ℝ) = 49 / 50 by norm_num]
  exact periodic_original_direction_ceiling _ (by norm_num) hp _
    (hperiod.comp fun b => divisionBatchGradient CapriMini.epsilon w b i) phase

/-- The frozen phase is bounded by the convex combination of the
current norm and the radius determined by decay and the direction bound. -/
theorem divisionFrozenPhaseStep_norm_le (w : Weights 8 16 4) {p : ℕ} (hp : 0 < p)
    {batch : ℕ → List (Fin 9312)} (hperiod : Function.Periodic batch p) (phase : ℕ)
    {η : ℝ} (hη : 0 ≤ η) (hη' : η ≤ 100) :
    ‖divisionFrozenPhaseStep w p batch phase η‖ ≤ (1 - η / 100) * ‖w‖ + η * (17 / 10) := by
  have hd : 0 ≤ 1 - η / 100 := by linarith only [hη']
  have hb : 0 ≤ (1 - η / 100) * ‖w‖ + η * (17 / 10) :=
    add_nonneg (mul_nonneg hd (norm_nonneg _)) (mul_nonneg hη (by norm_num))
  apply (pi_norm_le_iff_of_nonneg hb).mpr
  intro i
  let d := divisionFrozenCycleDirection w p batch i phase
  change ‖(1 - η / 100) * w i - η * d‖ ≤ _
  calc
    _ ≤ ‖(1 - η / 100) * w i‖ + ‖η * d‖ := norm_sub_le _ _
    _ = (1 - η / 100) * ‖w i‖ + η * |d| := by
      rw [norm_mul, norm_mul, Real.norm_of_nonneg hd, Real.norm_of_nonneg hη, Real.norm_eq_abs d]
    _ ≤ _ := add_le_add (mul_le_mul_of_nonneg_left (norm_le_pi_norm w i) hd)
      (mul_le_mul_of_nonneg_left (abs_divisionFrozenCycleDirection_le w hp hperiod i phase) hη)

/-- Every sufficiently small realization of a positive phase mixture
stays in the initial closed weight ball of radius at least 170. -/
theorem eventually_divisionMixedPhaseWeights_norm_le (w : Weights 8 16 4) {p : ℕ} (hp : 0 < p)
    {batch : ℕ → List (Fin 9312)} (hperiod : Function.Periodic batch p)
    (plan : List (Fin p × ℝ)) (hplan : ∀ step ∈ plan, 0 < step.2)
    {B : ℝ} (hB : 170 ≤ B) (hw : ‖w‖ ≤ B) :
    ∀ᶠ t in 𝓝[>] (0 : ℝ), ‖divisionMixedPhaseWeights w batch plan t‖ ≤ B := by
  induction plan using List.reverseRecOn with
  | nil => exact Eventually.of_forall fun _ => hw
  | append_singleton plan step ih =>
    have hsub : ∀ entry ∈ plan, 0 < entry.2 :=
      fun entry he => hplan entry (List.mem_append.mpr (Or.inl he))
    have hstep : 0 < step.2 := hplan step (List.mem_append.mpr (Or.inr (List.mem_singleton_self _)))
    have hc : Continuous (fun t : ℝ => t * step.2) := continuous_id.fun_mul continuous_const
    have ht : Tendsto (fun t : ℝ => t * step.2) (𝓝[>] (0 : ℝ)) (𝓝 (0 : ℝ)) := by
      simpa only [zero_mul] using (hc.tendsto 0).mono_left (nhdsWithin_le_nhds (s := Set.Ioi (0 : ℝ)))
    filter_upwards [ih hsub, ht.eventually_le_const (by norm_num : (0 : ℝ) < 100),
      self_mem_nhdsWithin (s := Set.Ioi (0 : ℝ))] with t hprev hrate ht₀
    let v := divisionMixedPhaseWeights w batch plan t
    let η := t * step.2
    have hη : 0 ≤ η := mul_nonneg (le_of_lt ht₀) hstep.le
    have hd : 0 ≤ 1 - η / 100 := by linarith only [show η ≤ 100 from hrate]
    have he : divisionMixedPhaseWeights w batch (plan ++ [step]) t =
        divisionFrozenPhaseStep v p batch step.1 η := by
      simp [divisionMixedPhaseWeights, List.foldl_append, v, η]
    rw [he]
    calc
      _ ≤ (1 - η / 100) * ‖v‖ + η * (17 / 10) :=
        divisionFrozenPhaseStep_norm_le v hp hperiod step.1 hη hrate
      _ ≤ (1 - η / 100) * B + η * (17 / 10) :=
        add_le_add (mul_le_mul_of_nonneg_left hprev hd) le_rfl
      _ ≤ B := by nlinarith only [mul_le_mul_of_nonneg_left hB hη]

example (w : Weights 8 16 4) :=
  divisionFrozenPhaseStep_norm_le w (p := 1) zero_lt_one (batch := fun _ => [])
    (fun _ => rfl) 0 (η := 1) zero_le_one (by norm_num)

example (w : Weights 8 16 4) :=
  eventually_divisionMixedPhaseWeights_norm_le w (p := 1) zero_lt_one (batch := fun _ => [])
    (fun _ => rfl) [] (by simp) (le_max_right ‖w‖ 170) (le_max_left ‖w‖ 170)

end Transformer.Rotate90.CapriMicro
