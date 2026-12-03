module

public import Transformer.Rotate90.CapriMicro.DivisionPhaseWindowScores

/-!
# Finite histories for a positive phase mixture

Source: `review/flat_spectrum.md`, *Finite histories for exact right slopes*.
The per-coordinate errors of the selected frozen phases add with
the positive shares of the mixture.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter
open scoped Topology

/-- Approximate a mixed velocity with a finite history for each
of its scheduled phases. -/
noncomputable def divisionMixedPhaseWindowVelocity (w : Weights 8 16 4) {p : ℕ}
    (batch : ℕ → List (Fin 9312)) (plan : List (Fin p × ℝ)) (length : ℕ) : Weights 8 16 4 :=
  (plan.map fun step => step.2 • divisionFrozenPhaseWindowVelocity w p batch step.1 length).sum

/-- The coordinate radius is the single-phase error times the plan's
total share. -/
noncomputable def divisionMixedPhaseWindowError {p : ℕ} (plan : List (Fin p × ℝ))
    (G : ℝ) (length : ℕ) : ℝ :=
  divisionCycleWindowDirectionError G length * (plan.map Prod.snd).sum

/-- The mixture error keeps the prescribed order and uses only the
windows of the selected phases. -/
theorem abs_divisionMixedPhaseVelocity_sub_window (w : Weights 8 16 4) {p : ℕ} (hp : 0 < p)
    {batch : ℕ → List (Fin 9312)} (hperiod : Function.Periodic batch p)
    (plan : List (Fin p × ℝ)) (hplan : ∀ step ∈ plan, 0 ≤ step.2)
    {G : ℝ} (hG : ∀ i t, |divisionBatchGradient CapriMini.epsilon w (batch t) i| ≤ G)
    (length : ℕ) (i : Coordinate 8 16 4) :
    |divisionMixedPhaseVelocity w batch plan i - divisionMixedPhaseWindowVelocity w batch plan length i| ≤
      divisionMixedPhaseWindowError plan G length := by
  induction plan with
  | nil => simp [divisionMixedPhaseVelocity, divisionMixedPhaseWindowVelocity, divisionMixedPhaseWindowError]
  | cons step plan ih =>
    let D := divisionCycleWindowDirectionError G length
    let x := divisionFrozenPhaseVelocity w p batch step.1 i
    let y := divisionFrozenPhaseWindowVelocity w p batch step.1 length i
    let u := divisionMixedPhaseVelocity w batch plan i
    let v := divisionMixedPhaseWindowVelocity w batch plan length i
    have hs : 0 ≤ step.2 := hplan step (List.mem_cons_self ..)
    have ht := ih (fun r hr => hplan r (List.mem_cons_of_mem _ hr))
    have hstep := abs_divisionFrozenPhaseVelocity_sub_window w hp hperiod i (hG i) step.1 length
    change |step.2 * x + u - (step.2 * y + v)| ≤ D * (step.2 + (plan.map Prod.snd).sum)
    calc
      _ ≤ |step.2 * x - step.2 * y| + |u - v| := by
        rw [show step.2 * x + u - (step.2 * y + v) =
          (step.2 * x - step.2 * y) + (u - v) by ring]
        exact abs_add_le _ _
      _ ≤ step.2 * D + D * (plan.map Prod.snd).sum := by
        rw [← mul_sub, abs_mul, abs_of_nonneg hs]
        exact add_le_add (mul_le_mul_of_nonneg_left hstep hs) ht
      _ = _ := by ring

/-- The mixed window error tends to zero as the windows lengthen. -/
theorem tendsto_divisionMixedPhaseWindowError {p : ℕ} (plan : List (Fin p × ℝ))
    (G : ℝ) : Tendsto (divisionMixedPhaseWindowError plan G) atTop (𝓝 0) := by
  change Tendsto (fun length => divisionCycleWindowDirectionError G length * (plan.map Prod.snd).sum)
    atTop (𝓝 0)
  simpa only [zero_mul] using
    (tendsto_divisionCycleWindowDirectionError G).mul_const (plan.map Prod.snd).sum

example (w : Weights 8 16 4) (i : Coordinate 8 16 4) :=
  abs_divisionMixedPhaseVelocity_sub_window w (p := 1) zero_lt_one
    (batch := fun _ => []) (fun _ => rfl) [(0, 1)]
    (by simp) (G := 0) (by simp [divisionBatchGradient]) 0 i

end Transformer.Rotate90.CapriMicro
