module

public import Transformer.Rotate90.CapriMicro.DivisionMixedPhasePath
public import Transformer.Grokking.AdamW.PeriodicMomentDiscrepancy
public import Mathlib.Data.Fintype.BigOperators

/-!
# A reference for uniform native phase mixtures

Source: `review/flat_spectrum.md`, *The adaptive mean from two input moments*.
An equal share for each phase has the exact mean frozen AdamW velocity.
Two raw input means give a coordinatewise error around a reference for
that velocity, including decoupled weight decay.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Finset Grokking.AdamW

/-- Use one equal rate share for each phase of the retained sampler. -/
noncomputable def divisionUniformPhasePlan (p : ℕ) : List (Fin p × ℝ) :=
  List.ofFn fun (r : Fin p) => (r, 1 / (p : ℝ))

theorem divisionUniformPhasePlan_pos {p : ℕ} (hp : 0 < p)
    (step : Fin p × ℝ) (hs : step ∈ divisionUniformPhasePlan p) : 0 < step.2 := by
  obtain ⟨r, rfl⟩ := List.mem_ofFn.mp hs
  exact one_div_pos.mpr (Nat.cast_pos.mpr hp)

/-- The uniform mixed-phase direction has the mean adaptive update and
the usual native decay in every coordinate. -/
theorem divisionMixedPhaseVelocity_uniform (w : Weights 8 16 4) {p : ℕ} (hp : 0 < p)
    (batch : ℕ → List (Fin 9312)) (i : Coordinate 8 16 4) :
    divisionMixedPhaseVelocity w batch (divisionUniformPhasePlan p) i =
      -(w i / 100) - cycleMean p (divisionFrozenCycleDirection w p batch i) := by
  simp only [divisionMixedPhaseVelocity, divisionUniformPhasePlan, List.map_ofFn, List.sum_ofFn,
    Finset.sum_apply, Function.comp_apply, Pi.smul_apply, smul_eq_mul, divisionFrozenPhaseVelocity]
  rw [Fin.sum_univ_eq_sum_range
    (fun r => 1 / (p : ℝ) * (-(w i / 100) - divisionFrozenCycleDirection w p batch i r)) p]
  rw [← mul_sum, sum_sub_distrib, sum_const, card_range, nsmul_eq_mul, cycleMean]
  have hn : (p : ℝ) ≠ 0 := (Nat.cast_pos.mpr hp).ne'
  field_simp [hn]

/-- The reference velocity and its error radius in one coordinate.
The reference uses the mean gradient divided by the input RMS plus
the native optimizer epsilon. -/
noncomputable def divisionRMSPhaseReference (w : Weights 8 16 4) (p : ℕ)
    (batch : ℕ → List (Fin 9312)) (i : Coordinate 8 16 4) : ℝ × ℝ :=
  let g (t : ℕ) := divisionBatchGradient CapriMini.epsilon w (batch t) i
  let G := cycleMean p g
  let S := cycleMean p (fun t => g t ^ 2)
  let R := √S + 1 / 100000000
  (-(w i / 100) - G / R, (17 / 10) * √(2 * S - 2 * √S * |G|) / R)

/-- The two raw input means bound the uniform mixed-phase velocity
used by the exact native descent argument. -/
theorem abs_divisionUniformPhaseVelocity_sub_reference_le (w : Weights 8 16 4)
    {p : ℕ} (hp : 0 < p) (batch : ℕ → List (Fin 9312)) (hper : Function.Periodic batch p)
    (i : Coordinate 8 16 4) :
    |divisionMixedPhaseVelocity w batch (divisionUniformPhasePlan p) i -
        (divisionRMSPhaseReference w p batch i).1| ≤ (divisionRMSPhaseReference w p batch i).2 := by
  let g (t : ℕ) := divisionBatchGradient CapriMini.epsilon w (batch t) i
  let G := cycleMean p g
  let S := cycleMean p (fun t => g t ^ 2)
  let R := √S + 1 / 100000000
  let D := cycleMean p (divisionFrozenCycleDirection w p batch i)
  rw [divisionMixedPhaseVelocity_uniform w hp batch i]
  change |-(w i / 100) - D - (-(w i / 100) - G / R)| ≤ _
  rw [show -(w i / 100) - D - (-(w i / 100) - G / R) = -(D - G / R) by ring, abs_neg]
  have hg : Function.Periodic g p := hper.comp (fun b => divisionBatchGradient CapriMini.epsilon w b i)
  unfold D divisionFrozenCycleDirection
  rw [show (98 / 100 : ℝ) = 49 / 50 by norm_num]
  change |cycleMean p (periodicDirection (9 / 10) (49 / 50) (1 / 100000000) p g) - G / R| ≤
    (17 / 10) * √(2 * S - 2 * √S * |G|) / R
  exact abs_cycleMean_periodicDirection_sub_rms_le (1 / 100000000) (by norm_num) hp g hg

/-- Short-window squared-gradient discrepancy can replace the original
error radius around the same frozen native reference. Source:
`review/flat_spectrum.md`, *Short-window discrepancy of squared gradients*. -/
theorem abs_divisionUniformPhaseVelocity_sub_reference_le_of_interval_squares
    (w : Weights 8 16 4) {p L : ℕ} (hp : 0 < p) (hL : 0 < L)
    (batch : ℕ → List (Fin 9312)) (hper : Function.Periodic batch p)
    (i : Coordinate 8 16 4) (D : ℝ) :
    let g (t : ℕ) := divisionBatchGradient CapriMini.epsilon w (batch t) i
    let S := cycleMean p (fun t => g t ^ 2)
    let E := (1 - (49 / 50 : ℝ)) * D / (1 - (49 / 50 : ℝ) ^ L)
    0 < S → (∀ start n, n ≤ L → |∑ j ∈ range n, (g (start + j) ^ 2 - S)| ≤ D) →
    |divisionMixedPhaseVelocity w batch (divisionUniformPhasePlan p) i -
        (divisionRMSPhaseReference w p batch i).1| ≤
      min (divisionRMSPhaseReference w p batch i).2
        ((17 / 10) * (E / √S) / (√S + 1 / 100000000)) := by
  dsimp only
  intro hS hD
  apply le_min (abs_divisionUniformPhaseVelocity_sub_reference_le w hp batch hper i)
  let g (t : ℕ) := divisionBatchGradient CapriMini.epsilon w (batch t) i
  let G := cycleMean p g
  let S := cycleMean p (fun k => g k ^ 2)
  let R := √S + 1 / 100000000
  let mean := cycleMean p (divisionFrozenCycleDirection w p batch i)
  rw [divisionMixedPhaseVelocity_uniform w hp batch i]
  change |-(w i / 100) - mean - (-(w i / 100) - G / R)| ≤ _
  rw [show -(w i / 100) - mean - (-(w i / 100) - G / R) = -(mean - G / R) by ring, abs_neg]
  unfold mean divisionFrozenCycleDirection
  rw [show (98 / 100 : ℝ) = 49 / 50 by norm_num]
  exact abs_cycleMean_periodicDirection_sub_rms_le_of_interval_squares hp hL
    (hper.comp (fun b => divisionBatchGradient CapriMini.epsilon w b i))
    (1 / 100000000) (by norm_num) D hS hD

/-- The RMS reference is independent of the epoch chosen as the origin
of the periodic gradients. -/
theorem divisionRMSPhaseReference_shift (w : Weights 8 16 4) {p : ℕ}
    {batch : ℕ → List (Fin 9312)} (hper : Function.Periodic batch p)
    (start : ℕ) (i : Coordinate 8 16 4) :
    divisionRMSPhaseReference w p (fun t => batch (start + t)) i =
      divisionRMSPhaseReference w p batch i := by
  let g (b : List (Fin 9312)) := divisionBatchGradient CapriMini.epsilon w b i
  have h₁ := cycleMean_shift (hper.comp g) start
  have h₂ := cycleMean_shift (hper.comp (fun b => g b ^ 2)) start
  dsimp only [g, Function.comp_def] at h₁ h₂
  simp only [divisionRMSPhaseReference, h₁, h₂]

/-- The RMS reference uses the same statistics for any positive periods
representing the same native batch tail. -/
theorem divisionRMSPhaseReference_eq_of_eventuallyEq (w : Weights 8 16 4) {p q : ℕ}
    {batch next : ℕ → List (Fin 9312)} (hp : 0 < p) (hq : 0 < q)
    (hper : Function.Periodic batch p) (hnext : Function.Periodic next q)
    (heq : batch =ᶠ[atTop] next) (i : Coordinate 8 16 4) :
    divisionRMSPhaseReference w p batch i = divisionRMSPhaseReference w q next i := by
  let g (b : List (Fin 9312)) := divisionBatchGradient CapriMini.epsilon w b i
  let g₂ (b : List (Fin 9312)) := g b ^ 2
  have h₁ := cycleMean_eq_of_eventuallyEq_periodic hp hq (hper.comp g) (hnext.comp g)
    (heq.mono fun _ h => congrArg g h)
  have h₂ := cycleMean_eq_of_eventuallyEq_periodic hp hq (hper.comp g₂) (hnext.comp g₂)
    (heq.mono fun _ h => congrArg g₂ h)
  dsimp only [g, g₂, Function.comp_def] at h₁ h₂
  simp only [divisionRMSPhaseReference, h₁, h₂]

example (w : Weights 8 16 4) (i : Coordinate 8 16 4) :=
  abs_divisionUniformPhaseVelocity_sub_reference_le w (p := 1) zero_lt_one (fun _ => [])
    (fun _ => rfl) i

end Transformer.Rotate90.CapriMicro
