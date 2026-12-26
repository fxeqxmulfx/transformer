module

public import Transformer.CapriMilli.V3.StaysBox
public import Transformer.CapriMilli.V3.StaysDescent
public import Transformer.CapriMilli.V3.StaysEnergy

/-!
# Training keeps the right answers: the energy does not increase

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `adamw`, `wsd` and `finish_backward`, which
Capri-Milli v3 shares; `review/flat_spectrum.md`, items WD13 and WD17. The setting is that of
`StaysDescent`: an analytic loss, a damped gradient, the full batch at every update.

`exists_runEnergy_le`: choose the radius of the starts, the bound of the undecayed numbers and the
weight `κ > 0` of the memory. Then there is one bound for the rates such that for every schedule of
rates below it, for every start, and for every step up to which the undecayed numbers are at most
`bound`, the loss is at most the energy (`runEnergy`) and the energy is at most what it was at any
earlier step. The schedule may rise and fall, and may be `0`: warmup, constant part and
cooldown are all covered, from the first update on.

The bound of the rates is the least of `ε / (8 (L + 1))`, `κ (1 - ρ) / (P + 1)` and
`ε (1 - ρ) / (8 κ)`, with `ρ = max β₁ √β₂` and the constants `L` and `P` of `StaysDescent`, and of
the bound of `exists_rateBound_mem_coordinateBox`, below which the decayed numbers stay in their
box. The second and the third put `κ` into the window of `corrected_succ_le`. All of them are
positive for every analytic loss, and their least is not computed here for any network. But from
above: at the `ε = 10⁻⁸` of the recorded runs the first is below `1.3 · 10⁻⁹` for every loss, and
with `β = (0.9, 0.98)` and `κ = 1` the third is below `1.3 · 10⁻¹¹`. So the rates `0.003` and `0.01`
of these runs are far above the bound of this proof. That no larger bound would do is not said.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Grokking.Protocol.AdamConvergence

variable {ι : Type*} [Fintype ι] {loss : EuclideanSpace ℝ ι → ℝ}
  {damping : EuclideanSpace ℝ ι → ι → ℝ} {decays : ι → Bool}
  {beta1 beta2 eps decay startRadius weight : ℝ}

/-- **The energy of a run does not increase**, for every schedule of small rates, from the first
update on, for as long as the undecayed numbers are at most `bound`; and it is at least the loss.
The bound of the rates does not depend on the start or on the schedule. -/
theorem exists_runEnergy_le (analytic : ∀ point, AnalyticAt ℝ loss point)
    (damping_pos : ∀ point coordinate, 0 < damping point coordinate)
    (damping_le : ∀ point coordinate, damping point coordinate ≤ 1)
    (damping_decayed : ∀ point coordinate, decays coordinate → damping point coordinate = 1)
    (damping_lipschitz : ∀ coordinate, LocallyLipschitz fun point => damping point coordinate)
    (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1) (beta2_nonneg : 0 ≤ beta2)
    (beta2_lt : beta2 < 1) (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    (startRadius_lt : decay * startRadius < 1) (bound : ℝ) (weight_pos : 0 < weight) :
    ∃ rateBound > 0, ∀ rates : ℕ → ℝ, (∀ update, 0 ≤ rates update ∧ rates update ≤ rateBound) →
      ∀ path, IsMinibatchPath rates (coordinateDecay decay decays) beta1 beta2 eps
        (fun _ => dampedField loss damping) path →
      (∀ coordinate, decays coordinate → |path 0 coordinate| ≤ startRadius) →
      let energy := runEnergy loss eps decay decays (momentMemoryRatio beta1 beta2) weight
        (euclideanPath path)
      ∀ first last, first ≤ last →
        (∀ past ≤ last, ∀ coordinate, ¬ decays coordinate → |path past coordinate| ≤ bound) →
        loss (euclideanPath path last) ≤ energy last ∧ energy last ≤ energy first := by
  obtain ⟨radius, size, radius_lt, start_le, size_nonneg, room, bounded⟩ :=
    exists_partialRadius (decays := decays) (start := fun _ => max startRadius 0) analytic
      damping_lipschitz eps_pos decay_pos (fun _ _ => by
        rw [abs_of_nonneg (le_max_right _ _), mul_max_of_nonneg _ _ decay_pos.le, mul_zero]
        exact max_lt startRadius_lt one_pos) bound
  obtain ⟨smoothness, lipschitz⟩ := exists_lipschitzOnWith_dampedField analytic damping_lipschitz
    (isCompact_coordinateBox (partialRadii decays radius bound))
  obtain ⟨boxRate, boxRate_pos, stays⟩ := exists_rateBound_mem_coordinateBox decays beta1_nonneg
    beta1_lt beta2_nonneg beta2_lt eps_pos decay_pos lipschitz size_nonneg room bounded
  obtain ⟨perturbation, perturbation_nonneg, descentRate, descentRate_pos, descends⟩ :=
    exists_scheduled_descent analytic damping_pos damping_le damping_decayed damping_lipschitz
      beta1_nonneg beta1_lt beta2_nonneg beta2_lt eps_pos decay_pos radius_lt bound
  obtain ⟨ratio_nonneg, ratio_lt⟩ := momentMemoryRatio_mem beta1_nonneg beta1_lt beta2_lt
  set ratio := momentMemoryRatio beta1 beta2
  have forget : 0 < 1 - ratio := by linarith
  set top := min (min boxRate descentRate)
    (min (weight * (1 - ratio) / (perturbation + 1)) (eps * (1 - ratio) / (8 * weight)))
  have top_pos : 0 < top := by positivity
  have top_box : top ≤ boxRate := (min_le_left _ _).trans (min_le_left _ _)
  have top_descent : top ≤ descentRate := (min_le_left _ _).trans (min_le_right _ _)
  have memory_pays : perturbation * top ≤ weight * (1 - ratio) := by
    have scaled := (le_div_iff₀ (by positivity)).1
      ((min_le_right _ _).trans (min_le_left _ _) : top ≤ weight * (1 - ratio) / (perturbation + 1))
    nlinarith
  have length_pays : weight ≤ eps / 8 / top * (1 - ratio) := by
    have scaled := (le_div_iff₀ (by positivity)).1
      ((min_le_right _ _).trans (min_le_right _ _) : top ≤ eps * (1 - ratio) / (8 * weight))
    rw [div_mul_eq_mul_div, le_div_iff₀ top_pos]
    linarith
  refine ⟨top, top_pos, fun rates rates_mem path run near first last before free => ?_⟩
  have member := stays rates (fun update => ⟨(rates_mem update).1, (rates_mem update).2.trans
    top_box⟩) path run (fun coordinate decayed => (near coordinate decayed).trans
      ((le_max_left _ _).trans ((le_abs_self _).trans (start_le coordinate decayed)))) last free
  refine ⟨loss_le_runEnergy eps_pos.le decay_pos weight_pos.le
    (decay_mul_abs_lt_of_mem decay_pos.le radius_lt (member last le_rfl)), ?_⟩
  induction last, before using Nat.le_induction with
  | base => exact le_rfl
  | succ last _ previous =>
    refine le_trans ?_ (previous (fun past earlier => free past (earlier.trans (Nat.le_succ last)))
      fun past earlier => member past (earlier.trans (Nat.le_succ last)))
    exact corrected_succ_le ratio_nonneg ratio_lt (geometricMemory_nonneg ratio_nonneg _ _) le_rfl
      weight_pos.le memory_pays length_pays (descends rates path run top top_pos top_descent last
        (rates_mem _).1 (rates_mem _).2 member)

/-! The witness: the loss `‖x‖² / 2` on two numbers with `ε = 1`, of which the first has the
decay `1` and the second has the capped gradient and the bound `7`. -/

example := exists_runEnergy_le (ι := Fin 2) (beta1 := 9 / 10) (beta2 := 49 / 50) (eps := 1)
  (decay := 1) (startRadius := 1 / 2) (weight := 1) (decays := fun index => index = 0)
  analyticAt_half_mul_norm_sq
  (gradientCap_pos _ fun index => index = 1) (gradientCap_le_one _ _)
  (fun _ index first => gradientCap_of_not_capped _ _ (by simp_all))
  (locallyLipschitz_gradientCap analyticAt_half_mul_norm_sq _) (by norm_num) (by norm_num)
  (by norm_num) (by norm_num) one_pos one_pos (by norm_num) 7 one_pos

end Transformer.CapriMilli.V3
