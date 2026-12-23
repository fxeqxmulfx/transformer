module

public import Transformer.TwoBases.SelfFound.DynamicsLeader

/-!
# The largest first product wins

Source: the question whether product units find the two bases of `a / b + c` by themselves, for the
training of one unit; the loss is `modeLoss` of `DynamicsModes`.

`race_winner`: from an even start (`DynamicsEven`) without decay, the flow ends in a unit settled on
the place whose product was the largest at the start. The other places empty by `others_vanish`. The
unit does not empty as a whole (`limit_ne_zero`): while it is small, the pull `gain · s²` of the
labels on the leader exceeds the pull of its own size, which is of order `s⁵`. With decay the unit
may empty, and `others_vanish` is what remains true.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter MeasureTheory
open scoped Topology
open Transformer.Landscape.SaddleAvoidance

variable {mode : Type*} [Fintype mode] [DecidableEq mode] {gain decay : ℝ}
  {curve : ℝ → RoleWeights mode}

/-- An even unit without decay does not die: while the unit is small, the leader grows. -/
lemma limit_ne_zero (gain_pos : 0 < gain) (start : EvenStart (curve 0))
    (solves : IsTrainingFlow (modeLoss gain 0) curve)
    {leader : mode} (alive : 0 < ‖curve 0 (0, leader)‖)
    (ahead : ∀ other ≠ leader, ‖curve 0 (0, other)‖ < ‖curve 0 (0, leader)‖) :
    ¬ Tendsto curve atTop (𝓝 0) := by
  intro hzero
  have hleader : ∀ time, 0 ≤ time → ∀ other, ‖curve time (0, other)‖ ≤ ‖curve time (0, leader)‖ :=
    fun time htime other => by
      by_cases hother : other = leader
      · rw [hother]
      · by_cases hpos : 0 < ‖curve 0 (0, other)‖
        · exact (leader_stays gain_pos.le le_rfl start solves htime hpos (ahead other hother)).2.le
        · have h := (flow_size_pos_iff gain_pos.le le_rfl start solves htime other).not.2 hpos
          exact (not_lt.1 h).trans (norm_nonneg _)
  set count : ℝ := (Fintype.card mode : ℝ) with hcount
  have hsquare : ∀ time, 0 ≤ time →
      roleSquare (curve time) 0 ≤ count * ‖curve time (0, leader)‖ ^ 2 := fun time htime => by
    have h := Finset.sum_le_card_nsmul univ (fun other => ‖curve time (0, other)‖ ^ 2)
      (‖curve time (0, leader)‖ ^ 2)
      fun other _ => pow_le_pow_left₀ (norm_nonneg _) (hleader time htime other) 2
    rwa [nsmul_eq_mul, Finset.card_univ] at h
  have hsize : Tendsto (fun time => ‖curve time (0, leader)‖) atTop (𝓝 0) := by
    have h := ((PiLp.continuous_apply 2 (fun _ => ℂ) (0, leader)).norm.tendsto
      (0 : RoleWeights mode)).comp hzero
    rw [PiLp.zero_apply, norm_zero] at h
    exact h
  have hsmall : ∀ᶠ time in atTop, count ^ 2 * ‖curve time (0, leader)‖ ^ 3 < gain := by
    have h : Tendsto (fun time => count ^ 2 * ‖curve time (0, leader)‖ ^ 3) atTop
        (𝓝 (count ^ 2 * 0 ^ 3)) := (hsize.pow 3).const_mul _
    exact h.eventually (gt_mem_nhds (by simpa using gain_pos))
  obtain ⟨late, hlate⟩ := eventually_atTop.1 (hsmall.and (eventually_ge_atTop 0))
  have hlate0 : 0 ≤ late := (hlate late le_rfl).2
  have hgrows : ∀ time, late ≤ time →
      ‖curve late (0, leader)‖ ^ 2 ≤ ‖curve time (0, leader)‖ ^ 2 := by
    intro time htime
    refine monotoneOn_of_hasDerivWithinAt_nonneg (convex_Ici late)
      (fun point hpoint => (flow_size_hasDerivAt gain_pos.le start solves
        (hlate0.trans hpoint) leader).continuousAt.continuousWithinAt)
      (fun point hpoint => (flow_size_hasDerivAt gain_pos.le start solves
        (hlate0.trans (interior_subset hpoint)) leader).hasDerivWithinAt)
      (fun point hpoint => ?_) Set.self_mem_Ici htime htime
    have hpoint' : late ≤ point := interior_subset hpoint
    have hpoint0 := hlate0.trans hpoint'
    have h1 := (hlate point hpoint').1.le
    have h2 := hsquare point hpoint0
    have h3 : roleRate 0 (curve point) 0 ≤ count ^ 2 * ‖curve point (0, leader)‖ ^ 4 := by
      rw [roleRate, (flow_rate_even start solves hpoint0 _).1,
        (flow_rate_even start solves hpoint0 (0 + 2)).1, add_zero]
      calc roleSquare (curve point) 0 * roleSquare (curve point) 0 ≤
          (count * ‖curve point (0, leader)‖ ^ 2) * (count * ‖curve point (0, leader)‖ ^ 2) :=
            mul_self_le_mul_self (roleSquare_nonneg _ _) h2
        _ = _ := by ring
    have h4 := mul_le_mul_of_nonneg_right h3 (sq_nonneg ‖curve point (0, leader)‖)
    have h5 := mul_le_mul_of_nonneg_right h1 (pow_nonneg (norm_nonneg (curve point (0, leader))) 3)
    nlinarith
  have hpos := (flow_size_pos_iff gain_pos.le le_rfl start solves hlate0 leader).2 alive
  have hfinal := ge_of_tendsto (hsize.pow 2) (by
    filter_upwards [eventually_ge_atTop late] with time htime using hgrows time htime)
  have := pow_pos hpos 2
  norm_num at hfinal
  rw [hfinal] at hpos
  simp at hpos

/-- **The largest first product wins**: from an even start without decay the flow ends in a unit
settled on the place whose product was the largest at the start. -/
theorem race_winner (gain_pos : 0 < gain) (start : EvenStart (curve 0))
    (solves : IsTrainingFlow (modeLoss gain 0) curve)
    {leader : mode} (alive : 0 < ‖curve 0 (0, leader)‖)
    (ahead : ∀ other ≠ leader, ‖curve 0 (0, other)‖ < ‖curve 0 (0, leader)‖) :
    ∃ limit, Tendsto curve atTop (𝓝 limit) ∧ SettledOn gain 0 limit leader gain := by
  obtain ⟨limit, hcritical, hlimit, -, hsizes⟩ := flow_converges gain_pos.le le_rfl solves
  have hvanish := others_vanish gain_pos le_rfl start solves ahead hcritical hlimit
  have hnonzero : limit ≠ 0 := fun h => limit_ne_zero gain_pos start solves alive ahead (h ▸ hlimit)
  have halive : modeProduct limit leader ≠ 0 := fun hproduct => by
    have hsilent : ∀ other, modeProduct limit other = 0 := fun other => by
      by_cases hother : other = leader
      · rw [hother, hproduct]
      · simp [modeProduct, hvanish other hother 0]
    have hequal : ∀ role, roleSquare limit role = roleSquare limit 0 := fun role => by
      have h := hsizes rfl role 0
      have h2 : roleSquare (curve 0) role = roleSquare (curve 0) 0 := by
        simp only [roleSquare, start.even role]
      linarith
    have hzero : roleSquare limit 0 = 0 := by
      have h := sum_weights_gradient (gain := gain) (decay := 0) limit 0
      rw [hcritical] at h
      simp only [PiLp.zero_apply, mul_zero, Complex.zero_re, Finset.sum_const_zero, hsilent,
        zero_mul, add_zero, sub_zero, hequal 1, hequal 2] at h
      have h3 : roleSquare limit 0 ^ 3 = 0 := by rw [h]; ring
      exact pow_eq_zero_iff three_ne_zero |>.1 h3
    exact hnonzero (PiLp.ext fun place =>
      (roleSquare_eq_zero_iff limit place.1).1 ((hequal place.1).trans hzero) place.2)
  obtain ⟨amount, hamount, hoff, hproduct, hbalance⟩ := balance_of_one gain_pos le_rfl hcritical
    halive fun other hother => by simp [modeProduct, hvanish other hother 0]
  have hvalue : amount = gain := by
    have h := hbalance 0
    rw [zero_mul, add_zero, sq] at h
    exact mul_right_cancel₀ hamount.ne' h
  subst hvalue
  exact ⟨limit, hlimit, hoff, hproduct, by linarith, hbalance⟩

example : ∃ (curve : ℝ → RoleWeights (Fin 2)) (limit : RoleWeights (Fin 2)),
    Tendsto curve atTop (𝓝 limit) ∧ SettledOn 1 0 limit 0 1 := by
  obtain ⟨curve, hzero, hsolves⟩ := exists_flow (gain := 1) (decay := 0) one_pos.le le_rfl
    (WithLp.toLp 2 fun place => if place.2 = 0 then 1 else 1 / 2 : RoleWeights (Fin 2))
  exact ⟨curve, race_winner one_pos (hzero ▸ evenStart_example) hsolves (by rw [hzero]; simp)
    (by rw [hzero]; exact ahead_example)⟩

end Transformer.TwoBases.SelfFound
