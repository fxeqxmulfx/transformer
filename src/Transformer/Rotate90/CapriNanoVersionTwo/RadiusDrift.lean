module

public import Mathlib.Analysis.Asymptotics.SpecificAsymptotics
public import Mathlib.Analysis.Normed.Group.Real
public import Mathlib.Tactic.Abel
public import Mathlib.Tactic.Linarith
public import Mathlib.Tactic.LinearCombination
public import Mathlib.Tactic.NormNum

/-!
# Radial drift and the projected gradient of a converging group

Source: `experiments/capri_nano/normalized_limit.md`, equations (2)–(5).
In a normalized parameter group the raw radius can diverge. Cesàro
averaging the change of the radius times the raw weight removes this
difficulty. The lemmas use the squared radius and rescaled raw gradient,
prior to specializing to the real inner product in the network.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNanoVersionTwo

open Filter
open scoped Topology

variable {Space : Type*} [NormedAddCommGroup Space] [NormedSpace ℝ Space]

/-- Equation (3) of the normalized limit note. A limiting increment
determines the limiting ratio of the sequence to the epoch number. -/
theorem incrementSlope {trajectory : ℕ → Space} {increment : Space}
    (increments : Tendsto (fun epoch => trajectory (epoch + 1) - trajectory epoch)
      atTop (𝓝 increment)) :
    Tendsto (fun epoch : ℕ => (epoch : ℝ)⁻¹ • trajectory epoch) atTop (𝓝 increment) := by
  have average := increments.cesaro_smul
  simp only [Finset.sum_range_sub] at average
  have initial := (tendsto_inv_atTop_nhds_zero_nat (𝕜 := ℝ)).smul
    (tendsto_const_nhds (x := trajectory 0))
  simpa only [← smul_add, sub_add_cancel, zero_smul, add_zero] using average.add initial

example : Tendsto (fun epoch : ℕ => (epoch : ℝ)⁻¹ • ((epoch : ℝ) + 4)) atTop (𝓝 1) := by
  apply incrementSlope (trajectory := fun epoch => (epoch : ℝ) + 4)
  simp

/-- Equations (2) and (4) of the normalized limit note. The squared
radius times the remaining fraction equals the positive offset.
If the fraction and the work both converge, the squared radius has
vanishing increments and its square grows at twice the limiting work. -/
theorem radiusDriftLimit {squared fraction work : ℕ → ℝ} {offset remaining limit : ℝ}
    (positive : 0 < offset)
    (normalized : ∀ epoch, squared epoch * fraction epoch = offset)
    (radial : ∀ epoch, squared epoch * (squared (epoch + 1) - squared epoch) = work epoch)
    (fractions : Tendsto fraction atTop (𝓝 remaining))
    (works : Tendsto work atTop (𝓝 limit)) :
    Tendsto (fun epoch => squared (epoch + 1) - squared epoch) atTop (𝓝 0) ∧
    Tendsto (fun epoch : ℕ => (epoch : ℝ)⁻¹ * (squared epoch) ^ 2) atTop (𝓝 (2 * limit)) ∧
    0 ≤ limit := by
  have change : Tendsto (fun epoch => squared (epoch + 1) - squared epoch)
      atTop (𝓝 0) := by
    by_cases empty : remaining = 0
    · have identity : (fun epoch => squared (epoch + 1) - squared epoch) =
          fun epoch => work epoch * fraction epoch / offset := by
        funext epoch
        apply (eq_div_iff positive.ne').2
        rw [← radial epoch, ← normalized epoch]
        ring
      rw [identity]
      simpa [empty] using (works.mul fractions).div_const offset
    · have identity : squared = (fun _ => offset) / fraction := by
        funext epoch
        have nonzero : fraction epoch ≠ 0 := by
          intro vanishes
          have product := normalized epoch
          rw [vanishes, mul_zero] at product
          linarith
        exact (eq_div_iff nonzero).2 (normalized epoch)
      have converges : Tendsto squared atTop (𝓝 (offset / remaining)) := by
        rw [identity]
        exact tendsto_const_nhds.div fractions empty
      have next : Tendsto (fun epoch => squared (epoch + 1)) atTop (𝓝 (offset / remaining)) :=
        converges.comp (tendsto_add_atTop_nat 1)
      simpa only [sub_self] using next.sub converges
  have differences : Tendsto (fun epoch => squared (epoch + 1) ^ 2 - squared epoch ^ 2)
      atTop (𝓝 (2 * limit)) := by
    have identity : (fun epoch => squared (epoch + 1) ^ 2 - squared epoch ^ 2) =
        fun epoch => 2 * work epoch + (squared (epoch + 1) - squared epoch) ^ 2 := by
      funext epoch
      rw [← radial epoch]
      ring
    rw [identity]
    simpa using (works.const_mul 2).add (change.pow 2)
  have growth := incrementSlope (trajectory := fun epoch => squared epoch ^ 2) differences
  simp only [smul_eq_mul] at growth
  have nonnegative : 0 ≤ 2 * limit :=
    le_of_tendsto_of_tendsto' tendsto_const_nhds growth fun epoch => by positivity
  exact ⟨change, growth, by linarith⟩

example : Tendsto (fun epoch : ℕ => (epoch : ℝ)⁻¹ * (3 : ℝ) ^ 2)
    atTop (𝓝 (2 * 0)) := by
  exact (radiusDriftLimit (squared := fun _ => 3) (fraction := fun _ => 1 / 3)
    (work := fun _ => 0) (offset := 1) (by norm_num) (by intro epoch; norm_num)
    (by intro epoch; norm_num) tendsto_const_nhds tendsto_const_nhds).2.1

/-- Equation (5) of the normalized limit note. If the effective vectors
and rescaled gradients converge and the squared radius has vanishing
increments, the limiting rescaled gradient must be zero. -/
theorem rescaledGradientLimit {radius : ℕ → ℝ} {effective projected : ℕ → Space}
    {point force : Space} (positive : ∀ epoch, 0 < radius epoch)
    (update : ∀ epoch, (radius epoch ^ 2) • effective epoch -
      (radius epoch * radius (epoch + 1)) • effective (epoch + 1) = projected epoch)
    (change : Tendsto (fun epoch => radius (epoch + 1) ^ 2 - radius epoch ^ 2) atTop (𝓝 0))
    (positions : Tendsto effective atTop (𝓝 point))
    (forces : Tendsto projected atTop (𝓝 force)) : force = 0 := by
  have correction : Tendsto
      (fun epoch => radius (epoch + 1) * (radius (epoch + 1) - radius epoch))
      atTop (𝓝 0) := by
    have control := change.abs
    rw [abs_zero] at control
    refine squeeze_zero_norm (fun epoch => ?_) control
    have current := positive epoch
    have next := positive (epoch + 1)
    rw [Real.norm_eq_abs, pow_two, pow_two, mul_self_sub_mul_self, abs_mul, abs_mul,
      abs_of_pos next, abs_of_pos (show 0 < radius (epoch + 1) + radius epoch by positivity)]
    exact mul_le_mul_of_nonneg_right (le_add_of_nonneg_right current.le) (abs_nonneg _)
  let scaled := fun epoch => (radius epoch ^ 2) • effective epoch
  have forward : Tendsto (fun epoch => effective (epoch + 1)) atTop (𝓝 point) :=
    positions.comp (tendsto_add_atTop_nat 1)
  have identity : (fun epoch => scaled (epoch + 1) - scaled epoch) =
      fun epoch => (radius (epoch + 1) * (radius (epoch + 1) - radius epoch)) •
        effective (epoch + 1) - projected epoch := by
    funext epoch
    dsimp only [scaled]
    rw [← update epoch, mul_sub, mul_comm (radius (epoch + 1)) (radius epoch),
      sub_smul, pow_two, pow_two]
    abel
  have differences : Tendsto (fun epoch => scaled (epoch + 1) - scaled epoch)
      atTop (𝓝 (0 - force)) := by
    rw [identity]
    simpa only [zero_smul] using (correction.smul forward).sub forces
  have slope := incrementSlope differences
  have radial := incrementSlope (trajectory := fun epoch => radius epoch ^ 2) change
  have vanishes : Tendsto (fun epoch : ℕ => (epoch : ℝ)⁻¹ • scaled epoch) atTop (𝓝 0) := by
    simpa only [scaled, smul_smul, smul_eq_mul, zero_smul] using radial.smul positions
  exact (sub_eq_zero.mp (tendsto_nhds_unique slope vanishes)).symm

example : (0 : ℝ) = 0 := by
  apply rescaledGradientLimit (radius := fun _ => 2) (effective := fun _ => (1 : ℝ))
    (projected := fun _ => 0) (point := 1) (by intro epoch; norm_num)
  · intro epoch
    norm_num
  · simp
  · exact tendsto_const_nhds
  · exact tendsto_const_nhds

end Transformer.Rotate90.CapriNanoVersionTwo
