module

public import Transformer.Rotate90.CapriNanoVersionTwo.AdditionVelocity
public import Transformer.Rotate90.CapriNanoVersionTwo.GradientVariation

/-!
# Gradient bounds that improve as a group grows

Source `experiments/capri_nano/gradient_average.md`, §3. The effective
derivative is bounded on the whole box. Applying this to the two test
motions bounds both the scaled individual partials and the signed
radial work uniformly over all training sets.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNanoVersionTwo

/-- Gradient average note, (6). Bound the effective derivative in the
operator norm for the product maximum norm. -/
theorem uniformEffectiveDerivative :
    ∃ bound : ℝ, 0 ≤ bound ∧ ∀ training : AdditionTraining, ∀ weight : AdditionWeights,
      ‖fderiv ℝ (additionMeanLoss training) (effectiveWeights additionOffset weight)‖ ≤
        bound := by
  let lower : AdditionDirections := fun _ _ => -1
  let upper : AdditionDirections := fun _ _ => 1
  have compact : IsCompact (Set.Icc lower upper) := isCompact_Icc
  have limits : ∀ training : AdditionTraining, ∃ limit : ℝ, ∀ weight : AdditionWeights,
      ‖fderiv ℝ (additionMeanLoss training) (effectiveWeights additionOffset weight)‖ ≤
        limit := by
    intro training
    have continuous := (additionMeanLossSmooth training).continuous_fderiv two_ne_zero
    obtain ⟨bound, estimate⟩ := compact.exists_bound_of_continuousOn continuous.continuousOn
    refine ⟨bound, fun weight => estimate _ ⟨?_, ?_⟩⟩
    · intro group channel
      exact (abs_le.mp (additionDirectionBound weight group channel)).1
    · intro group channel
      exact (abs_le.mp (additionDirectionBound weight group channel)).2
  choose limits estimates using limits
  obtain ⟨bound, estimate⟩ := (Set.finite_range limits).bddAbove
  refine ⟨max 0 bound, le_max_left _ _, ?_⟩
  intro training weight
  exact le_trans (estimates training weight)
    (le_trans (estimate (Set.mem_range_self training)) (le_max_right _ _))

/-- Gradient average note, (7). The raw gradient tested against a
single group motion is controlled by its normalized velocity. -/
theorem additionGroupActionBound :
    ∃ bound : ℝ, 0 ≤ bound ∧ ∀ training weight group motion,
      |∑ channel, gradient (additionLoss training) weight (group, channel) * motion channel| ≤
      bound * ‖groupVelocity (additionOffset group) (additionGroupRow weight group) motion‖ := by
  obtain ⟨bound, positive, estimate⟩ := uniformEffectiveDerivative
  refine ⟨bound, positive, ?_⟩
  intro training weight group motion
  rw [← additionRowMotionInner, additionGradientAction, ← Real.norm_eq_abs]
  apply le_trans (ContinuousLinearMap.le_opNorm _ _)
  exact mul_le_mul (estimate training weight) (additionRowMotionBound weight group motion)
    (norm_nonneg _) positive

/-- Gradient average note, (8). The product of a partial derivative
with its group radius is bounded. The radial work, with cancellation
over the entire group, admits a factor of the radius squared. -/
theorem additionGradientProducts :
    ∃ bound : ℝ, 0 ≤ bound ∧ ∀ training weight group,
      (∀ channel, |gradient (additionLoss training) weight (group, channel) *
        additionRadius weight group| ≤ bound * 2) ∧
      |additionRadius weight group ^ 2 *
        ∑ channel, gradient (additionLoss training) weight (group, channel) *
          weight (group, channel)| ≤ bound * additionOffset group := by
  obtain ⟨bound, positive, estimate⟩ := additionGroupActionBound
  refine ⟨bound, positive, ?_⟩
  intro training weight group
  constructor
  · intro index
    have comparison := estimate training weight group
      (fun channel => if channel = index then additionRadius weight group else 0)
    have scaled := le_trans comparison
      (mul_le_mul_of_nonneg_left (additionCoordinateVelocity weight group index) positive)
    simpa only [mul_ite, mul_zero, Fintype.sum_ite_eq'] using scaled
  · have comparison := estimate training weight group
      (fun channel => additionRadius weight group ^ 2 * weight (group, channel))
    have scaled := le_trans comparison
      (mul_le_mul_of_nonneg_left (additionRadialVelocity weight group) positive)
    rw [Finset.mul_sum]
    simpa only [mul_left_comm (additionRadius weight group ^ 2)] using scaled

/-- Gradient average note, (8). Each raw coordinate times its own
gradient stays bounded uniformly in time and over all training sets. -/
theorem additionCoordinateProduct :
    ∃ bound : ℝ, ∀ training (weight : AdditionWeights) index,
      ‖weight index‖ * ‖gradient (additionLoss training) weight index‖ ≤ bound := by
  obtain ⟨bound, _, coordinates⟩ := additionGradientProducts
  refine ⟨bound * 2, ?_⟩
  intro training weight index
  obtain ⟨group, channel⟩ := index
  have radius := additionRadiusPositive weight group
  have control := additionDirectionBound weight group channel
  change |weight (group, channel) / additionRadius weight group| ≤ 1 at control
  rw [abs_div, abs_of_pos radius, div_le_one radius] at control
  have scaled := (coordinates training weight group).1 channel
  rw [abs_mul, abs_of_pos radius] at scaled
  rw [Real.norm_eq_abs, Real.norm_eq_abs, mul_comm]
  exact le_trans (mul_le_mul_of_nonneg_left control (abs_nonneg _)) scaled

/-- Gradient average note, §4. One epoch is a deterministic full
gradient update with step size one. -/
noncomputable def additionIterate (training : AdditionTraining) (initial : AdditionWeights) :
    ℕ → AdditionWeights
  | 0 => initial
  | epoch + 1 =>
    let weight := additionIterate training initial epoch
    weight - gradient (additionLoss training) weight

/-- Gradient average note, §4. The gradient at the state before the update. -/
noncomputable def additionGradient (training : AdditionTraining) (initial : AdditionWeights)
    (epoch : ℕ) : AdditionWeights :=
  gradient (additionLoss training) (additionIterate training initial epoch)

open Filter
open scoped Topology

/-- Gradient average note, (9). The normalized addition dynamics always
satisfy the product hypothesis of the variation criterion. Only convergence
of the successive differences remains to be shown. -/
theorem additionStationarityIffChanges (training : AdditionTraining)
    (initial : AdditionWeights) :
    Tendsto (additionGradient training initial) atTop (𝓝 0) ↔
    Tendsto (fun epoch => additionGradient training initial (epoch + 1) -
      additionGradient training initial epoch) atTop (𝓝 0) := by
  constructor
  · intro stationary
    simpa only [sub_self, Function.comp_apply] using
      (stationary.comp (tendsto_add_atTop_nat 1)).sub stationary
  intro changes
  obtain ⟨bound, bounded⟩ := additionCoordinateProduct
  have coordinates : Tendsto (fun epoch => (additionGradient training initial epoch).ofLp)
      atTop (𝓝 (0 : AdditionGroup × AdditionChannel → ℝ)) := by
    apply tendsto_pi_nhds.mpr
    intro index
    let weight := fun epoch => additionIterate training initial epoch index
    let component := fun epoch => additionGradient training initial epoch index
    have update : ∀ epoch, weight (epoch + 1) = weight epoch - component epoch := by
      intro epoch
      unfold weight component additionGradient
      rw [additionIterate, PiLp.sub_apply]
    have product : ∀ epoch, ‖weight epoch‖ * ‖component epoch‖ ≤ bound :=
      fun epoch => bounded training (additionIterate training initial epoch) index
    apply (stationarityIffGradientChangesVanish update product).mpr
    exact ((PiLp.continuous_apply 2 (fun _ : AdditionGroup × AdditionChannel => ℝ)
      index).tendsto 0).comp changes
  exact ((PiLp.continuous_toLp 2 (fun _ : AdditionGroup × AdditionChannel => ℝ)).tendsto 0).comp
    coordinates

/-- Gradient average note, §4 after (9). Any finite gradient limit
must be zero, without a boundedness assumption on the weights. -/
theorem additionGradientLimit (training : AdditionTraining) (initial : AdditionWeights) :
    (∃ limit, Tendsto (additionGradient training initial) atTop (𝓝 limit)) ↔
      Tendsto (additionGradient training initial) atTop (𝓝 0) := by
  refine ⟨?_, fun stationary => ⟨0, stationary⟩⟩
  rintro ⟨limit, converges⟩
  apply (additionStationarityIffChanges training initial).mpr
  simpa only [sub_self, Function.comp_apply] using
    (converges.comp (tendsto_add_atTop_nat 1)).sub converges

end Transformer.Rotate90.CapriNanoVersionTwo
