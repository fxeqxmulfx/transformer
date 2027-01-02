module

public import Transformer.Rotate90.CapriNanoVersionTwo.FixedRate
public import Mathlib.Order.Filter.Finite

/-!
# Score changes over fixed windows of the original training rule

Source `experiments/capri_nano/solution_set.md`, §4, equations (6)–(8).
Each comparison specifies the input and one wrong class. The weights
may be unbounded. Vanishing gradients suffice for all the score
differences over a fixed number of steps to vanish together.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNanoVersionTwo

open Filter
open scoped NNReal Topology

/-- Solution set note, (1). Each rival differs from the correct sum. -/
abbrev AdditionComparison :=
  {pair : AdditionPair × AdditionToken // pair.2 ≠ pair.1.1 + pair.1.2}

/-- Solution set note, (1). Margin for one specified rival at the
raw parameter vector of the tied network. -/
noncomputable def additionComparisonMargin (comparison : AdditionComparison)
    (weight : AdditionWeights) : ℝ :=
  let row := comparison.val.1
  let directions := effectiveWeights additionOffset weight
  additionScore row (row.1 + row.2) directions -
    additionScore row comparison.val.2 directions

/-- Solution set note, (6). Each individual difference of logits is
globally Lipschitz on the full parameter space. -/
theorem additionComparisonLipschitz (comparison : AdditionComparison) :
    ∃ bound : ℝ≥0, LipschitzWith bound (additionComparisonMargin comparison) := by
  let row := comparison.val.1
  let gap := fun table => additionScore row (row.1 + row.2) table -
    additionScore row comparison.val.2 table
  have smooth : ContDiff ℝ 2 gap :=
    (additionScoreSmooth row (row.1 + row.2)).sub (additionScoreSmooth row comparison.val.2)
  obtain ⟨_, bound, _, _, estimate, _⟩ :=
    normalizedObjectiveSmoothness additionOffsetPositive smooth
  refine ⟨bound, lipschitzWith_of_nnNorm_fderiv_le
    ((smooth.comp additionNormalizationSmooth).differentiable two_ne_zero) ?_⟩
  intro weight
  have atWeight := estimate weight
  rw [gradient, LinearIsometryEquiv.norm_map] at atWeight
  exact NNReal.coe_le_coe.mp atWeight

variable {Space : Type*} [NormedAddCommGroup Space]

/-- Solution set note, (7). Vanishing steps give vanishing motion over
every fixed finite lag. This uses no convergence of the positions. -/
theorem fixedLagMotion {trajectory : ℕ → Space}
    (small : Tendsto (fun epoch => trajectory (epoch + 1) - trajectory epoch) atTop (𝓝 0))
    (lag : ℕ) :
    Tendsto (fun epoch => trajectory (epoch + lag) - trajectory epoch) atTop (𝓝 0) := by
  induction lag with
  | zero =>
    simp only [Nat.add_zero, sub_self]
    exact tendsto_const_nhds
  | succ lag previous =>
    have step := small.comp (tendsto_add_atTop_nat lag)
    have combined := step.add previous
    rw [zero_add] at combined
    refine combined.congr' (Eventually.of_forall fun epoch => ?_)
    simp only [Function.comp_apply, Nat.add_succ, sub_add_sub_cancel]

example : Tendsto (fun epoch : ℕ => ((fun _ => (2 : ℝ)) (epoch + 7)) - 2) atTop (𝓝 0) := by
  apply fixedLagMotion (trajectory := fun _ => (2 : ℝ)) _ 7
  simp only [sub_self]
  exact tendsto_const_nhds

/-- Solution set note, (7). Apply a global Lipschitz estimate after
taking any fixed lag. -/
theorem fixedLagObservation {trajectory : ℕ → Space} {observable : Space → ℝ}
    {bound : ℝ≥0} (controlled : LipschitzWith bound observable)
    (small : Tendsto (fun epoch => trajectory (epoch + 1) - trajectory epoch) atTop (𝓝 0))
    (lag : ℕ) :
    Tendsto (fun epoch => observable (trajectory (epoch + lag)) -
      observable (trajectory epoch)) atTop (𝓝 0) := by
  have limit := (fixedLagMotion small lag).norm.const_mul (bound : ℝ)
  rw [norm_zero, mul_zero] at limit
  refine squeeze_zero_norm (fun epoch => ?_) limit
  have estimate := controlled.dist_le_mul (trajectory (epoch + lag)) (trajectory epoch)
  rw [dist_eq_norm_sub, dist_eq_norm_sub] at estimate
  exact estimate

example : Tendsto (fun epoch : ℕ => id ((fun _ => (2 : ℝ)) (epoch + 3)) - id 2)
    atTop (𝓝 0) := by
  apply fixedLagObservation (trajectory := fun _ => (2 : ℝ)) LipschitzWith.id _ 3
  simp only [sub_self]
  exact tendsto_const_nhds

/-- Solution set note, (8). At any fixed rate the vanishing gradient
alone implies slow variation of every comparison. -/
theorem additionStationaryVariation {rate : ℝ} {training : AdditionTraining}
    {initial : AdditionWeights}
    (limit : Tendsto (additionFixedGradient rate training initial) atTop (𝓝 0)) :
    let trajectory := additionFixedIterate rate training initial
    ∀ comparison lag, Tendsto (fun epoch =>
      additionComparisonMargin comparison (trajectory (epoch + lag)) -
      additionComparisonMargin comparison (trajectory epoch)) atTop (𝓝 0) := by
  intro trajectory
  have motion : Tendsto (fun epoch => trajectory (epoch + 1) - trajectory epoch)
      atTop (𝓝 0) := by
    have scaled := (limit.const_smul rate).neg
    rw [smul_zero, neg_zero] at scaled
    refine scaled.congr' (Eventually.of_forall fun epoch => ?_)
    dsimp only [trajectory, additionFixedGradient]
    rw [additionFixedIterate, sub_sub_cancel_left]
  intro comparison lag
  obtain ⟨_, controlled⟩ := additionComparisonLipschitz comparison
  exact fixedLagObservation controlled motion lag

example (training : AdditionTraining) (initial : AdditionWeights) :
    ∃ rate : ℝ, 0 < rate ∧
      let trajectory := additionFixedIterate rate training initial
      ∀ comparison lag, Tendsto (fun epoch =>
        additionComparisonMargin comparison (trajectory (epoch + lag)) -
        additionComparisonMargin comparison (trajectory epoch)) atTop (𝓝 0) := by
  obtain ⟨rate, step, result⟩ := additionSmallRateStationarity
  exact ⟨rate, step, additionStationaryVariation (result rate step le_rfl training initial).2.2.2.2⟩

/-- Solution set note, (8). The same rate and original training sequence
give vanishing gradient and vanishing margin variation on every fixed
window, for every training list and every initialization. -/
theorem additionSmallRateVariation :
    ∃ threshold : ℝ, 0 < threshold ∧ ∀ rate : ℝ, 0 < rate → rate ≤ threshold →
      ∀ training initial,
        let trajectory := additionFixedIterate rate training initial
        Tendsto (additionFixedGradient rate training initial) atTop (𝓝 0) ∧
        ∀ comparison lag, Tendsto (fun epoch =>
          additionComparisonMargin comparison (trajectory (epoch + lag)) -
          additionComparisonMargin comparison (trajectory epoch)) atTop (𝓝 0) := by
  obtain ⟨threshold, positive, stationarity⟩ := additionSmallRateStationarity
  refine ⟨threshold, positive, ?_⟩
  intro rate step small training initial trajectory
  have limit := (stationarity rate step small training initial).2.2.2.2
  exact ⟨limit, additionStationaryVariation limit⟩

end Transformer.Rotate90.CapriNanoVersionTwo
