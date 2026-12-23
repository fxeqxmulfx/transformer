module

public import Mathlib.Probability.Distributions.Gaussian.Real
public import Transformer.Grokking.Protocol.AdamConvergence.PartialLyapunov

/-!
# The energy of a partially decayed AdamW and the law of its start

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `adamw`, `Layout` and the initialization,
which `experiments/capri_milli_v3` shares; `review/flat_spectrum.md`, items WD13 and WD17, for the
penalty. The program starts the table and the matrices, which it decays, from independent centered
Gaussians, and the gains of SSMax and the offsets of LeRoPE, which it does not decay, from ones and
zeros.

`energy` is the function that the update lowers: the loss and `ε` times the penalties of the decayed
coordinates. It is `partialPenalizedLoss` (`energy_eq_partialPenalizedLoss`), and it is continuous
at the points whose decayed coordinates are in the open box of the decay (`continuousAt_energy`). On
that box the penalties are not negative, so the energy is at least the loss (`loss_le_energy`).
`initialLaw` is the law of the start, a probability measure (`isProbabilityMeasure_initialLaw`).
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Filter Topology MeasureTheory ProbabilityTheory
open Transformer.Grokking.FlatSpectrum.Training (adamPenalty adamPenalty_lower)

variable {ι : Type*} [Fintype ι]

/-- The energy that AdamW lowers: the loss and `ε` times the penalty of the decayed coordinates. -/
noncomputable def energy (loss : EuclideanSpace ℝ ι → ℝ) (decays : ι → Bool) (eps decay : ℝ)
    (point : EuclideanSpace ℝ ι) : ℝ :=
  loss point + eps * ∑ i, if decays i then adamPenalty decay (point i) else 0

/-- The law of Capri-Initialization v1: independent centered Gaussians on the decayed coordinates,
fixed numbers on the others (gains one, offsets zero). -/
noncomputable def initialLaw (decays : ι → Bool) (variance : ι → NNReal) (fixed : ι → ℝ) :
    Measure (ι → ℝ) :=
  Measure.pi fun i => if decays i then gaussianReal 0 (variance i) else Measure.dirac (fixed i)

variable {loss : EuclideanSpace ℝ ι → ℝ} {decays : ι → Bool} {eps decay : ℝ}

/-- The energy is the Lyapunov function of the partially decayed AdamW. -/
theorem energy_eq_partialPenalizedLoss (loss : EuclideanSpace ℝ ι → ℝ) (decays : ι → Bool)
    (eps decay : ℝ) : energy loss decays eps decay = partialPenalizedLoss loss eps decay decays :=
  rfl

/-- **The energy is continuous where the decayed coordinates are in the open box of the decay.** -/
theorem continuousAt_energy {point : EuclideanSpace ℝ ι} (continuous : ContinuousAt loss point)
    (eps : ℝ) (decay_pos : 0 < decay)
    (inside : ∀ i, decays i → decay * |point i| < 1) :
    ContinuousAt (energy loss decays eps decay) point :=
  continuous.add (continuousAt_const.mul (tendsto_finsetSum _ fun coordinate _ =>
    ContinuousAt.comp (f := fun nearby : EuclideanSpace ℝ ι => nearby coordinate)
      (hasDerivAt_partialPenalty (decays := decays) decay_pos (inside coordinate)).continuousAt
      (PiLp.continuous_apply 2 (fun _ => ℝ) coordinate).continuousAt))

/-- **The energy is at least the loss** in the open box of the decay. -/
theorem loss_le_energy (eps_nonneg : 0 ≤ eps) (decay_pos : 0 < decay) {point : EuclideanSpace ℝ ι}
    (inside : ∀ i, decays i → decay * |point i| < 1) :
    loss point ≤ energy loss decays eps decay point := by
  refine le_add_of_nonneg_right (mul_nonneg eps_nonneg (Finset.sum_nonneg fun coordinate _ => ?_))
  split_ifs with decayed
  · exact le_trans (by positivity) (adamPenalty_lower decay_pos (inside coordinate decayed))
  · exact le_rfl

/-- The law of the start is a probability measure. -/
theorem isProbabilityMeasure_initialLaw (decays : ι → Bool) (variance : ι → NNReal)
    (fixed : ι → ℝ) : IsProbabilityMeasure (initialLaw decays variance fixed) := by
  have each : ∀ coordinate, IsProbabilityMeasure (if decays coordinate then
      gaussianReal 0 (variance coordinate) else Measure.dirac (fixed coordinate)) :=
    fun coordinate => by split_ifs <;> infer_instance
  exact Measure.pi.instIsProbabilityMeasure _

/-! The witnesses: the loss `(x₀ x₁ - 1)²` at the origin, with the first of the two coordinates
decayed, and the start with a standard Gaussian and the number `1`. -/

example := energy_eq_partialPenalizedLoss (fun point : EuclideanSpace ℝ (Fin 2) =>
  (point 0 * point 1 - 1) ^ 2) (fun index => index = 0) 1 1

example := continuousAt_energy (decays := fun index : Fin 2 => index = 0) (decay := 1)
  (analyticAt_product_loss 0).continuousAt 1 one_pos (by simp)

example := loss_le_energy (loss := fun point : EuclideanSpace ℝ (Fin 2) =>
  (point 0 * point 1 - 1) ^ 2) (decays := fun index => index = 0) (eps := 1) (decay := 1)
  (point := 0) zero_le_one one_pos (by simp)

example := isProbabilityMeasure_initialLaw (fun index : Fin 2 => index = 0) (fun _ => 1) 1

end Transformer.Grokking.Protocol.AdamConvergence
