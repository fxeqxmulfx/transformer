import Mathlib.Probability.Distributions.Gaussian.Real
import Transformer.CapriMilli.V3.Division
import Transformer.Grokking.FlatSpectrum.Training.AdamPenalty
import Transformer.Grokking.Protocol.AdamConvergence.PartialDefs

open Filter Topology MeasureTheory ProbabilityTheory
open Transformer.Grokking.Protocol Transformer.Grokking.Protocol.AdamConvergence
open Transformer.Grokking.FlatSpectrum.Training (adamPenalty)

namespace RightTargets

variable {ι : Type*} [Fintype ι]

/-- The energy that AdamW lowers: the loss and `ε` times the penalty of the decayed coordinates. -/
noncomputable def energy (loss : EuclideanSpace ℝ ι → ℝ) (decays : ι → Bool) (eps decay : ℝ)
    (point : EuclideanSpace ℝ ι) : ℝ :=
  loss point + eps * ∑ i, if decays i then adamPenalty decay (point i) else 0

/-- **R3, a walled region keeps the run.** Let the energy be at least `barrier` on the frontier of a
compact region inside the decay box. Then for every small rate each run that starts inside the
region with energy at most `level < barrier` stays in the region and converges in it. -/
theorem target_region {loss : EuclideanSpace ℝ ι → ℝ}
    (analytic : ∀ point, AnalyticAt ℝ loss point) (decays : ι → Bool)
    {damping : EuclideanSpace ℝ ι → ι → ℝ}
    (damping_pos : ∀ point i, 0 < damping point i) (damping_le : ∀ point i, damping point i ≤ 1)
    (damping_decayed : ∀ point i, decays i → damping point i = 1)
    (damping_lipschitz : ∀ i, LocallyLipschitz fun point => damping point i)
    {beta1 beta2 eps decay : ℝ} (warmup : ℕ)
    (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1) (beta2_nonneg : 0 ≤ beta2)
    (beta2_lt : beta2 < 1) (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    {region : Set (EuclideanSpace ℝ ι)} (compact : IsCompact region)
    (inside : ∀ point ∈ region, ∀ i, decays i → decay * |point i| < 1)
    {level barrier : ℝ} (gap : level < barrier)
    (wall : ∀ point ∈ frontier region, barrier ≤ energy loss decays eps decay point) :
    let slope : (ι → ℝ) → ι → ℝ := fun point i => gradient loss (WithLp.toLp 2 point) i
    let field : (ι → ℝ) → ι → ℝ := fun point i =>
      damping (WithLp.toLp 2 point) i * slope point i
    ∃ rateBound > 0, ∀ rate, 0 < rate → rate < rateBound → ∀ start : ι → ℝ,
      WithLp.toLp 2 start ∈ region → energy loss decays eps decay (WithLp.toLp 2 start) ≤ level →
      let run := partialAdamRun ⟨rate, warmup, beta1, beta2, eps, decay⟩ decays field start
      (∀ step, WithLp.toLp 2 (run step).params ∈ region) ∧
      ∃ limit : ι → ℝ, WithLp.toLp 2 limit ∈ region ∧
        Tendsto (fun step => (run step).params) atTop (𝓝 limit) ∧
        ∀ i, if decays i then decay * limit i = -(slope limit i / (|slope limit i| + eps))
          else slope limit i = 0 := by
  sorry

/-- The law of Capri-Initialization v1: independent centered Gaussians on the decayed coordinates,
fixed numbers on the others (gains one, offsets zero). -/
noncomputable def initialLaw (decays : ι → Bool) (variance : ι → NNReal) (fixed : ι → ℝ) :
    Measure (ι → ℝ) :=
  Measure.pi fun i => if decays i then gaussianReal 0 (variance i) else Measure.dirac (fixed i)

/-- **R4, right starts have positive probability.** If some point of the interior of the region with
energy below `level` has the fixed values on the undecayed coordinates, the starts inside the region
below the level have positive probability. -/
theorem target_initialLaw_pos {loss : EuclideanSpace ℝ ι → ℝ} (continuous : Continuous loss)
    (decays : ι → Bool) {variance : ι → NNReal} (variance_pos : ∀ i, decays i → 0 < variance i)
    {fixed : ι → ℝ} {eps decay level : ℝ} (decay_pos : 0 < decay)
    {region : Set (EuclideanSpace ℝ ι)}
    (inside : ∀ point ∈ region, ∀ i, decays i → decay * |point i| < 1)
    {witness : EuclideanSpace ℝ ι} (interior_mem : witness ∈ interior region)
    (below : energy loss decays eps decay witness < level)
    (agrees : ∀ i, ¬ decays i → witness i = fixed i) :
    0 < initialLaw decays variance fixed {start | WithLp.toLp 2 start ∈ region ∧
      energy loss decays eps decay (WithLp.toLp 2 start) ≤ level} := by
  sorry

end RightTargets
