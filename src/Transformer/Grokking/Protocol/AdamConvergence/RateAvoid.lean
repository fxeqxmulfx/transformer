module

public import Transformer.Grokking.Protocol.AdamConvergence.RateTail

/-!
# At a rest point of AdamW the curvature lies in a window that the constants fix

Source: arXiv:1710.07406 (Lee et al.), §4, for AdamW with both moments, the bias correction, the
warmup and the decay of some of the coordinates (`experiments/capri_milli_v2/capri_milli_v2.cu`,
`adamw`, the trainer that `experiments/capri_milli_v3` shares); `review/flat_spectrum.md`, item
WD17. This is a necessary condition on the learning rate.

Take a run at any update, and any state at that update. For almost every state (Lebesgue, in the
parameters and both moments), if the parameters of the continued run converge to `limit`, then the
derivative `H` of the gradient at `limit` satisfies, for every direction `d`,

`-∑ decay (|g| + ε)² / ε · d² ≤ ⟨H d, d⟩ ≤ ∑ flipWeight · d²`  (`ae_curvature_of_tendsto`).

The lower bound is the second-order condition of the penalized loss, whatever the rate. The upper
bound is proportional to `1 / rate`: above it the run overshoots by more than it had
(`exists_flipping_mode`). There is no bound on the rate among the hypotheses, because an update is a
nonsingular map of the states at every rate (`quasiMeasurePreserving_stateStep`).

What it does not say.

* It is not a statement about one run. The states that runs from zero moments reach at an update
  form a null set of the space of states, so a given run, and even almost every start with zero
  moments, may be exceptional; the statement covers a run whose state at some update has been
  perturbed by a random vector with a density. In one coordinate `RateStart` treats the run from
  zero moments itself.
* It does not say that a run converges, nor that a point in the window attracts.
* The window can be checked on given weights: it asks for the largest eigenvalue of the Hessian of
  the loss scaled by the diagonal of `flipWeight`. No weights of the network are checked here.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Filter Topology Metric MeasureTheory

variable {ι : Type*} [Fintype ι] {hyper : Hyper} {decays : ι → Bool} {field : (ι → ℝ) → ι → ℝ}

/-- The points at which the linear part of an update has a mode with a factor of modulus above
one. -/
def unstablePoints (hyper : Hyper) (decays : ι → Bool) (field : (ι → ℝ) → ι → ℝ) : Set (ι → ℝ) :=
  {point | ∃ derivative, HasStrictFDerivAt field derivative point ∧ ∃ factor : ℝ, 1 < |factor| ∧
    ∃ mode ≠ (0 : MomentSpace ι), linearUpdate hyper (coordinateDecay hyper.decay decays)
      (field point) derivative mode = factor • mode}

/-- **Almost no state leads to an unstable rest point**, at any rate. -/
theorem ae_not_tendsto_unstablePoints (steady : SteadyHyper hyper) (continuous : Continuous field)
    (decays : ι → Bool) (start : ℕ) :
    ∀ᵐ triple : MomentSpace ι, (∀ i, 0 ≤ triple.2.2 i) →
      ∀ limit ∈ unstablePoints hyper decays field, ¬Tendsto (fun count =>
        (adamTail hyper decays field start (stateOf triple) count).params) atTop (𝓝 limit) := by
  have local_null (point : ι → ℝ) (unstable : point ∈ unstablePoints hyper decays field) :
      ∃ radius > 0, ∃ late : ℕ, ∀ start ≥ late, volume (stayStates hyper
        (coordinateDecay hyper.decay decays) field start (restState field point) radius) = 0 := by
    obtain ⟨derivative, strict, factor, factor_gt, mode, nonzero, stretched⟩ := unstable
    exact exists_stay_null steady continuous strict factor_gt nonzero stretched
  choose! radius radius_pos late null using local_null
  have rest_continuous : Continuous (restState field) :=
    continuous_id.prodMk (continuous.prodMk (continuous_pi fun i =>
      ((continuous_apply i).comp continuous).abs))
  obtain ⟨centers, inside, countable, covers⟩ := TopologicalSpace.countable_cover_nhdsWithin
    (f := fun point => restState field ⁻¹' ball (restState field point) (radius point))
    (s := unstablePoints hyper decays field) fun point unstable =>
      mem_nhdsWithin_of_mem_nhds (rest_continuous.continuousAt.preimage_mem_nhds
        (ball_mem_nhds _ (radius_pos point unstable)))
  have away : ∀ᵐ triple : MomentSpace ι, ∀ point ∈ centers, ∀ count : ℕ,
      late point ≤ start + count →
      tripleOf (adamTail hyper decays field start (stateOf triple) count) ∉
        {other : MomentSpace ι | (∀ i, 0 ≤ other.2.2 i) ∧ rootsOf other ∈ stayStates hyper
          (coordinateDecay hyper.decay decays) field (start + count) (restState field point)
            (radius point)} := by
    refine (ae_ball_iff countable).2 fun point member => ae_all_iff.2 fun count => ?_
    by_cases after : late point ≤ start + count
    · have zero := (quasiMeasurePreserving_tail (decays := decays) steady continuous.measurable
        start count).preimage_null (volume_rootsOf_preimage (null point (inside member) _ after))
      filter_upwards [compl_mem_ae_iff.2 zero] with triple outside _ using outside
    · exact Eventually.of_forall fun triple holds => absurd holds after
  filter_upwards [away] with triple outside nonneg limit unstable tends
  obtain ⟨point, member, near⟩ := Set.mem_iUnion₂.1 (covers unstable)
  have states := tendsto_rootsOf_tail steady continuous start (stateOf triple) tends
  obtain ⟨entered, stays⟩ := eventually_atTop.1 (states.eventually (isOpen_ball.mem_nhds near))
  refine outside point member (max entered (late point))
    ((le_max_right _ _).trans (Nat.le_add_left _ _))
    ⟨adamTail_second_nonneg steady start nonneg _, fun count => ?_⟩
  rw [rootsOf_tail steady start nonneg]
  exact ball_subset_closedBall (stays _ ((le_max_left _ _).trans (Nat.le_add_right _ _)))

/-- **The curvature at a rest point lies in a window** (a necessary condition on the rate). For
almost every state at any update, if the parameters of the continued run of AdamW converge to
`limit`, and the gradient field has there a strict derivative `H` that is symmetric, then for every
direction `d`

`-∑ decay (|g| + ε)² / ε · d² ≤ ⟨H d, d⟩ ≤ ∑ flipWeight · d²`,

where `flipWeight = (2 - rate · decay) / (rate (a₁ / s - |g| a₂ / s²))`, `s = |g| + ε` and
`aₖ = (1 - βₖ) / (1 + βₖ)`. The rate may be any with `rate · decay < 1`. -/
theorem ae_curvature_of_tendsto (steady : SteadyHyper hyper) (continuous : Continuous field)
    (decays : ι → Bool) (start : ℕ) :
    ∀ᵐ triple : MomentSpace ι, (∀ i, 0 ≤ triple.2.2 i) →
      ∀ (limit : ι → ℝ) (derivative : (ι → ℝ) →L[ℝ] ι → ℝ),
      HasStrictFDerivAt field derivative limit →
      (∀ first second : ι → ℝ,
        ∑ i, derivative first i * second i = ∑ i, first i * derivative second i) →
      Tendsto (fun count => (adamTail hyper decays field start (stateOf triple) count).params) atTop
        (𝓝 limit) → ∀ direction : ι → ℝ,
      -∑ i, coordinateDecay hyper.decay decays i *
          ((|field limit i| + hyper.eps) ^ 2 / hyper.eps) * direction i ^ 2 ≤
        ∑ i, derivative direction i * direction i ∧
      ∑ i, derivative direction i * direction i ≤
        ∑ i, flipWeight hyper (coordinateDecay hyper.decay decays i) (field limit i) *
          direction i ^ 2 := by
  filter_upwards [ae_not_tendsto_unstablePoints steady continuous decays start] with triple avoids
    nonneg limit derivative strict symmetric tends direction
  have shrinks (i : ι) : hyper.rate * coordinateDecay hyper.decay decays i ≤ 1 :=
    (mul_le_mul_of_nonneg_left (coordinateDecay_le steady.decay_nonneg decays i)
      steady.rate_pos.le).trans steady.shrinks.le
  constructor
  · by_contra! falls
    obtain ⟨factor, above, mode, nonzero, stretched⟩ := exists_drifting_mode steady
      (coordinateDecay_nonneg steady.decay_nonneg decays) symmetric (lt_neg_iff_add_neg.1 falls)
    exact avoids nonneg limit ⟨derivative, strict, factor, above.trans_le (le_abs_self _), mode,
      nonzero, stretched⟩ tends
  · by_contra! steep
    obtain ⟨factor, below, mode, nonzero, stretched⟩ :=
      exists_flipping_mode steady shrinks symmetric steep
    exact avoids nonneg limit ⟨derivative, strict, factor,
      by rw [abs_of_neg (by linarith)]; linarith, mode, nonzero, stretched⟩ tends

/-! The witnesses: the constants of the source on two coordinates with the gradient `x`, whose
curvature `1` is above the flip weights near `0`: almost no state leads to the minimum. -/

example := ae_not_tendsto_unstablePoints (field := fun point : Fin 2 → ℝ => point)
  steadyHyper_source continuous_id (fun _ => false) 3

example := ae_curvature_of_tendsto (field := fun point : Fin 2 → ℝ => point) steadyHyper_source
  continuous_id (fun index => index = 0) 3

end Transformer.Grokking.Protocol.AdamConvergence
