module

public import Transformer.CapriMilli.V3.StaysRegion

/-!
# A walled region with holes, for any schedule of small rates

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `wsd`, `adamw`, `Layout` and
`finish_backward`, which `experiments/capri_milli_v3` shares; `review/flat_spectrum.md`, items WD13
and WD17, for the energy. The theorem is not in the source.

`scheduledAdamW_converges_or_escapes` is `partialAdamW_converges_or_escapes` for every schedule of
rates in `[0, rateBound]`: the program's warmup `t / warmup`, the constant part, and the cooldown to
the rate `0`. The two conclusions need different things. That the run is in the region after every
update needs only the wall and small rates. That it converges needs also rates that are at least
some `lowest > 0` in the end, as in `scheduledAdamW_converges`; a schedule that has reached the rate
`0` stops wherever it is.

As there, the condition is about the energy as a function of the weights, the bound of the rates
is positive and not computed, and an escape is not excluded when the wall has a hole.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Filter Topology
open Grokking.Protocol.AdamConvergence

variable {ι : Type*} [Fintype ι] {decays : ι → Bool} {beta1 beta2 eps decay : ℝ}
  {loss : EuclideanSpace ℝ ι → ℝ} {damping : EuclideanSpace ℝ ι → ι → ℝ}

/-- **A run with any schedule of small rates from a walled region with holes stays in it or leaves
it through a hole.** Let every point of the frontier of a compact region inside the decay box have
an energy of at least `barrier` or an undecayed number that has reached `bound`. For all rates in
`[0, rateBound]` a run that starts in the region with an energy of at most `level < barrier` either

* is in the region after every update, and converges in it to a point where the gradient of the
  energy is `0` if its rates are in the end at least some `lowest > 0`; or
* has a first update after which an undecayed number has reached `bound`, with every state before it
  in the region. This needs a hole: a point of the frontier with an energy below `barrier`. -/
theorem scheduledAdamW_converges_or_escapes (analytic : ∀ point, AnalyticAt ℝ loss point)
    (damping_pos : ∀ point coordinate, 0 < damping point coordinate)
    (damping_le : ∀ point coordinate, damping point coordinate ≤ 1)
    (damping_decayed : ∀ point coordinate, decays coordinate → damping point coordinate = 1)
    (damping_lipschitz : ∀ coordinate, LocallyLipschitz fun point => damping point coordinate)
    (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1) (beta2_nonneg : 0 ≤ beta2)
    (beta2_lt : beta2 < 1) (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    {region : Set (EuclideanSpace ℝ ι)} (compact : IsCompact region)
    (inside : ∀ point ∈ region, ∀ i, decays i → decay * |point i| < 1)
    {level barrier bound : ℝ} (gap : level < barrier)
    (wall : ∀ point ∈ frontier region, barrier ≤ energy loss decays eps decay point ∨
      ∃ i, ¬ decays i ∧ bound ≤ |point i|) :
    ∃ rateBound > 0, ∀ rates : ℕ → ℝ, (∀ update, 0 ≤ rates update ∧ rates update ≤ rateBound) →
      ∀ path, IsMinibatchPath rates (coordinateDecay decay decays) beta1 beta2 eps
        (fun _ => dampedField loss damping) path → euclideanPath path 0 ∈ region →
      energy loss decays eps decay (euclideanPath path 0) ≤ level →
      ((∀ step, euclideanPath path step ∈ region) ∧
        ∀ lowest > 0, (∀ᶠ update in atTop, lowest ≤ rates update) →
          ∃ limit ∈ region, Tendsto (euclideanPath path) atTop (𝓝 limit) ∧
            partialPenalizedGradient loss eps decay decays limit = 0) ∨
      (∃ step, (∃ i, ¬ decays i ∧ bound ≤ |path step i|) ∧
        ∀ past < step, euclideanPath path past ∈ region) ∧
        ∃ point ∈ frontier region, energy loss decays eps decay point < barrier ∧
          ∃ i, ¬ decays i ∧ bound ≤ |point i| := by
  classical
  obtain ⟨radius, extent, margin, -, radius_lt, margin_pos, around⟩ :=
    exists_box_around_region decay_pos compact inside
  obtain ⟨regionRate, regionRate_pos, stays⟩ := exists_rateBound_mem_of_crossings analytic
    damping_pos damping_le damping_decayed damping_lipschitz beta1_nonneg beta1_lt beta2_nonneg
      beta2_lt eps_pos decay_pos compact inside gap
  obtain ⟨limitRate, limitRate_pos, converges⟩ := scheduledAdamW_converges analytic damping_pos
    damping_le damping_decayed damping_lipschitz beta1_nonneg beta1_lt beta2_nonneg beta2_lt
      eps_pos decay_pos radius_lt (extent + 1)
  refine ⟨min regionRate limitRate, lt_min regionRate_pos limitRate_pos,
    fun rates rates_mem path run start_mem start_le => ?_⟩
  have member := stays rates (fun update => ⟨(rates_mem update).1,
    (rates_mem update).2.trans (min_le_left _ _)⟩) path run start_mem start_le
  have stay (always : ∀ step, euclideanPath path step ∈ region) :
      (∀ step, euclideanPath path step ∈ region) ∧
        ∀ lowest > 0, (∀ᶠ update in atTop, lowest ≤ rates update) →
          ∃ limit ∈ region, Tendsto (euclideanPath path) atTop (𝓝 limit) ∧
            partialPenalizedGradient loss eps decay decays limit = 0 := by
    refine ⟨always, fun lowest lowest_pos away => ?_⟩
    have boxed (step : ℕ) := around _ (always step) (euclideanPath path step)
      (by rw [dist_self]; exact margin_pos.le)
    obtain ⟨limit, tends, critical⟩ := (converges rates (fun update => ⟨(rates_mem update).1,
      (rates_mem update).2.trans (min_le_right _ _)⟩) lowest lowest_pos away path run
        fun coordinate decayed => by
          simpa [partialRadii, decayed] using boxed 0 coordinate).resolve_left
            fun ⟨step, coordinate, free, reached⟩ => by
              have small : |path step coordinate| ≤ partialRadii decays radius extent coordinate :=
                boxed step coordinate
              rw [partialRadii, ite_eq_right free] at small
              linarith
    have tends_point : Tendsto (euclideanPath path) atTop (𝓝 (WithLp.toLp 2 limit)) :=
      ((PiLp.continuous_toLp 2 _).tendsto limit).comp tends
    have limit_mem := compact.isClosed.mem_of_tendsto tends_point (Eventually.of_forall always)
    exact ⟨_, limit_mem, tends_point,
      (partialPenalizedGradient_eq_zero_iff eps_pos decay_pos (inside _ limit_mem)).2 critical⟩
  by_cases hole : ∃ point ∈ frontier region, energy loss decays eps decay point < barrier ∧
      ∃ i, ¬ decays i ∧ bound ≤ |point i|
  · by_cases escape : ∃ step, ∃ i, ¬ decays i ∧ bound ≤ |path step i|
    · refine .inr ⟨⟨Nat.find escape, Nat.find_spec escape, fun past earlier => ?_⟩, hole⟩
      refine member past fun older before point on_frontier between => ?_
      refine (wall point on_frontier).resolve_right fun ⟨coordinate, free, reached⟩ => ?_
      have small (step : ℕ) (step_lt : step < Nat.find escape) : |path step coordinate| < bound :=
        not_le.1 fun large => Nat.find_min escape step_lt ⟨coordinate, free, large⟩
      exact reached.not_gt (abs_lt_of_mem_segment between (small older (before.trans earlier))
        (small (older + 1) (lt_of_le_of_lt before earlier)))
    · push Not at escape
      refine .inl (stay fun step => member step fun past _ point on_frontier between => ?_)
      exact (wall point on_frontier).resolve_right fun ⟨coordinate, free, reached⟩ =>
        reached.not_gt (abs_lt_of_mem_segment between (escape past coordinate free)
          (escape (past + 1) coordinate free))
  · refine .inl (stay fun step => member step fun past _ point on_frontier _ => ?_)
    by_contra low
    exact hole ⟨point, on_frontier, not_le.1 low, (wall point on_frontier).resolve_left low⟩
/-! The witness: the loss `(x₀ x₁ - 1)²` with `ε = 1` and the decay `1` on the first of the two
coordinates, in the region below the energy `2` with `|x₁| ≤ 1`. The origin has the energy `1`. The
wall has holes, for example `(0, 1)`. -/

example := scheduledAdamW_converges_or_escapes (ι := Fin 2) (beta1 := 9 / 10) (beta2 := 49 / 50)
  (eps := 1) (decay := 1) (decays := fun index => index = 0) analyticAt_product_loss
  (gradientCap_pos _ fun index => index = 1) (gradientCap_le_one _ _)
  (fun _ index first => gradientCap_of_not_capped _ _ (by simp_all))
  (locallyLipschitz_gradientCap analyticAt_product_loss _) (by norm_num) (by norm_num)
  (by norm_num) (by norm_num) one_pos one_pos (level := 3 / 2) (barrier := 2) (bound := 1)
  (isCompact_levelRegion (floor := 0) (continuous_iff_continuousAt.2 fun point =>
    (analyticAt_product_loss point).continuousAt) one_pos one_pos (fun _ => sq_nonneg _) _ 1 2)
  (fun _ member => member.1) (by norm_num) fun _ member =>
    mem_frontier_levelRegion (floor := 0) (continuous_iff_continuousAt.2 fun point =>
      (analyticAt_product_loss point).continuousAt) one_pos one_pos (fun _ => sq_nonneg _) member

end Transformer.CapriMilli.V3
