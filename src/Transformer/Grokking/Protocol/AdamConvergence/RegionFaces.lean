module

public import Transformer.Grokking.Protocol.AdamConvergence.RegionConvergence
public import Transformer.Grokking.Protocol.AdamConvergence.RegionLevel

/-!
# A walled region with holes: the run converges in it or leaves through a hole

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `adamw`, `Layout` and `finish_backward`,
which `experiments/capri_milli_v3` shares; `review/flat_spectrum.md`, items WD13 and WD17, for the
energy. The decay keeps the table and the matrices in a box, but nothing pulls back the offsets of
LeRoPE and the gains of SSMax. So a region of weights may have a wall of the energy everywhere but
where one of these undecayed coordinates has reached a number `bound`. A point of the frontier with
an energy below `barrier` is a hole of the wall, and it has such a coordinate.

`partialAdamW_converges_or_escapes`: for every small rate, a run that starts in the region below the
wall either stays in it and converges in it, or some undecayed coordinate reaches `bound`; the
second happens only if the wall has a hole, and all states before it are in the region. A complete
wall is the case without a hole, `partialAdamW_converges_in_region`.

The condition is about the energy as a function of the weights. The bound of the rate is positive
and does not depend on the start; it is not computed. That an escape does not happen is not shown
when there is a hole.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Filter Topology

variable {ι : Type*}

/-- A coordinate that is below `bound` at both ends of a segment is below it on the segment. -/
theorem abs_lt_of_mem_segment {first second point : EuclideanSpace ℝ ι} {bound : ℝ} {coordinate : ι}
    (between : point ∈ segment ℝ first second) (first_lt : |first coordinate| < bound)
    (second_lt : |second coordinate| < bound) : |point coordinate| < bound := by
  obtain ⟨left, right, left_nonneg, right_nonneg, total, rfl⟩ := between
  exact abs_lt.2 (convex_Ioo (-bound) bound (abs_lt.1 first_lt) (abs_lt.1 second_lt) left_nonneg
    right_nonneg total)

variable [Fintype ι]

/-- **A run from a walled region with holes converges in it or leaves through a hole.** Let every
point of the frontier of a compact region inside the decay box have an energy of at least `barrier`
or an undecayed coordinate that has reached `bound`. Then for every small rate each run that starts
in the region with energy at most `level < barrier` either stays in the region and converges in it,
to a point where the gradient of the energy is `0`, or has a first update after which an undecayed
coordinate has reached `bound`, with every state before it in the region. The second case needs a
hole: a point of the frontier with an energy below `barrier`. -/
theorem partialAdamW_converges_or_escapes {loss : EuclideanSpace ℝ ι → ℝ}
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
    {level barrier bound : ℝ} (gap : level < barrier)
    (wall : ∀ point ∈ frontier region, barrier ≤ energy loss decays eps decay point ∨
      ∃ i, ¬ decays i ∧ bound ≤ |point i|) :
    ∃ rateBound > 0, ∀ rate, 0 < rate → rate < rateBound → ∀ start : ι → ℝ,
      WithLp.toLp 2 start ∈ region → energy loss decays eps decay (WithLp.toLp 2 start) ≤ level →
      let path := partialAdamPath ⟨rate, warmup, beta1, beta2, eps, decay⟩ decays
        (dampedField loss damping) start
      ((∀ step, path step ∈ region) ∧ ∃ limit ∈ region, Tendsto path atTop (𝓝 limit) ∧
        partialPenalizedGradient loss eps decay decays limit = 0) ∨
      (∃ step, (∃ i, ¬ decays i ∧ bound ≤ |path step i|) ∧ ∀ past < step, path past ∈ region) ∧
        ∃ point ∈ frontier region, energy loss decays eps decay point < barrier ∧
          ∃ i, ¬ decays i ∧ bound ≤ |point i| := by
  classical
  obtain ⟨regionRate, regionRate_pos, stays⟩ := partialAdamPath_mem_of_crossings analytic decays
    damping_pos damping_le damping_decayed damping_lipschitz warmup beta1_nonneg beta1_lt
      beta2_nonneg beta2_lt eps_pos decay_pos compact inside gap
  obtain ⟨limitRate, limitRate_pos, converges⟩ := partialAdamW_converges_of_mem analytic decays
    damping_pos damping_le damping_decayed damping_lipschitz warmup beta1_nonneg beta1_lt
      beta2_nonneg beta2_lt eps_pos decay_pos compact inside
  refine ⟨min regionRate limitRate, lt_min regionRate_pos limitRate_pos,
    fun rate rate_pos rate_lt start start_mem start_le => ?_⟩
  obtain ⟨rate_lt_region, rate_lt_limit⟩ := lt_min_iff.1 rate_lt
  intro path
  have member := stays rate rate_pos rate_lt_region start start_mem start_le
  have stay (always : ∀ step, path step ∈ region) : (∀ step, path step ∈ region) ∧
      ∃ limit ∈ region, Tendsto path atTop (𝓝 limit) ∧
        partialPenalizedGradient loss eps decay decays limit = 0 := by
    obtain ⟨limit, limit_mem, tends, critical⟩ :=
      converges rate rate_pos rate_lt_limit start always
    exact ⟨always, _, limit_mem, ((PiLp.continuous_toLp 2 _).tendsto limit).comp tends,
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

example := abs_lt_of_mem_segment (ι := Fin 1) (first := 0) (second := 0) (bound := 1)
  (coordinate := 0) (left_mem_segment ℝ 0 0) (by simp) (by simp)

example := partialAdamW_converges_or_escapes (ι := Fin 2) (beta1 := 9 / 10) (beta2 := 49 / 50)
  (eps := 1) (decay := 1) analyticAt_product_loss (fun index => index = 0)
  (gradientCap_pos _ fun index => index = 1) (gradientCap_le_one _ _)
  (fun _ index first => gradientCap_of_not_capped _ _ (by simp_all))
  (locallyLipschitz_gradientCap analyticAt_product_loss _) 10 (by norm_num) (by norm_num)
  (by norm_num) (by norm_num) one_pos one_pos (level := 3 / 2) (barrier := 2) (bound := 1)
  (isCompact_levelRegion (floor := 0) (continuous_iff_continuousAt.2 fun point =>
    (analyticAt_product_loss point).continuousAt) one_pos one_pos (fun _ => sq_nonneg _) _ 1 2)
  (fun _ member => member.1) (by norm_num) fun _ member =>
    mem_frontier_levelRegion (floor := 0) (continuous_iff_continuousAt.2 fun point =>
      (analyticAt_product_loss point).continuousAt) one_pos one_pos (fun _ => sq_nonneg _) member

end Transformer.Grokking.Protocol.AdamConvergence
