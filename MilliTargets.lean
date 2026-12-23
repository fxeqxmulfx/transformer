import Transformer.Grokking.Protocol.AdamConvergence.Interface

open Filter Topology
open Transformer.Grokking.Protocol

namespace MilliTargets

variable {ι : Type*} [Fintype ι]

/-- One AdamW update that decays only the coordinates in `decays`, as Capri-Milli's program does:
the table and the matrices, not the LeRoPE offsets and the SSMax gains. -/
noncomputable def partialAdamStep (hyper : Hyper) (decays : ι → Bool) (step : ℕ) (slope : ι → ℝ)
    (state : AdamState ι) : AdamState ι where
  first := (adamStep hyper step slope state).first
  second := (adamStep hyper step slope state).second
  params i := (adamStep (if decays i then hyper else { hyper with decay := 0 }) step slope
    state).params i

/-- The run of `partialAdamStep` on a constant field, from zero moments. -/
noncomputable def partialAdamRun (hyper : Hyper) (decays : ι → Bool)
    (field : (ι → ℝ) → ι → ℝ) (start : ι → ℝ) : ℕ → AdamState ι
  | 0 => ⟨start, 0, 0⟩
  | step + 1 => partialAdamStep hyper decays (step + 1)
      (field (partialAdamRun hyper decays field start step).params)
      (partialAdamRun hyper decays field start step)

/-- **T7, for any analytic loss.** Full-batch AdamW that decays only some coordinates, with the
gradient of the others scaled by a positive Lipschitz factor (the cap of the offsets' gradient at
norm one is such a factor). For every bound on the undecayed coordinates and every small rate,
either one of them reaches the bound or the run converges, and its limit is critical. -/
theorem target_partialAdamW {loss : EuclideanSpace ℝ ι → ℝ}
    (analytic : ∀ point, AnalyticAt ℝ loss point) (decays : ι → Bool)
    {damping : EuclideanSpace ℝ ι → ι → ℝ}
    (damping_pos : ∀ point i, 0 < damping point i) (damping_le : ∀ point i, damping point i ≤ 1)
    (damping_decayed : ∀ point i, decays i → damping point i = 1)
    (damping_lipschitz : ∀ i, LocallyLipschitz fun point => damping point i)
    {beta1 beta2 eps decay : ℝ} (warmup : ℕ)
    (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1) (beta2_nonneg : 0 ≤ beta2)
    (beta2_lt : beta2 < 1) (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    (start : ι → ℝ) (inside : ∀ i, decays i → decay * |start i| < 1)
    (bound : ℝ) (below : ∀ i, ¬ decays i → |start i| < bound) :
    let slope : (ι → ℝ) → ι → ℝ := fun point i => gradient loss (WithLp.toLp 2 point) i
    let field : (ι → ℝ) → ι → ℝ := fun point i =>
      damping (WithLp.toLp 2 point) i * slope point i
    ∃ rateBound > 0, ∀ rate, 0 < rate → rate < rateBound →
      let run := partialAdamRun ⟨rate, warmup, beta1, beta2, eps, decay⟩ decays field start
      (∃ step i, ¬ decays i ∧ bound ≤ |(run step).params i|) ∨
      ∃ limit : ι → ℝ, Tendsto (fun step => (run step).params) atTop (𝓝 limit) ∧
        ∀ i, if decays i then decay * limit i = -(slope limit i / (|slope limit i| + eps))
          else slope limit i = 0 := by
  sorry

end MilliTargets
