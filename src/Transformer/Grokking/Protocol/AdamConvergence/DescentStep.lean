module

public import Transformer.Grokking.Protocol.AdamBounds
public import Transformer.Grokking.Protocol.AdamConvergence.DescentDirection
public import Transformer.Grokking.Protocol.AdamConvergence.DescentNorm

/-!
# The box of a run of AdamW, and the length of its steps there

Source: openai/grok at 3d64b1d8, `grok/training.py`, `CustomAdamW.step`;
`experiments/grok_division/PROTOCOL.md`, *The optimizer*; `review/flat_spectrum.md`, items WD13
and WD17. Let `G` bound the coordinates of the gradient on the closed box `|x i| ≤ radius`. The
normalized gradient has coordinates of at most `G / (G + ε) < 1` there, so the decay wins at the
border of a box with `G / (G + ε) < decay · radius`.

* Such a box exists around every start with `decay · |start i| < 1` (`exists_radius`): `G` is the
  maximum on the compact box of radius `1 / decay`, and the radius is the larger of `max |start i|`
  and `(G / (G + ε) + 1) / (2 decay)`.
* While the run is in the box, a step has length at most
  `rate · √card · (decay · radius + G / ε)` (`dist_adamPath_succ_le`).

That the run stays in the box is `path_mem_closedBox` in the file `DescentBox`.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open scoped NNReal

variable {ι : Type*} [Fintype ι] {loss : EuclideanSpace ℝ ι → ℝ}
  {beta1 beta2 eps decay radius bound : ℝ}

/-- **The box of a run.** Every start in the open box `decay · |x i| < 1` is in a closed box inside
it on whose border the decay is stronger than the normalized gradient. -/
theorem exists_radius (analytic : ∀ point, AnalyticAt ℝ loss point) (eps_pos : 0 < eps)
    (decay_pos : 0 < decay) {start : ι → ℝ}
    (inside : ∀ coordinate, decay * |start coordinate| < 1) :
    ∃ radius bound : ℝ, decay * radius < 1 ∧ (∀ coordinate, |start coordinate| ≤ radius) ∧
      0 ≤ bound ∧ bound / (bound + eps) < decay * radius ∧
      ∀ point ∈ closedBox ι radius, ∀ coordinate, |gradient loss point coordinate| ≤ bound := by
  obtain ⟨size, size_le⟩ := (isCompact_closedBox ι (1 / decay)).exists_bound_of_continuousOn
    (contDiff_gradient_of_analytic analytic).continuous.continuousOn
  set bound := max size 0
  have bound_nonneg : 0 ≤ bound := le_max_right _ _
  have quotient_lt : bound / (bound + eps) < 1 := (div_lt_one (by positivity)).2 (by linarith)
  have start_lt : ‖start‖ < 1 / decay := (pi_norm_lt_iff (by positivity)).2 fun coordinate =>
    (lt_div_iff₀' decay_pos).2 (inside coordinate)
  set radius := max ‖start‖ ((bound / (bound + eps) + 1) / (2 * decay))
  have radius_lt : radius < 1 / decay := max_lt start_lt <| by
    rw [div_lt_div_iff₀ (by positivity) decay_pos]
    nlinarith
  refine ⟨radius, bound, (lt_div_iff₀' decay_pos).1 radius_lt, fun coordinate =>
    (norm_le_pi_norm start coordinate).trans (le_max_left _ _), bound_nonneg, ?_,
    fun point member coordinate => ?_⟩
  · calc bound / (bound + eps) < (bound / (bound + eps) + 1) / 2 := by linarith
      _ = decay * ((bound / (bound + eps) + 1) / (2 * decay)) := by field_simp
      _ ≤ decay * radius := mul_le_mul_of_nonneg_left (le_max_right _ _) decay_pos.le
  · exact (PiLp.norm_apply_le (gradient loss point) coordinate).trans ((size_le point
      fun place => (member place).trans radius_lt.le).trans (le_max_left _ _))

/-- **The length of a step of AdamW** in the box: at most
`rate · √card · (decay · radius + G / ε)`. -/
theorem dist_adamPath_succ_le {hyper : Hyper} (regular : hyper.Regular)
    (rate_nonneg : 0 ≤ hyper.rate) (decay_nonneg : 0 ≤ hyper.decay) {start : ι → ℝ} {step : ℕ}
    (visited : ∀ past ≤ step, adamPath hyper loss start past ∈ closedBox ι radius)
    (radius_nonneg : 0 ≤ radius) (bound_nonneg : 0 ≤ bound)
    (bounded : ∀ point ∈ closedBox ι radius, ∀ coordinate,
      |gradient loss point coordinate| ≤ bound) :
    dist (adamPath hyper loss start (step + 1)) (adamPath hyper loss start step) ≤
      hyper.rate * (√(Fintype.card ι) * (hyper.decay * radius + bound / hyper.eps)) := by
  obtain ⟨-, beta1_nonneg, beta1_lt, -, -, eps_pos⟩ := regular
  have size_nonneg : 0 ≤ hyper.decay * radius + bound / hyper.eps := by positivity
  rw [dist_eq_norm, mul_left_comm]
  refine norm_le_sqrt_card_mul (mul_nonneg rate_nonneg size_nonneg) fun coordinate => ?_
  have moved := abs_adamRun_step_le (grad := fun _ => lossField loss) (θ₀ := start) (G := bound)
    rate_nonneg beta1_nonneg beta1_lt eps_pos coordinate step fun past before =>
      bounded _ (visited past (Nat.lt_succ_iff.1 before)) coordinate
  have position := visited step le_rfl coordinate
  have current_nonneg := hyper.rateAt_nonneg rate_nonneg (step + 1)
  have current_le := hyper.rateAt_le rate_nonneg (step + 1)
  set current := hyper.rateAt (step + 1)
  set before := adamPath hyper loss start step coordinate with before_def
  set after := adamPath hyper loss start (step + 1) coordinate with after_def
  change |after - (1 - current * hyper.decay) * before| ≤ current * bound / hyper.eps at moved
  change |after - before| ≤ _
  have split : after - before =
      (after - (1 - current * hyper.decay) * before) - current * hyper.decay * before := by ring
  rw [split]
  refine (abs_sub _ _).trans ?_
  rw [abs_mul, abs_of_nonneg (mul_nonneg current_nonneg decay_nonneg)]
  calc |after - (1 - current * hyper.decay) * before| + current * hyper.decay * |before|
      ≤ current * bound / hyper.eps + current * hyper.decay * radius :=
        add_le_add moved (mul_le_mul_of_nonneg_left position
          (mul_nonneg current_nonneg decay_nonneg))
    _ = current * (hyper.decay * radius + bound / hyper.eps) := by ring
    _ ≤ hyper.rate * (hyper.decay * radius + bound / hyper.eps) :=
        mul_le_mul_of_nonneg_right current_le size_nonneg

/-- The ratio of the memory of both moments is in `[0, 1)`. -/
lemma momentMemoryRatio_mem (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1)
    (beta2_lt : beta2 < 1) :
    0 ≤ momentMemoryRatio beta1 beta2 ∧ momentMemoryRatio beta1 beta2 < 1 :=
  ⟨beta1_nonneg.trans (le_max_left _ _),
    max_lt beta1_lt ((Real.sqrt_lt' one_pos).2 (by simpa using beta2_lt))⟩

/-! The witnesses: the loss `‖x‖² / 2` on two coordinates with `ε = 1`, decay `1`, the start
`(1/2, 1/2)`; and the first update of a run on the loss `0` from `0`. -/

/-- The loss `‖x‖² / 2` is analytic. -/
lemma analyticAt_half_mul_norm_sq (point : EuclideanSpace ℝ ι) :
    AnalyticAt ℝ (fun point : EuclideanSpace ℝ ι => 1 / 2 * ‖point‖ ^ 2) point :=
  (contDiff_const.mul (contDiff_norm_sq ℝ)).contDiffAt.analyticAt

/-- The gradient of `‖x‖² / 2` is at most `radius` in the box of radius `radius`. -/
lemma abs_gradient_half_mul_norm_sq_le {point : EuclideanSpace ℝ ι}
    (member : point ∈ closedBox ι radius) (coordinate : ι) :
    |gradient (fun point : EuclideanSpace ℝ ι => 1 / 2 * ‖point‖ ^ 2) point coordinate| ≤
      radius := by
  rw [Landscape.SaddleAvoidance.gradient_half_mul_norm_sq]
  exact member coordinate

example := exists_radius (ι := Fin 2) (fun point => analyticAt_half_mul_norm_sq point)
  (eps := 1) (decay := 1) one_pos one_pos (start := fun _ => 1 / 2) fun _ => by norm_num

example := dist_adamPath_succ_le (ι := Fin 2) (loss := 0) (radius := 1) (bound := 0)
  (Hyper.source_regular 0) (by norm_num [Hyper.source]) (by norm_num [Hyper.source]) (start := 0)
  (step := 0) (fun past before => by
    rw [Nat.le_zero.1 before]
    exact fun _ => by simp [adamPath, adamRun]) zero_le_one le_rfl fun _ _ _ => by
    simp [gradient]

example := momentMemoryRatio_mem (beta1 := 9 / 10) (beta2 := 49 / 50) (by norm_num) (by norm_num)
  (by norm_num)

end Transformer.Grokking.Protocol.AdamConvergence
