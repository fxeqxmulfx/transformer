module

public import Transformer.Grokking.Protocol.AdamConvergence.DescentStep

/-!
# An update of AdamW as the direction with exact moments plus an error

Source: openai/grok at 3d64b1d8, `grok/training.py`, `CustomAdamW.step`;
`experiments/grok_division/PROTOCOL.md`, *The optimizer*; `review/flat_spectrum.md`, items WD13
and WD17. After the warmup an update of AdamW on the full batch is `-rate · (u + δ)`
(`adamPath_sub_eq`), where `u i = decay · x i + φ(g i)` is the direction with exact moments
(`exactDirection`) and `δ` the moment error (`momentError`). In Euclidean norm:

* `‖δ‖ ≤ √card · (2 K / ε) · M` for the memory `M` of the past steps, in a region where the
  gradient of the loss is `K`-Lipschitz (`norm_momentError_le`);
* `ε ‖u‖² ≤ ⟪s, u⟫` for the gradient `s` of the Lyapunov function `loss + ε Σ h`
  (`eps_mul_sq_exactDirection_le`);
* `‖s‖ ≤ (B + ε)² / ε · ‖u‖` when the coordinates of the gradient of the loss and of `ε h'` are at
  most `B` (`norm_penalizedGradient_le`).

The last two are the sums over the coordinates of `eps_mul_sq_direction_le` and
`abs_totalSlope_le`.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open scoped NNReal

variable {ι : Type*} [Fintype ι] {loss : EuclideanSpace ℝ ι → ℝ} {eps decay bound : ℝ}

/-- The direction of AdamW with exact moments: `decay · x i + φ(g i)`. -/
noncomputable def exactDirection (loss : EuclideanSpace ℝ ι → ℝ) (eps decay : ℝ)
    (point : EuclideanSpace ℝ ι) : EuclideanSpace ℝ ι :=
  WithLp.toLp 2 fun coordinate =>
    decay * point coordinate + normalizedSlope eps (gradient loss point coordinate)

/-- The error of the moments: the direction of update `step + 1` less the normalized gradient. -/
noncomputable def momentError (hyper : Hyper) (loss : EuclideanSpace ℝ ι → ℝ) (start : ι → ℝ)
    (step : ℕ) : EuclideanSpace ℝ ι :=
  WithLp.toLp 2 fun coordinate => adamDirection hyper loss start (step + 1) coordinate -
    normalizedSlope hyper.eps (gradient loss (adamPath hyper loss start step) coordinate)

/-- **An update after warmup** is `-rate · (u + δ)`. -/
theorem adamPath_sub_eq {hyper : Hyper} (loss : EuclideanSpace ℝ ι → ℝ) (start : ι → ℝ) {step : ℕ}
    (late : hyper.warmup < step) :
    adamPath hyper loss start (step + 1) - adamPath hyper loss start step =
      -(hyper.rate • (exactDirection loss hyper.eps hyper.decay (adamPath hyper loss start step) +
        momentError hyper loss start step)) := by
  ext coordinate
  simp only [PiLp.sub_apply, PiLp.neg_apply, PiLp.smul_apply, PiLp.add_apply, smul_eq_mul,
    adamPath_succ_apply, exactDirection, momentError,
    Hyper.rateAt_of_lt (h := hyper) (t := step + 1) (by simpa using late)]
  ring

/-- **The norm of the moment error** in a box: `√card · 2 K / ε` times the memory. -/
theorem norm_momentError_le {hyper : Hyper} (regular : hyper.Regular) {start : ι → ℝ}
    {region : Set (EuclideanSpace ℝ ι)} {smoothness : ℝ≥0}
    (lipschitz : LipschitzOnWith smoothness (gradient loss) region) {step : ℕ}
    (visited : ∀ past ≤ step, adamPath hyper loss start past ∈ region) :
    ‖momentError hyper loss start step‖ ≤ √(Fintype.card ι) * (2 * smoothness / hyper.eps) *
      geometricMemory (momentMemoryRatio hyper.beta1 hyper.beta2) (adamPath hyper loss start)
        step := by
  have eps_pos := regular.2.2.2.2.2
  rw [mul_assoc]
  exact norm_le_sqrt_card_mul (mul_nonneg (by positivity) (geometricMemory_nonneg
    (regular.2.1.trans (le_max_left _ _)) _ _)) fun coordinate =>
      abs_adamDirection_sub_le regular lipschitz visited coordinate

/-- **The direction with exact moments goes down the Lyapunov function**, whose penalty is that of
item WD17; the inequality is not in the source. -/
theorem eps_mul_sq_exactDirection_le (eps_pos : 0 < eps) (decay_nonneg : 0 ≤ decay)
    {point : EuclideanSpace ℝ ι} (inside : point ∈ decayBox ι decay) :
    eps * ‖exactDirection loss eps decay point‖ ^ 2 ≤
      inner ℝ (penalizedGradient loss eps decay point) (exactDirection loss eps decay point) := by
  rw [EuclideanSpace.real_norm_sq_eq, Finset.mul_sum, PiLp.inner_apply]
  refine Finset.sum_le_sum fun coordinate _ => ?_
  rw [RCLike.inner_apply, conj_trivial, mul_comm (exactDirection loss eps decay point coordinate)]
  exact eps_mul_sq_direction_le eps_pos decay_nonneg (inside coordinate) _

/-- **The gradient of the Lyapunov function is bounded by the direction**; the penalty is that of
item WD17, the inequality is not in the source. -/
theorem norm_penalizedGradient_le (eps_pos : 0 < eps) (decay_nonneg : 0 ≤ decay)
    {point : EuclideanSpace ℝ ι} (inside : point ∈ decayBox ι decay)
    (slope_le : ∀ coordinate, |gradient loss point coordinate| ≤ bound)
    (penalty_le : ∀ coordinate, |eps * penaltySlope decay (point coordinate)| ≤ bound) :
    ‖penalizedGradient loss eps decay point‖ ≤
      (bound + eps) ^ 2 / eps * ‖exactDirection loss eps decay point‖ :=
  norm_le_mul_norm_of_forall (by positivity) fun coordinate =>
    abs_totalSlope_le eps_pos decay_nonneg (inside coordinate) (slope_le coordinate)
      (penalty_le coordinate)

/-! The witnesses: the loss `‖x‖² / 2` on two coordinates under the source's AdamW, and at the
point `(1/2, 1/2)` with `ε = 1` and decay `1`, where the gradient has the coordinates `1/2` and
`h'` the coordinates `1`. -/

example (start : Fin 2 → ℝ) := adamPath_sub_eq (hyper := Hyper.source 1)
  (fun point => 1 / 2 * ‖point‖ ^ 2) start (step := 11) (by norm_num [Hyper.source])

example (start : Fin 2 → ℝ) (step : ℕ) := norm_momentError_le (Hyper.source_regular 1)
  (start := start) (lipschitzOnWith_gradient_half_mul_norm_sq Set.univ) (step := step)
  fun _ _ => trivial

example := eps_mul_sq_exactDirection_le (ι := Fin 2) (loss := fun point => 1 / 2 * ‖point‖ ^ 2)
  (eps := 1) (decay := 1) (point := WithLp.toLp 2 fun _ => 1 / 2) one_pos zero_le_one
  fun _ => by norm_num [abs_of_pos]

example := norm_penalizedGradient_le (ι := Fin 2) (loss := fun point => 1 / 2 * ‖point‖ ^ 2)
  (eps := 1) (decay := 1) (bound := 1) (point := WithLp.toLp 2 fun _ => 1 / 2) one_pos zero_le_one
  (fun _ => by norm_num [abs_of_pos])
  (abs_gradient_half_mul_norm_sq_le fun _ => by norm_num [abs_of_pos])
  fun _ => by norm_num [penaltySlope, abs_of_pos]

end Transformer.Grokking.Protocol.AdamConvergence
