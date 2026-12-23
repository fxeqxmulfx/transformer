module

public import Transformer.Grokking.Protocol.AdamConvergence.PartialCap
public import Transformer.Grokking.Protocol.AdamConvergence.PartialSlope
public import Transformer.Grokking.Protocol.AdamConvergence.PartialStay

/-!
# The update of a partially decayed AdamW: its exact direction and its moment error

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `adamw` and `finish_backward`;
`review/flat_spectrum.md`, items WD13 and WD17. The update sees the field `c g`: every coordinate
`g i` of the gradient of the loss multiplied by a factor `0 < c i ≤ 1`, which is `1` at the decayed
coordinates. After the warmup an update is `-rate · (u + δ)` (`partialAdamPath_sub_eq`). Here
`u i = d i x i + φ(c i g i)` (`dampedDirection`) is the direction with exact moments, with the decay
`d i` of the coordinate and `φ(s) = s / (|s| + ε)`, and `δ` is the moment error, of norm at most
`√card · 2 K / ε` times the memory of the past steps while the field is `K`-Lipschitz
(`norm_partialMomentError_le`).

With the gradient `s` of the Lyapunov function `loss + ε Σ h`, where the decayed coordinates are in
the open box of the decay:

* `ε ‖u‖² ≤ ⟪s, u⟫` (`eps_mul_sq_norm_dampedDirection_le`);
* `‖s‖ ≤ (B + ε)² / (ε c₀) · ‖u‖` when every `|c i g i|` and `|ε h'(x i)|` is at most `B` and every
  factor is at least `c₀` (`norm_partialPenalizedGradient_le`).

Both are the bounds of the file `PartialSlope`, summed over the coordinates.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open scoped NNReal

variable {ι : Type*} [Fintype ι] {loss : EuclideanSpace ℝ ι → ℝ}
  {damping : EuclideanSpace ℝ ι → ι → ℝ} {decays : ι → Bool} {eps decay radius bound : ℝ}

/-- The direction with exact moments: `d i x i + φ(field i)` with the decay `d i`. -/
noncomputable def dampedDirection (field : (ι → ℝ) → ι → ℝ) (eps decay : ℝ) (decays : ι → Bool)
    (point : EuclideanSpace ℝ ι) : EuclideanSpace ℝ ι :=
  WithLp.toLp 2 fun coordinate => coordinateDecay decay decays coordinate * point coordinate +
    normalizedSlope eps (field (WithLp.ofLp point) coordinate)

/-- The error of the moments: the direction of update `step + 1` less the normalized field. -/
noncomputable def partialMomentError (hyper : Hyper) (decays : ι → Bool)
    (field : (ι → ℝ) → ι → ℝ) (start : ι → ℝ) (step : ℕ) : EuclideanSpace ℝ ι :=
  WithLp.toLp 2 fun coordinate =>
    partialAdamDirection hyper decays field start (step + 1) coordinate - normalizedSlope hyper.eps
      (field (WithLp.ofLp (partialAdamPath hyper decays field start step)) coordinate)

omit [Fintype ι] in
/-- **An update after warmup** is `-rate · (u + δ)`. -/
theorem partialAdamPath_sub_eq {hyper : Hyper} (decays : ι → Bool) (field : (ι → ℝ) → ι → ℝ)
    (start : ι → ℝ) {step : ℕ} (late : hyper.warmup < step) :
    partialAdamPath hyper decays field start (step + 1) -
        partialAdamPath hyper decays field start step =
      -(hyper.rate • (dampedDirection field hyper.eps hyper.decay decays
        (partialAdamPath hyper decays field start step) +
          partialMomentError hyper decays field start step)) := by
  ext coordinate
  simp only [PiLp.sub_apply, PiLp.neg_apply, PiLp.smul_apply, PiLp.add_apply, smul_eq_mul,
    partialAdamPath_succ_apply, dampedDirection, partialMomentError,
    Hyper.rateAt_of_lt (h := hyper) (t := step + 1) (by simpa using late)]
  ring

/-- **The norm of the moment error**: `√card · 2 K / ε` times the memory. -/
theorem norm_partialMomentError_le {hyper : Hyper} (regular : hyper.Regular)
    {field : (ι → ℝ) → ι → ℝ} {start : ι → ℝ} {region : Set (EuclideanSpace ℝ ι)}
    {smoothness : ℝ≥0} (lipschitz : ∀ coordinate, LipschitzOnWith smoothness
      (fun point : EuclideanSpace ℝ ι => field (WithLp.ofLp point) coordinate) region) {step : ℕ}
    (visited : ∀ past ≤ step, partialAdamPath hyper decays field start past ∈ region) :
    ‖partialMomentError hyper decays field start step‖ ≤
      √(Fintype.card ι) * (2 * smoothness / hyper.eps) * geometricMemory
        (momentMemoryRatio hyper.beta1 hyper.beta2) (partialAdamPath hyper decays field start)
          step := by
  have eps_pos := regular.2.2.2.2.2
  rw [mul_assoc]
  exact norm_le_sqrt_card_mul (mul_nonneg (by positivity) (geometricMemory_nonneg
    (regular.2.1.trans (le_max_left _ _)) _ _)) fun coordinate =>
      abs_partialAdamDirection_sub_le regular lipschitz visited coordinate

omit [Fintype ι] in
/-- A coordinate has no decay or an unscaled gradient, and its position is in the open box of its
decay. -/
lemma coordinateDecay_split {point : EuclideanSpace ℝ ι}
    (damping_decayed : ∀ coordinate, decays coordinate → damping point coordinate = 1)
    (inside : ∀ coordinate, decays coordinate → decay * |point coordinate| < 1)
    (coordinate : ι) : coordinateDecay decay decays coordinate * |point coordinate| < 1 ∧
      (coordinateDecay decay decays coordinate = 0 ∨ damping point coordinate = 1) := by
  rcases decision : decays coordinate
  · simp [coordinateDecay, decision]
  · simpa [coordinateDecay, decision] using
      ⟨inside coordinate decision, Or.inr (damping_decayed coordinate decision)⟩

/-- **The direction with exact moments goes down the Lyapunov function.** -/
theorem eps_mul_sq_norm_dampedDirection_le (eps_pos : 0 < eps) (decay_nonneg : 0 ≤ decay)
    {point : EuclideanSpace ℝ ι} (damping_pos : ∀ coordinate, 0 < damping point coordinate)
    (damping_le : ∀ coordinate, damping point coordinate ≤ 1)
    (damping_decayed : ∀ coordinate, decays coordinate → damping point coordinate = 1)
    (inside : ∀ coordinate, decays coordinate → decay * |point coordinate| < 1) :
    eps * ‖dampedDirection (dampedField loss damping) eps decay decays point‖ ^ 2 ≤
      inner ℝ (partialPenalizedGradient loss eps decay decays point)
        (dampedDirection (dampedField loss damping) eps decay decays point) := by
  rw [EuclideanSpace.real_norm_sq_eq, Finset.mul_sum, PiLp.inner_apply]
  refine Finset.sum_le_sum fun coordinate _ => ?_
  rw [RCLike.inner_apply, conj_trivial, mul_comm (dampedDirection _ _ _ _ point coordinate)]
  obtain ⟨room, split⟩ := coordinateDecay_split damping_decayed inside coordinate
  exact eps_mul_sq_dampedDirection_le eps_pos (coordinateDecay_nonneg decay_nonneg _ _) room
    (damping_pos coordinate) (damping_le coordinate) split _

/-- **The gradient of the Lyapunov function is bounded by the direction**, with the constant
`(B + ε)² / (ε c₀)` for factors of at least `c₀`. -/
theorem norm_partialPenalizedGradient_le (eps_pos : 0 < eps) (decay_nonneg : 0 ≤ decay)
    {least size : ℝ} (least_pos : 0 < least) (least_le : least ≤ 1) {point : EuclideanSpace ℝ ι}
    (le_damping : ∀ coordinate, least ≤ damping point coordinate)
    (damping_decayed : ∀ coordinate, decays coordinate → damping point coordinate = 1)
    (inside : ∀ coordinate, decays coordinate → decay * |point coordinate| < 1)
    (slope_le : ∀ coordinate, |dampedField loss damping (WithLp.ofLp point) coordinate| ≤ size)
    (penalty_le : ∀ coordinate, |eps * penaltySlope (coordinateDecay decay decays coordinate)
      (point coordinate)| ≤ size) :
    ‖partialPenalizedGradient loss eps decay decays point‖ ≤ (size + eps) ^ 2 / eps / least *
      ‖dampedDirection (dampedField loss damping) eps decay decays point‖ :=
  norm_le_mul_norm_of_forall (by positivity) fun coordinate => by
    obtain ⟨room, split⟩ := coordinateDecay_split damping_decayed inside coordinate
    exact abs_totalSlope_le_dampedDirection eps_pos (coordinateDecay_nonneg decay_nonneg _ _) room
      least_pos least_le (le_damping coordinate) split (slope_le coordinate) (penalty_le coordinate)

/-! The witnesses: the loss `‖x‖² / 2` on two coordinates of which the first is decayed and the
second has the capped gradient, at the point `(1/2, 3)`, where the gradient is `(1/2, 3)` and the
factors are `1` and `1/3`. -/

/-- The factor of the cap on the second coordinate at `(1/2, 3)` is `1/3`. -/
lemma gradientCap_half_three : gradientCap (fun point => 1 / 2 * ‖point‖ ^ 2)
    (fun index : Fin 2 => index = 1) (WithLp.toLp 2 ![1 / 2, 3]) 1 = 1 / 3 := by
  simp only [gradientCap, cappedPart, Landscape.SaddleAvoidance.gradient_half_mul_norm_sq]
  norm_num [EuclideanSpace.norm_eq, Fin.sum_univ_two, Real.sqrt_sq_eq_abs]

example (start : Fin 2 → ℝ) := partialAdamPath_sub_eq (hyper := Hyper.source 1)
  (fun index : Fin 2 => index = 0) id start (step := 11) (by norm_num [Hyper.source])

example (start : Fin 2 → ℝ) (step : ℕ) := norm_partialMomentError_le (Hyper.source_regular 1)
  (decays := fun index : Fin 2 => index = 0) (field := id) (start := start)
  (fun coordinate => lipschitzOnWith_coordinate coordinate Set.univ) (step := step)
  fun _ _ => trivial

example := coordinateDecay_split (decays := fun index => index = 0) (decay := 1)
  (damping := gradientCap (fun point => 1 / 2 * ‖point‖ ^ 2) fun index : Fin 2 => index = 1)
  (point := WithLp.toLp 2 ![1 / 2, 3])
  (fun index first => gradientCap_of_not_capped _ _ (by simp_all))
  (decay_mul_abs_lt_of_mem zero_le_one (by norm_num) half_three_mem_coordinateBox) 1

example := eps_mul_sq_norm_dampedDirection_le (loss := fun point => 1 / 2 * ‖point‖ ^ 2)
  (damping := gradientCap (fun point => 1 / 2 * ‖point‖ ^ 2) fun index : Fin 2 => index = 1)
  (eps := 1) (decay := 1) (decays := fun index => index = 0) (point := WithLp.toLp 2 ![1 / 2, 3])
  one_pos zero_le_one (gradientCap_pos _ _ _) (gradientCap_le_one _ _ _)
  (fun index first => gradientCap_of_not_capped _ _ (by simp_all))
  (decay_mul_abs_lt_of_mem zero_le_one (by norm_num) half_three_mem_coordinateBox)

example := norm_partialPenalizedGradient_le (loss := fun point => 1 / 2 * ‖point‖ ^ 2)
  (damping := gradientCap (fun point => 1 / 2 * ‖point‖ ^ 2) fun index : Fin 2 => index = 1)
  (eps := 1) (decay := 1) (decays := fun index => index = 0) (point := WithLp.toLp 2 ![1 / 2, 3])
  (least := 1 / 3) (size := 2) one_pos zero_le_one (by norm_num) (by norm_num)
  (fun index => by
    fin_cases index
    · exact (by norm_num : (1 / 3 : ℝ) ≤ 1).trans_eq
        (gradientCap_of_not_capped _ _ (by simp)).symm
    · exact gradientCap_half_three.ge)
  (fun index first => gradientCap_of_not_capped _ _ (by simp_all))
  (decay_mul_abs_lt_of_mem zero_le_one (by norm_num) half_three_mem_coordinateBox)
  (fun index => by
    fin_cases index
    · have factor := gradientCap_le_one (fun point => 1 / 2 * ‖point‖ ^ 2)
        (fun index : Fin 2 => index = 1) (WithLp.toLp 2 ![1 / 2, 3]) 0
      have positive := gradientCap_pos (fun point => 1 / 2 * ‖point‖ ^ 2)
        (fun index : Fin 2 => index = 1) (WithLp.toLp 2 ![1 / 2, 3]) 0
      simp only [dampedField, Landscape.SaddleAvoidance.gradient_half_mul_norm_sq, Fin.zero_eta]
      rw [abs_mul, abs_of_pos positive]
      norm_num [abs_of_pos]
      linarith
    · change |gradientCap _ _ _ 1 * _| ≤ 2
      rw [gradientCap_half_three, Landscape.SaddleAvoidance.gradient_half_mul_norm_sq]
      norm_num [abs_of_pos])
  fun index => (abs_eps_mul_penaltySlope_le zero_le_one zero_le_one (by norm_num)
    half_three_mem_coordinateBox index).trans (by norm_num)

end Transformer.Grokking.Protocol.AdamConvergence
