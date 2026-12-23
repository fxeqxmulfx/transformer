module

public import Transformer.Grokking.Protocol.AdamConvergence.DescentMoments
public import Transformer.Landscape.SaddleAvoidance.Descent

/-!
# The direction of AdamW is the normalized gradient up to the memory of the path

Source: openai/grok at 3d64b1d8, `grok/training.py`, `CustomAdamW.step`;
`experiments/grok_division/PROTOCOL.md`, *The optimizer*; `review/flat_spectrum.md`, items WD13
and WD17. Update `t + 1` divides the corrected first moment `m̂` by the root `r̂` of the
corrected second moment plus `ε`. With exact moments that would be `φ(g) = g / (|g| + ε)`
(`normalizedSlope`). The quotient changes by at most `(|m̂ - g| + |r̂ - |g||) / ε`
(`abs_div_sub_normalizedSlope_le`), and each error is at most `K` times a geometric memory of the
past steps (`abs_movingAverage_sub_le`, `abs_sqrt_movingAverage_sq_sub_le`). Together they are at
most `2 K / ε` times the memory of ratio `max β₁ √β₂` (`abs_adamDirection_sub_le`), as long as the
path is in a region where the gradient of the loss is `K`-Lipschitz.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open scoped NNReal

variable {ι : Type*} [Fintype ι] {loss : EuclideanSpace ℝ ι → ℝ}

/-- **The quotient of two moments near the normalized slope**: for `root ≥ 0`,
`|mean / (root + ε) - φ(g)| ≤ (|mean - g| + |root - |g||) / ε`. -/
theorem abs_div_sub_normalizedSlope_le {eps : ℝ} (eps_pos : 0 < eps) {mean root slope : ℝ}
    (root_nonneg : 0 ≤ root) :
    |mean / (root + eps) - normalizedSlope eps slope| ≤
      (|mean - slope| + |(root - |slope|)|) / eps := by
  have slope_nonneg := abs_nonneg slope
  have root_pos : 0 < root + eps := by positivity
  have size_pos : 0 < |slope| + eps := by positivity
  have split : mean / (root + eps) - normalizedSlope eps slope = (mean - slope) / (root + eps) -
      slope / (|slope| + eps) * ((root - |slope|) / (root + eps)) := by
    rw [normalizedSlope]
    field_simp
    ring
  have shrink : ∀ value : ℝ, |value / (root + eps)| ≤ |value| / eps := fun value => by
    rw [abs_div, abs_of_pos root_pos]
    exact div_le_div_of_nonneg_left (abs_nonneg _) eps_pos (by linarith)
  have factor_le : |slope / (|slope| + eps)| ≤ 1 := by
    rw [abs_div, abs_of_pos size_pos, div_le_one size_pos]
    linarith
  rw [split, add_div]
  refine (abs_sub _ _).trans (add_le_add (shrink _) ?_)
  rw [abs_mul]
  exact (mul_le_of_le_one_left (abs_nonneg _) factor_le).trans (shrink _)

/-- Between two points of a region where the gradient is `K`-Lipschitz, a coordinate of the gradient
moves by at most `K` times their distance. -/
lemma abs_gradient_sub_le_of_lipschitzOnWith {region : Set (EuclideanSpace ℝ ι)} {smoothness : ℝ≥0}
    (lipschitz : LipschitzOnWith smoothness (gradient loss) region)
    {first second : EuclideanSpace ℝ ι} (first_mem : first ∈ region) (second_mem : second ∈ region)
    (coordinate : ι) :
    |gradient loss first coordinate - gradient loss second coordinate| ≤
      smoothness * dist first second :=
  (PiLp.norm_apply_le (gradient loss first - gradient loss second) coordinate).trans
    ((dist_eq_norm _ _).symm.trans_le (lipschitz.dist_le_mul _ first_mem _ second_mem))

/-- **The moment error of AdamW.** While the path is in a region where the gradient of the loss is
`K`-Lipschitz, the direction of update `t + 1` differs from the normalized gradient at the point
before it by at most `2 K / ε` times the memory of the past steps with the ratio `max β₁ √β₂`. -/
theorem abs_adamDirection_sub_le {hyper : Hyper} (regular : hyper.Regular) {start : ι → ℝ}
    {region : Set (EuclideanSpace ℝ ι)} {smoothness : ℝ≥0}
    (lipschitz : LipschitzOnWith smoothness (gradient loss) region) {step : ℕ}
    (visited : ∀ past ≤ step, adamPath hyper loss start past ∈ region) (coordinate : ι) :
    |adamDirection hyper loss start (step + 1) coordinate -
        normalizedSlope hyper.eps (gradient loss (adamPath hyper loss start step) coordinate)| ≤
      2 * smoothness / hyper.eps * geometricMemory
        (momentMemoryRatio hyper.beta1 hyper.beta2) (adamPath hyper loss start) step := by
  obtain ⟨-, beta1_nonneg, beta1_lt, beta2_nonneg, beta2_lt, eps_pos⟩ := regular
  set path := adamPath hyper loss start with path_def
  set run := adamRun hyper (fun _ => lossField loss) start with run_def
  set memory := geometricMemory (momentMemoryRatio hyper.beta1 hyper.beta2) path step
  have moves : ∀ past < step, |gradient loss (path (past + 1)) coordinate -
      gradient loss (path past) coordinate| ≤ smoothness * dist (path (past + 1)) (path past) :=
    fun past before => abs_gradient_sub_le_of_lipschitzOnWith lipschitz (visited _ before)
      (visited _ before.le) coordinate
  have first_error := abs_movingAverage_sub_le beta1_nonneg beta1_lt.le
    (average := fun past => (run past).first coordinate)
    (slopes := fun past => gradient loss (path past) coordinate) rfl
    (fun past => adamRun_succ_first hyper _ start past coordinate) smoothness.coe_nonneg moves
  have second_error := abs_sqrt_movingAverage_sq_sub_le beta2_nonneg beta2_lt.le
    (average := fun past => (run past).second coordinate)
    (slopes := fun past => gradient loss (path past) coordinate) rfl
    (fun past => adamRun_succ_second hyper _ start past coordinate) smoothness.coe_nonneg moves
  set slope := gradient loss (path step) coordinate
  have weight1 := one_sub_pow_pos beta1_nonneg beta1_lt (Nat.succ_pos step)
  have weight2 := Real.sqrt_pos.2 (one_sub_pow_pos beta2_nonneg beta2_lt (Nat.succ_pos step))
  have mean_error : |(run (step + 1)).first coordinate / (1 - hyper.beta1 ^ (step + 1)) - slope| ≤
      smoothness * memory := by
    rw [div_sub' weight1.ne', abs_div, abs_of_pos weight1, div_le_iff₀' weight1]
    refine first_error.trans (mul_le_mul_of_nonneg_left ?_ weight1.le)
    exact mul_le_mul_of_nonneg_left (geometricMemory_mono beta1_nonneg (le_max_left _ _) path step)
      smoothness.coe_nonneg
  have root_error : |(√((run (step + 1)).second coordinate) / √(1 - hyper.beta2 ^ (step + 1)) -
      |slope|)| ≤ smoothness * memory := by
    rw [div_sub' weight2.ne', abs_div, abs_of_pos weight2, div_le_iff₀' weight2]
    refine second_error.trans (mul_le_mul_of_nonneg_left ?_ weight2.le)
    exact mul_le_mul_of_nonneg_left
      (geometricMemory_mono (Real.sqrt_nonneg _) (le_max_right _ _) path step)
      smoothness.coe_nonneg
  refine (abs_div_sub_normalizedSlope_le eps_pos (div_nonneg (Real.sqrt_nonneg _)
    (Real.sqrt_nonneg _))).trans ?_
  rw [div_mul_eq_mul_div]
  refine div_le_div_of_nonneg_right ?_ eps_pos.le
  linarith

/-! The witnesses: the moments `2` and `9` of the slope `1`, and the loss `‖x‖² / 2` on two
coordinates, whose gradient `x` is `1`-Lipschitz everywhere, under the source's AdamW. -/

example := abs_div_sub_normalizedSlope_le (eps := 1) one_pos (mean := 2) (root := 3) (slope := 1)
  (by norm_num)

/-- The gradient of `‖x‖² / 2` is `1`-Lipschitz. -/
lemma lipschitzOnWith_gradient_half_mul_norm_sq (region : Set (EuclideanSpace ℝ ι)) :
    LipschitzOnWith 1 (gradient fun point : EuclideanSpace ℝ ι => 1 / 2 * ‖point‖ ^ 2) region := by
  rw [Landscape.SaddleAvoidance.gradient_half_mul_norm_sq]
  exact LipschitzWith.id.lipschitzOnWith

example (first second : EuclideanSpace ℝ (Fin 2)) := abs_gradient_sub_le_of_lipschitzOnWith
  (lipschitzOnWith_gradient_half_mul_norm_sq Set.univ) (first := first) (second := second)
  trivial trivial 0

example (start : Fin 2 → ℝ) (step : ℕ) := abs_adamDirection_sub_le (Hyper.source_regular 1)
  (start := start) (lipschitzOnWith_gradient_half_mul_norm_sq Set.univ) (step := step)
  (fun _ _ => trivial) 0

end Transformer.Grokking.Protocol.AdamConvergence
