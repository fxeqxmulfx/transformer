module

public import Transformer.Grokking.Protocol.AdamConvergence.MinibatchPath
public import Transformer.Grokking.Protocol.AdamConvergence.PartialExact

/-!
# Training keeps the right answers: the update of a run with any schedule of rates

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `adamw` and `wsd`, which Capri-Milli v3
shares; `review/flat_spectrum.md`, items WD13 and WD17. The rate of the program changes from update
to update: a warmup, a constant part, a cooldown. A run is here a sequence `path` with
`IsMinibatchPath rates decays β₁ β₂ ε (fun _ => field) path`: the parameters of AdamW from zero
moments when every update sees the same field, that is the full batch.

* An update is `-rate · (u + δ)` with the direction `u` of exact moments (`dampedDirection`) and the
  error `δ` of the moments (`euclideanPath_sub_eq`), and the coordinates of `δ` are at most
  `2 K / ε` times the memory of the past steps (`abs_historyDirection_sub_le`). This is
  `abs_partialAdamDirection_sub_le` for any rates: neither statement needs a constant rate or the
  end of a warmup, as the corrected moments are averages with weights of sum `1` from the first
  update on.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Grokking.AdamW (historyDirection)
open Grokking.Protocol.AdamConvergence
open scoped NNReal

variable {ι : Type*} {rates : ℕ → ℝ} {decays : ι → Bool} {beta1 beta2 eps decay : ℝ}
  {field : (ι → ℝ) → ι → ℝ} {path : ℕ → ι → ℝ}

/-- The parameters of a run as points of Euclidean space. -/
def euclideanPath (path : ℕ → ι → ℝ) (step : ℕ) : EuclideanSpace ℝ ι :=
  WithLp.toLp 2 (path step)

@[simp] lemma euclideanPath_apply (path : ℕ → ι → ℝ) (step : ℕ) (coordinate : ι) :
    euclideanPath path step coordinate = path step coordinate := rfl

/-- The error of the moments: the direction of update `step + 1` less the normalized field. -/
noncomputable def scheduleError (beta1 beta2 eps : ℝ) (field : (ι → ℝ) → ι → ℝ) (path : ℕ → ι → ℝ)
    (step : ℕ) : EuclideanSpace ℝ ι :=
  WithLp.toLp 2 fun coordinate =>
    historyDirection beta1 beta2 eps (seenGradient (fun _ => field) path coordinate) (step + 1) -
      normalizedSlope eps (field (path step) coordinate)

/-- **An update** is `-rate · (u + δ)`, at every step and for any rates. -/
theorem euclideanPath_sub_eq (run : IsMinibatchPath rates (coordinateDecay decay decays) beta1 beta2
    eps (fun _ => field) path) (step : ℕ) :
    euclideanPath path (step + 1) - euclideanPath path step = -(rates (step + 1) •
      (dampedDirection field eps decay decays (euclideanPath path step) +
        scheduleError beta1 beta2 eps field path step)) := by
  ext coordinate
  simp only [euclideanPath, dampedDirection, scheduleError, PiLp.sub_apply, PiLp.neg_apply,
    PiLp.smul_apply, PiLp.add_apply, smul_eq_mul, run step coordinate]
  ring

variable [Fintype ι] {smoothness : ℝ≥0} {region : Set (EuclideanSpace ℝ ι)} {step : ℕ}

/-- **The error of the moments** at one coordinate: at most `2 K / ε` times the memory of the past
steps, while the path is in a region where the field is `K`-Lipschitz. -/
theorem abs_historyDirection_sub_le (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1)
    (beta2_nonneg : 0 ≤ beta2) (beta2_lt : beta2 < 1) (eps_pos : 0 < eps)
    (lipschitz : ∀ coordinate, LipschitzOnWith smoothness
      (fun point : EuclideanSpace ℝ ι => field (WithLp.ofLp point) coordinate) region)
    (visited : ∀ past ≤ step, euclideanPath path past ∈ region) (coordinate : ι) :
    |historyDirection beta1 beta2 eps (seenGradient (fun _ => field) path coordinate) (step + 1) -
        normalizedSlope eps (field (path step) coordinate)| ≤
      2 * smoothness / eps *
        geometricMemory (momentMemoryRatio beta1 beta2) (euclideanPath path) step := by
  rw [historyDirection, Real.sqrt_div' _ (sub_nonneg.2 (pow_le_one₀ beta2_nonneg beta2_lt.le))]
  exact abs_correctedQuotient_sub_le beta1_nonneg beta1_lt beta2_nonneg beta2_lt eps_pos
    (slopes := seenGradient (fun _ => field) path coordinate) rfl rfl (fun _ => rfl) (fun _ => rfl)
    smoothness.coe_nonneg fun past before =>
      (lipschitz coordinate).dist_le_mul _ (visited _ before) _ (visited _ before.le)

/-- **The norm of the error of the moments.** -/
theorem norm_scheduleError_le (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1)
    (beta2_nonneg : 0 ≤ beta2) (beta2_lt : beta2 < 1) (eps_pos : 0 < eps)
    (lipschitz : ∀ coordinate, LipschitzOnWith smoothness
      (fun point : EuclideanSpace ℝ ι => field (WithLp.ofLp point) coordinate) region)
    (visited : ∀ past ≤ step, euclideanPath path past ∈ region) :
    ‖scheduleError beta1 beta2 eps field path step‖ ≤
      √(Fintype.card ι) * (2 * smoothness / eps) *
        geometricMemory (momentMemoryRatio beta1 beta2) (euclideanPath path) step := by
  rw [mul_assoc]
  exact norm_le_sqrt_card_mul (mul_nonneg (by positivity) (geometricMemory_nonneg
    (beta1_nonneg.trans (le_max_left _ _)) _ _))
      (abs_historyDirection_sub_le beta1_nonneg beta1_lt beta2_nonneg beta2_lt eps_pos lipschitz
        visited)

/-! The witnesses: the run with the rate `1 / t` at update `t` on two numbers of which the first is
decayed, with the field `x`. -/

example (start : Fin 2 → ℝ) := euclideanPath_sub_eq (decay := 1 / 100)
  (decays := fun index => index = 0) (field := id)
  (isMinibatchPath_scheduledAdamRun (fun step => 1 / (step : ℝ)) _ (9 / 10) (49 / 50) (1 / 10 ^ 8) _
    start) 3

example (path : ℕ → Fin 2 → ℝ) (step : ℕ) := norm_scheduleError_le (beta1 := 9 / 10)
  (beta2 := 49 / 50) (eps := 1 / 10 ^ 8) (field := id) (path := path) (step := step) (by norm_num)
  (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  (fun coordinate => lipschitzOnWith_coordinate coordinate Set.univ) fun _ _ => trivial

example (path : ℕ → Fin 2 → ℝ) (step : ℕ) := abs_historyDirection_sub_le (beta1 := 9 / 10)
  (beta2 := 49 / 50) (eps := 1 / 10 ^ 8) (field := id) (path := path) (step := step) (by norm_num)
  (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  (fun coordinate => lipschitzOnWith_coordinate coordinate Set.univ) (fun _ _ => trivial) 1

end Transformer.CapriMilli.V3
