module

public import Transformer.CapriCenti.V2.Loss
public import Transformer.Capri.Training

/-!
# Capri-Centi v2: one update

Source: the capri_centi notes, `model_v2.md` §7, §8 and §11. A batch holds `B` pairs of an SD19
image and its digit; example `i` is read in recognition order for even `i` and in drawing order
for odd `i`. `L_text` and `L_img` sum their terms over the batch and divide by `B`. With
`modalityNorm` the update follows the sum of the two unit gradients, each length taken at least
10⁻³⁰. AdamW uses β = (0.9, 0.98), ε = 10⁻⁸ and decay 0.1 on every parameter but δ and the
blocks' κ, with no gradient clip. The rate warms up linearly over `max(1, ⌊K/100⌋)` steps and
decays as a cosine over the last `⌊K/10⌋` with divisor `⌊K/10⌋ + 1`, so the last step is not
empty. `Capri.Training`'s AdamW state is reused; its `applyGradientAt` and Centi's `trainWith`
are not, since they clip δ's gradient, decay κ and reach zero on the last step.
-/

@[expose] public section

namespace Transformer.CapriCenti.V2

open Capri

variable (stack : StackConfig)

/-- §7: a batch, pairs of an SD19 image and its digit. -/
abbrev Batch := List (Image × Fin 10)

/-- §7: `L_text` of a batch. -/
noncomputable def textObjective (w : Weights shape) (batch : Batch) : ℝ :=
  (batch.zipIdx.map fun e => textLoss stack w (read (pair e.1.1 e.1.2 e.2))).sum / batch.length

/-- §7: `L_img` of a batch. -/
noncomputable def imageObjective (w : Weights shape) (batch : Batch) : ℝ :=
  (batch.zipIdx.map fun e => imageLoss stack w (read (pair e.1.1 e.1.2 e.2))).sum / batch.length

/-- The coordinate partials of `f` at `w`. -/
noncomputable def partials (f : Weights shape → ℝ) (w : Weights shape) : Weights shape :=
  fun i => fderiv ℝ f w (Pi.single i 1)

/-- A gradient over its Euclidean length over all parameters, taken at least 10⁻³⁰. -/
noncomputable def unitGradient (g : Weights shape) : Weights shape :=
  (max (Real.sqrt (∑ i, g i ^ 2)) (1 / 10 ^ 30))⁻¹ • g

/-- §7: with `modalityNorm` the sum of the two unit gradients, else the gradient of `L_text + L_img`. -/
noncomputable def gradient (modalityNorm : Bool) (w : Weights shape) (batch : Batch) : Weights shape :=
  if modalityNorm then
    unitGradient (partials (fun v => textObjective stack v batch) w) +
      unitGradient (partials (fun v => imageObjective stack v batch) w)
  else partials (fun v => textObjective stack v batch + imageObjective stack v batch) w

/-- §8: weight decay applies to every parameter but δ (`frequency`) and the blocks' κ (`scoreScale`). -/
def decays : Coordinate shape → Bool
  | .frequency .. | .scoreScale .. => false
  | _ => true

/-- §8, `lr`: one-based step `k` of `K`. -/
noncomputable def rate (peak : ℝ) (K k : ℕ) : ℝ :=
  let warm := max 1 (K / 100)
  let cool := K / 10
  let start := K - cool
  if k ≤ start then peak * min 1 ((k : ℝ) / warm)
  else peak / 2 * (1 + Real.cos (Real.pi * ((k - start : ℕ) : ℝ) / (cool + 1)))

/-- The run of §11, `K = 1650`: 16 warm-up steps, the peak from step 1485 on. -/
example (peak : ℝ) : rate peak 1650 1 = peak / 16 ∧ rate peak 1650 1485 = peak ∧
    rate peak 1650 1650 = peak / 2 * (1 + Real.cos (Real.pi * 165 / 166)) := by
  norm_num [rate]
  ring

/-- §8: the last step still moves the weights; the cosine would reach zero only at step `K + 1`. -/
theorem rate_last_pos {peak : ℝ} (hpeak : 0 < peak) {K : ℕ} (hK : 0 < K) : 0 < rate peak K K := by
  simp only [rate]
  split_ifs with h
  · have hw : (0 : ℝ) < (max 1 (K / 100) : ℕ) := by exact_mod_cast lt_max_of_lt_left one_pos
    exact mul_pos hpeak (lt_min one_pos (div_pos (by exact_mod_cast hK) hw))
  · have hc : K - (K - K / 10) = K / 10 := by omega
    rw [hc]
    set c : ℝ := ((K / 10 : ℕ) : ℝ)
    have c0 : 0 ≤ c := Nat.cast_nonneg _
    have hlt : Real.pi * c / (c + 1) < Real.pi := by
      rw [div_lt_iff₀ (by positivity)]
      nlinarith [Real.pi_pos]
    have hcos := Real.cos_lt_cos_of_nonneg_of_le_pi (by positivity) le_rfl hlt
    rw [Real.cos_pi] at hcos
    exact mul_pos (half_pos hpeak) (by linarith)

example : 0 < rate (3 / 1000) 1650 1650 := rate_last_pos (by norm_num) (by norm_num)

/-- §8, `update`: one AdamW step at the rate of step `completed + 1`. The relative-bias
coordinates of `Capri.Weights` are not parameters of the model and stay fixed. -/
noncomputable def update (peak : ℝ) (K : ℕ) (state : TrainState shape) (g : Weights shape) : TrainState shape :=
  ⟨state.completed + 1, fun i =>
    if i.active .leRoPE then
      Grokking.AdamW.scalarNativeStep (9 / 10) (49 / 50) (1 / 100000000) (if decays i then 1 / 10 else 0)
        (rate peak K (state.completed + 1)) (state.coordinates i) (g i)
    else state.coordinates i⟩

/-- δ takes its raw gradient, without clip or decay. -/
theorem update_frequency (peak : ℝ) (K : ℕ) (state : TrainState shape) (g : Weights shape) (j : Band shape) :
    (update peak K state g).coordinates (.frequency j) =
      Grokking.AdamW.scalarNativeStep (9 / 10) (49 / 50) (1 / 100000000) 0
        (rate peak K (state.completed + 1)) (state.coordinates (.frequency j)) (g (.frequency j)) := by
  rfl

/-- §11: one update per nonempty batch, at most `K`. The default peak is `η_max = 0.003`. -/
noncomputable def train (modalityNorm : Bool) (w : Weights shape) (K : ℕ+) (batches : List Batch)
    (peak : ℝ := 3 / 1000) : Option (TrainState shape) :=
  batches.foldlM (fun st batch =>
    if st.completed < (K : ℕ) ∧ 0 < batch.length then
      some (update peak K st (gradient stack modalityNorm st.weights batch))
    else none) (seedState w)

example (w : Weights shape) (img : Image) (c : Fin 10) : (train stack true w 1 [[(img, c)]]).isSome := by
  simp [train, seedState, List.foldlM]

end Transformer.CapriCenti.V2
