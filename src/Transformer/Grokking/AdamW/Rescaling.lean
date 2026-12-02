module

public import Transformer.Grokking.AdamW.ScalarRecurrence

/-!
# AdamW on rescaled coordinates

Source: “Can we drop the √2 from Capri-norm’s embeddings?” in
`experiments/rotate90_analytic/blog/src/embedding-scale.ts`, and native AdamW at 88aa892
(`scalarNativeStep`).

Start a coordinate `c > 0` times larger and give it gradients `c` times smaller. AdamW
then moves it exactly `c` times as far as the unscaled coordinate moves with learning rate
`rate / c`, decay `c * decay` and epsilon `c * eps`. Its first moment is `1 / c` and its
second moment `1 / c²` times the unscaled one. The decay factor `1 - rate * decay` is the
same in both runs. `coordinateRun_rescale` extends the step to whole runs on any coordinate
type, with one scale per coordinate and a gradient oracle for each step.
-/

@[expose] public section

namespace Transformer.Grokking.AdamW

/-- A coordinate `c` times larger, with the buffers of gradients `c` times smaller. -/
noncomputable def ScalarState.rescale (c : ℝ) (s : ScalarState) : ScalarState :=
  ⟨c * s.parameter, s.moment / c, s.variance / c ^ 2, s.clock⟩

/-- Rescaling a fresh coordinate rescales only its parameter. -/
theorem rescale_seeded (c p : ℝ) :
    (seededScalarState p).rescale c = seededScalarState (c * p) := by
  simp [ScalarState.rescale, seededScalarState]

/-- The adaptive direction ignores a common positive scale of the buffers and the gradient
once epsilon carries the same scale. -/
theorem nextBufferDirection_rescale {c : ℝ} (hc : 0 < c) (b1 b2 eps m v g : ℝ) (k : ℕ) :
    nextBufferDirection b1 b2 eps (m / c) (v / c ^ 2) (g / c) k =
      nextBufferDirection b1 b2 (c * eps) m v g k := by
  unfold nextBufferDirection
  have hc0 : c ≠ 0 := hc.ne'
  have hnum : (b1 * (m / c) + (1 - b1) * (g / c)) / (1 - b1 ^ (k + 1)) =
      (b1 * m + (1 - b1) * g) / (1 - b1 ^ (k + 1)) / c := by ring
  have hvar : (b2 * (v / c ^ 2) + (1 - b2) * (g / c) ^ 2) / (1 - b2 ^ (k + 1)) =
      (b2 * v + (1 - b2) * g ^ 2) / (1 - b2 ^ (k + 1)) / c ^ 2 := by ring
  have hden : ∀ x : ℝ, Real.sqrt (x / c ^ 2) + eps = (Real.sqrt x + c * eps) / c := by
    intro x
    rw [Real.sqrt_div' x (sq_nonneg c), Real.sqrt_sq hc.le, add_div, mul_div_cancel_left₀ _ hc0]
  rw [hnum, hvar, hden, div_div_div_cancel_right₀ hc0]

/-- One native AdamW step on a coordinate `c` times larger, with a gradient `c` times
smaller, is `c` times the step with learning rate `rate / c`, decay `c * decay` and
epsilon `c * eps`. -/
theorem scalarNativeStep_rescale {c : ℝ} (hc : 0 < c) (b1 b2 eps decay rate g : ℝ)
    (s : ScalarState) :
    scalarNativeStep b1 b2 eps decay rate (s.rescale c) (g / c) =
      (scalarNativeStep b1 b2 (c * eps) (c * decay) (rate / c) s g).rescale c := by
  have hc0 : c ≠ 0 := hc.ne'
  have hd := nextBufferDirection_rescale hc b1 b2 eps s.moment s.variance g s.clock
  simp only [scalarNativeStep, ScalarState.rescale, ScalarState.mk.injEq] at hd ⊢
  refine ⟨?_, by ring, by ring, trivial⟩
  rw [hd]
  field_simp

variable {ι : Type*}

/-- AdamW on every coordinate of `ι` at once, from the parameters `start`. Step `t` reads
the gradient `grad t` at the current parameters, so a fixed minibatch schedule is a choice
of oracle. Epsilon, decay and the learning rate may differ between coordinates. -/
noncomputable def coordinateRun (grad : ℕ → (ι → ℝ) → ι → ℝ) (b1 b2 : ℝ)
    (eps decay : ι → ℝ) (rate : ℕ → ι → ℝ) (start : ι → ℝ) : ℕ → ι → ScalarState
  | 0 => fun i => seededScalarState (start i)
  | t + 1 => fun i =>
      let s := coordinateRun grad b1 b2 eps decay rate start t
      scalarNativeStep b1 b2 (eps i) (decay i) (rate t i) (s i)
        (grad t (fun j => (s j).parameter) i)

/-- If every gradient at `s * w` is the gradient at `w` divided by `s`, AdamW from
`s * start` stays `s` times the run from `start` whose coordinate `i` uses learning rate
`rate / s i`, decay `s i * decay` and epsilon `s i * eps`. -/
theorem coordinateRun_rescale {s : ι → ℝ} (hs : ∀ i, 0 < s i)
    {grad : ℕ → (ι → ℝ) → ι → ℝ}
    (hgrad : ∀ t w i, grad t (fun j => s j * w j) i = grad t w i / s i)
    (b1 b2 : ℝ) (eps decay : ι → ℝ) (rate : ℕ → ι → ℝ) (start : ι → ℝ) (t : ℕ) (i : ι) :
    coordinateRun grad b1 b2 eps decay rate (fun j => s j * start j) t i =
      (coordinateRun grad b1 b2 (fun j => s j * eps j) (fun j => s j * decay j)
        (fun n j => rate n j / s j) start t i).rescale (s i) := by
  induction t generalizing i with
  | zero => exact (rescale_seeded (s i) (start i)).symm
  | succ t ih =>
    have hrun := funext ih
    have hpar : (fun j => (coordinateRun grad b1 b2 eps decay rate
        (fun j => s j * start j) t j).parameter) = fun j => s j *
          (coordinateRun grad b1 b2 (fun j => s j * eps j) (fun j => s j * decay j)
            (fun n j => rate n j / s j) start t j).parameter := by
      funext j
      rw [ih j]
      rfl
    simp only [coordinateRun]
    rw [hpar, hgrad, hrun]
    exact scalarNativeStep_rescale (hs i) _ _ _ _ _ _ _

example : (seededScalarState 3).rescale 2 = seededScalarState (2 * 3) := rescale_seeded 2 3

example : scalarNativeStep (9 / 10) (98 / 100) (1 / 10 ^ 8) (1 / 10 ^ 4) (1 / 10)
      ((seededScalarState 1).rescale (Real.sqrt 2)) (1 / Real.sqrt 2) =
    (scalarNativeStep (9 / 10) (98 / 100) (Real.sqrt 2 * (1 / 10 ^ 8))
      (Real.sqrt 2 * (1 / 10 ^ 4)) (1 / 10 / Real.sqrt 2) (seededScalarState 1) 1).rescale
        (Real.sqrt 2) :=
  scalarNativeStep_rescale (by positivity) _ _ _ _ _ _ _

/-- A gradient that vanishes everywhere satisfies the scaling hypothesis for any scales. -/
example (t : ℕ) (i : Fin 2) :
    coordinateRun (fun _ _ _ => 0) (9 / 10) (98 / 100) (fun _ => 1 / 10 ^ 8)
        (fun _ => 1 / 10 ^ 4) (fun _ _ => 1 / 10) (fun j => (fun _ => (2 : ℝ)) j * 1) t i =
      (coordinateRun (fun _ _ _ => 0) (9 / 10) (98 / 100)
        (fun j => (fun _ => (2 : ℝ)) j * (1 / 10 ^ 8))
        (fun j => (fun _ => (2 : ℝ)) j * (1 / 10 ^ 4))
        (fun _ j => 1 / 10 / (fun _ => (2 : ℝ)) j) (fun _ => 1) t i).rescale 2 :=
  coordinateRun_rescale (fun _ => two_pos) (fun _ _ _ => by simp) _ _ _ _ _ _ t i

end Transformer.Grokking.AdamW
