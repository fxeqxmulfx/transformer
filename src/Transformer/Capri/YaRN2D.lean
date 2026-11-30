module

public import Transformer.Capri.YaRN

/-!
# Axial LeRoPE with full YaRN

Exact-real specification of `experiments/capri/src/engine/{axial,yarn}.rs`
and `forward_axial_yarn` at 098e915b. Extend Appendix D.2 of LeRoPE
(arXiv:2607.10134v1) by computing the NTK-by-parts ramp on each band's
axis and the single SSMax logit multiplier from the ratio of grid areas.
Grid extents describe the logical grid even when only some sites are present.
-/

@[expose] public section

namespace Transformer.Capri

open RoPE.YaRN

abbrev GridExtent := Fin 2 → ℕ+

def gridArea (extent : GridExtent) : ℕ+ :=
  ⟨(extent 0 : ℕ) * (extent 1 : ℕ), Nat.mul_pos (extent 0).pos (extent 1).pos⟩

/-- The native axial extension uses the same temperature formula as 1D
at the logical area's extension ratio. -/
noncomputable def axialYarnLogitGain (training document : GridExtent) (c : ℝ) : ℝ :=
  yarnLogitGain (gridArea training) (gridArea document) c

variable {s : Shape}

/-- Read the checkpoint at the axis-wise NTK frequencies and area-scaled SSMax gains. -/
noncomputable def axialYarnInferenceWeights (training document : GridExtent) (c : ℝ)
    (w : Weights s) : Weights s :=
  yarnWeightView (fun j => training (bandAxis j)) (fun j => document (bandAxis j))
    (axialYarnLogitGain training document c) w

/-- In the native axial extension of Appendix D.2, the count of learned rotations
and the interpolation ratio are both taken along the band's assigned axis. -/
theorem frequency_yarn2D (training document : GridExtent) (c : ℝ)
    (w : Weights s) (points : List GridPoint) (j : Band s) :
    frequency realOps (.leRoPE2D points) (axialYarnInferenceWeights training document c w) j =
      yarnFrequency (frequency realOps (.leRoPE2D points) w j)
        (contextScale (training (bandAxis j) : ℕ) (document (bandAxis j) : ℕ))
        (training (bandAxis j) : ℕ) :=
  frequency_yarnWeightView _ _ _ w j

/-- At fixed query and visible rows, full axial YaRN multiplies the
interpolated SSMax scores by the area-derived gain before softmax. -/
theorem headScores_yarn2D (training document : GridExtent) (c : ℝ) (w : Weights s)
    (points : List GridPoint) (l : Layer s) (h : Head s) (t : ℕ) (query : Row s ℝ)
    (visible : Fin (t + 1) → Row s ℝ) (u : Fin (t + 1)) :
    headScores realOps (.leRoPE2D points) (axialYarnInferenceWeights training document c w)
        l h t query visible u =
      axialYarnLogitGain training document c *
        headScores realOps (.leRoPE2D points) (axialYarnInferenceWeights training document 0 w)
          l h t query visible u := by
  have positioned (i : ℕ) (x : HeadChannel s → ℝ) :
      positionedHead realOps (.leRoPE2D points) (axialYarnInferenceWeights training document c w) i x =
        positionedHead realOps (.leRoPE2D points) (axialYarnInferenceWeights training document 0 w) i x := by
    funext ⟨side, band⟩
    simp only [positionedHead, frequency_yarn2D]
  simp only [headScores, reduceCtorEq, ite_false]
  rw [positioned, positioned]
  simp only [axialYarnInferenceWeights, yarnWeightView, realOps]
  rw [show axialYarnLogitGain training document 0 = 1 by simp [axialYarnLogitGain, yarnLogitGain],
    one_mul]
  ring

/-- Both axial factors are neutral when both sides fit their training extents. -/
theorem axialYarnInferenceWeights_of_le (training document : GridExtent)
    (c : ℝ) (w : Weights s)
    (h : ∀ a, (document a : ℕ) ≤ (training a : ℕ)) :
    axialYarnInferenceWeights training document c w = w := by
  have area : (gridArea document : ℕ) ≤ (gridArea training : ℕ) :=
    Nat.mul_le_mul (h 0) (h 1)
  unfold axialYarnInferenceWeights axialYarnLogitGain
  rw [yarnLogitGain_of_le _ _ _ area]
  exact yarnWeightView_of_le _ _ w (fun j => h (bandAxis j))

/-- Full axial YaRN at an actual position in the supplied point sequence. -/
noncomputable def forwardYarn2D (w : Weights s) (tokens : ℕ → Token s)
    (points : List GridPoint) (training document : GridExtent) (t : Fin points.length)
    (passes : MiddlePasses := trainedPasses) (c : ℝ := 1 / 10) : Token s → ℝ :=
  logits realOps (.leRoPE2D points) passes
    (axialYarnInferenceWeights training document c w) tokens t.val

/-- With both sides within training, axial inference gives the native LeRoPE logits. -/
theorem forwardYarn2D_of_le (w : Weights s) (tokens : ℕ → Token s)
    (points : List GridPoint) (training document : GridExtent) (t : Fin points.length)
    (passes : MiddlePasses) (c : ℝ) (h : ∀ a, (document a : ℕ) ≤ (training a : ℕ)) :
    forwardYarn2D w tokens points training document t passes c =
      logits realOps (.leRoPE2D points) passes w tokens t.val := by
  unfold forwardYarn2D
  rw [axialYarnInferenceWeights_of_le _ _ _ _ h]

private def tiny : Shape := ⟨10, 1, 16, 2, 7, none⟩

example : axialYarnLogitGain (fun _ => 4) (fun a => if a = 0 then 8 else 16) (1 / 10) =
    yarnLogitGain 16 128 (1 / 10) := by
  rfl

example (w : Weights tiny) : axialYarnInferenceWeights (fun _ => 2) (fun _ => 2) (1 / 10) w = w :=
  axialYarnInferenceWeights_of_le _ _ _ _ (by intro a; decide)

example (w : Weights tiny) (tokens : ℕ → Token tiny) :
    forwardYarn2D w tokens [(0, 0), (0, 1)] (fun _ => 2) (fun _ => 2) 1 1 =
      logits realOps (.leRoPE2D [(0, 0), (0, 1)]) 1 w tokens 1 :=
  forwardYarn2D_of_le w tokens _ _ _ 1 1 _ (by intro a; decide)

end Transformer.Capri
