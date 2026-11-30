module

public import Transformer.Capri.YaRN2D
public import Mathlib.Algebra.Order.BigOperators.GroupWithZero.Finset
public import Mathlib.Algebra.BigOperators.Fin

/-!
# Axial video coordinates and full YaRN in Capri

Source: `experiments/capri/src/engine/{axial,yarn}.rs`. A band follows
axis `j % D`, retains its learned LeRoPE frequency, and uses NTK-by-parts
along that axis. The full logit gain of LeRoPE Appendix D.2
(arXiv:2607.10134v1) uses the logical hypervolume ratio. Raster order
makes time the outer axis of a video, while decoder visibility follows
the sequence index. The sparse video experiment supplies its own point
sequence for the observed prefix and two later readouts.
-/

@[expose] public section

open scoped BigOperators

namespace Transformer.Capri

open RoPE.YaRN

abbrev AxialExtent (axes : ℕ+) := Fin (axes : ℕ) → ℕ+

def gridVolume {axes : ℕ+} (extent : AxialExtent axes) : ℕ+ :=
  ⟨∏ a, (extent a : ℕ), Finset.prod_pos (fun a _ => (extent a).pos)⟩

/-- The hypervolume used by axial YaRN specializes to the 2D area. -/
theorem gridVolume_two (extent : GridExtent) : gridVolume (axes := 2) extent = gridArea extent := by
  apply Subtype.ext
  change (∏ a : Fin 2, (extent a : ℕ)) = (extent 0 : ℕ) * (extent 1 : ℕ)
  exact Fin.prod_univ_two (fun a => (extent a : ℕ))

/-- The last axis advances first. In video the first axis is time. -/
def rasterPoint {axes : ℕ+} (extent : AxialExtent axes) (i : ℕ) : AxialPoint axes :=
  Vector.ofFn fun a =>
    let stride := ∏ b, if a < b then (extent b : ℕ) else 1
    ((i / stride % (extent a : ℕ) : ℕ) : ℤ)

def rasterPoints {axes : ℕ+} (extent : AxialExtent axes) : List (AxialPoint axes) :=
  (List.range (gridVolume extent : ℕ)).map (rasterPoint extent)

/-- Raster decoding allocates one sequence position per site. -/
theorem rasterPoints_length {axes : ℕ+} (extent : AxialExtent axes) :
    (rasterPoints extent).length = (gridVolume extent : ℕ) := by
  simp [rasterPoints]

/-- Full logit temperature uses the extension in the product of all extents. -/
noncomputable def axialYarnGain {axes : ℕ+} (training document : AxialExtent axes)
    (c : ℝ) : ℝ :=
  yarnLogitGain (gridVolume training) (gridVolume document) c

variable {s : Shape} {axes : ℕ+}

noncomputable def axialYarnWeights (training document : AxialExtent axes) (c : ℝ)
    (w : Weights s) : Weights s :=
  yarnWeightView (fun j => training (axialBandAxis axes j))
    (fun j => document (axialBandAxis axes j)) (axialYarnGain training document c) w

/-- Appendix D.2's interpolation uses the band's axis and learned frequency. -/
theorem frequency_yarnND (training document : AxialExtent axes) (c : ℝ)
    (w : Weights s) (points : List (AxialPoint axes)) (j : Band s) :
    frequency realOps (.leRoPEND axes points) (axialYarnWeights training document c w) j =
      yarnFrequency (frequency realOps (.leRoPEND axes points) w j)
        (contextScale (training (axialBandAxis axes j) : ℕ) (document (axialBandAxis axes j) : ℕ))
        (training (axialBandAxis axes j) : ℕ) :=
  frequency_yarnWeightView _ _ _ w j

/-- Full YaRN's logit gain multiplies each interpolated score before softmax. -/
theorem headScores_yarnND (training document : AxialExtent axes) (c : ℝ) (w : Weights s)
    (points : List (AxialPoint axes)) (l : Layer s) (h : Head s) (t : ℕ)
    (query : Row s ℝ) (visible : Fin (t + 1) → Row s ℝ) (u : Fin (t + 1)) :
    headScores realOps (.leRoPEND axes points) (axialYarnWeights training document c w)
        l h t query visible u =
      axialYarnGain training document c *
        headScores realOps (.leRoPEND axes points) (axialYarnWeights training document 0 w)
          l h t query visible u := by
  have positioned (i : ℕ) (x : HeadChannel s → ℝ) :
      positionedHead realOps (.leRoPEND axes points) (axialYarnWeights training document c w) i x =
        positionedHead realOps (.leRoPEND axes points) (axialYarnWeights training document 0 w) i x := by
    funext ⟨side, band⟩
    simp only [positionedHead, frequency_yarnND]
  simp only [headScores, reduceCtorEq, ite_false]
  rw [positioned, positioned]
  simp only [axialYarnWeights, yarnWeightView, realOps]
  rw [show axialYarnGain training document 0 = 1 by simp [axialYarnGain, yarnLogitGain], one_mul]
  ring

/-- If every axis fits, the axial inference weight view is the checkpoint. -/
theorem axialYarnWeights_of_le (training document : AxialExtent axes) (c : ℝ) (w : Weights s)
    (h : ∀ a, (document a : ℕ) ≤ (training a : ℕ)) :
    axialYarnWeights training document c w = w := by
  have volume : (gridVolume document : ℕ) ≤ (gridVolume training : ℕ) := by
    change (∏ a, (document a : ℕ)) ≤ ∏ a, (training a : ℕ)
    exact Finset.prod_le_prod (s := Finset.univ) (fun a _ => h a)
  unfold axialYarnWeights axialYarnGain
  rw [yarnLogitGain_of_le _ _ _ volume]
  exact yarnWeightView_of_le _ _ w (fun j => h (axialBandAxis axes j))

/-- Predict one token using the supplied coordinates and full axial YaRN. -/
noncomputable def forwardYarnND (w : Weights s) (tokens : ℕ → Token s)
    (points : List (AxialPoint axes)) (training document : AxialExtent axes) (t : Fin points.length)
    (passes : MiddlePasses := trainedPasses) (c : ℝ := 1 / 10) : Token s → ℝ :=
  logits realOps (.leRoPEND axes points) passes (axialYarnWeights training document c w) tokens t.val

/-- With fixed geometry, future tokens cannot affect a video readout. -/
theorem forwardYarnND_agree (w : Weights s) (x y : ℕ → Token s)
    (points : List (AxialPoint axes)) (training document : AxialExtent axes) (t : Fin points.length)
    (passes : MiddlePasses) (c : ℝ) (h : InklingLoop.Agree t.val x y) :
    forwardYarnND w x points training document t passes c =
      forwardYarnND w y points training document t passes c :=
  logits_agree realOps (.leRoPEND axes points) passes (axialYarnWeights training document c w)
    t.val x y h t.val (Nat.le_refl _)

private def tiny : Shape := ⟨10, 2, 16, 2, 8, none⟩

example : (rasterPoint (axes := 3) (fun _ => 2) 4).get 0 = 1 := by decide

example : (rasterPoint (axes := 4) (fun _ => 2) 8).get 0 = 1 := by decide

example : (rasterPoint (axes := 4) (fun _ => 2) 4).get 1 = 1 := by decide

example : (rasterPoint (axes := 5) (fun _ => 2) 16).get 0 = 1 := by decide

example (w : Weights tiny) :
    axialYarnWeights (axes := 4) (fun _ => 5) (fun _ => 5) (1 / 10) w = w :=
  axialYarnWeights_of_le _ _ _ w (fun _ => Nat.le_refl 5)

private def firstVideo : List (AxialPoint 3) := rasterPoints (fun _ => 2)
private def firstSite : Fin firstVideo.length := ⟨0, by decide⟩

example (w : Weights tiny) :
    forwardYarnND w (fun _ => 0) firstVideo (fun _ => 2) (fun _ => 2) firstSite 1 =
      forwardYarnND w (fun i => if i = 0 then 0 else 1)
        firstVideo (fun _ => 2) (fun _ => 2) firstSite 1 := by
  apply forwardYarnND_agree
  intro i hi
  change i ≤ 0 at hi
  have : i = 0 := by omega
  simp [this]

end Transformer.Capri
