module

public import Transformer.Capri.Audio
public import Transformer.Capri.Choice

/-!
# A 4D volume and audio query with a closed choice output

The top coordinates are depth, row, column and track. Voxels occupy track
zero. Each PCM block is summarized by the same Capri with its local
frame, channel and byte coordinates. Its summary enters at a positive
track. The query emits the ordinary vocabulary logits, then the closed
choice readout filters them. For the synthetic task and its PCM blocks,
see `experiments/capri/src/engine/volume_choice`. The axial YaRN recipe
uses LeRoPE Appendix D.2, arXiv:2607.10134v1.
-/

@[expose] public section

namespace Transformer.Capri.VolumeChoice

structure Site where
  depth : ℤ
  row : ℤ
  column : ℤ

def Site.point (site : Site) (track : ℤ) : AxialPoint 4 :=
  Vector.ofFn fun a =>
    match a.val with
    | 0 => site.depth
    | 1 => site.row
    | 2 => site.column
    | _ => track

/-- The experiment assigns one separate lane for each frame/channel word.
Even lane numbers leave the voxel lane zero and a fixed separation. -/
def track (f : Audio.Format) (sample : Fin (f.frames : ℕ) × Fin (f.channels : ℕ)) : ℕ+ :=
  ⟨2 * (finProdFinEquiv sample).val + 2, by omega⟩

/-- Packing the audio frame and channel into one axis preserves their identity. -/
theorem track_injective (f : Audio.Format) : Function.Injective (track f) := by
  intro a b h
  apply finProdFinEquiv.injective
  apply Fin.ext
  have e := congrArg Subtype.val h
  change 2 * (finProdFinEquiv a).val + 2 = 2 * (finProdFinEquiv b).val + 2 at e
  omega

structure Markers (s : Shape) where
  audio : Token s
  summary : Token s
  query : Token s

inductive Observation (s : Shape)
  | voxel (site : Site) (token : Token s)
  | sound (site : Site) (track : ℕ+) (input : ND.Input s 3)

variable {s : Shape}

/-- A frame/channel word keeps its actual PCM byte encoding when put on
a lane in the upper scene. -/
def audioWord (book : Audio.Codebook s) (f : Audio.Format) (samples : Audio.Samples f Audio.Sample)
    (site : Site) (word : Fin (f.frames : ℕ) × Fin (f.channels : ℕ)) : Observation s :=
  .sound site (track f word)
    (Audio.encode book ⟨1, 1, f.rate⟩ (fun _ _ => samples word.1 word.2))

def Observation.point : Observation s → AxialPoint 4
  | .voxel site _ => site.point 0
  | .sound site lane _ => site.point (lane : ℕ)

noncomputable def Observation.row (w : Weights s) (ids : Markers s)
    (audioTraining : AxialExtent 3) (passes : MiddlePasses) : Observation s → Row s ℝ
  | .voxel _ token => embedRow w token
  | .sound _ _ input => embedRow w ids.audio + input.summarize w audioTraining ids.summary passes

structure Extents where
  audioTraining : AxialExtent 3
  volumeTraining : AxialExtent 4
  volumeDocument : AxialExtent 4

/-- Read the tied logits at the single choice query after the observations.
The same weight argument reaches every media encoder and the top call. -/
noncomputable def scores (w : Weights s) (ids : Markers s) (extent : Extents)
    (observations : List (Observation s)) (query : AxialPoint 4)
    (passes : MiddlePasses := trainedPasses) : Token s → ℝ :=
  let rows := observations.map (Observation.row w ids extent.audioTraining passes)
  let points := observations.map Observation.point ++ [query]
  let weightView := axialYarnWeights extent.volumeTraining extent.volumeDocument (1 / 10) w
  logitsRows realOps (.leRoPEND 4 points) passes weightView
    (fun i => rows[i]?.getD (embedRow w ids.query)) rows.length

/-- Ordinary next-token cross-entropy over the whole vocabulary, as used
to teach the task before applying the frozen choice interface. -/
noncomputable def labelLoss (logits : Token s → ℝ) (label : Token s) : ℝ :=
  Real.log (∑ token, Real.exp (logits token)) - logits label

/-- Return a closed-choice distribution from one shared 4D query. -/
noncomputable def decide (w : Weights s) (ids : Markers s) (extent : Extents)
    (observations : List (Observation s)) (query : AxialPoint 4) (options : Choice.Options s)
    (passes : MiddlePasses := trainedPasses) : Choice.Response s :=
  Choice.read options (scores w ids extent observations query passes)

/-- The exact-real 4D readout is normalized on the requested options. -/
theorem decide_sum (w : Weights s) (ids : Markers s) (extent : Extents)
    (observations : List (Observation s)) (query : AxialPoint 4) (options : Choice.Options s)
    (passes : MiddlePasses) :
    ∑ token ∈ options.tokens, (decide w ids extent observations query options passes).probabilities token = 1 :=
  Choice.sum_probability options (scores w ids extent observations query passes)

private def toy : Shape := ⟨269, 2, 16, 3, 9, none⟩
private def site : Site := ⟨3, 2, 1⟩
private def audio : Audio.Format := ⟨2, 2, 16000⟩
private def word : ND.Input toy 3 :=
  Audio.encode ⟨0, by decide⟩ ⟨1, 1, 16000⟩ (fun _ _ => 32768)
private def ids : Markers toy := ⟨258, 259, 260⟩
private def extents : Extents := ⟨(⟨1, 1, 16000⟩ : Audio.Format).extent, fun _ => 9, fun _ => 9⟩
private def options : Choice.Options toy := ⟨{261, 262}, ⟨261, by decide⟩⟩

example : track audio (0, 0) = 2 ∧ track audio (1, 1) = 8 := by decide

example : (Observation.voxel (s := toy) site 256).point.get 3 = 0 := by decide

example : (Observation.sound site 8 word).point.get 3 = 8 := by decide

example : (audioWord (s := toy) ⟨0, by decide⟩ audio (fun _ _ => 32768) site (1, 1)).point.get 3 =
    8 := by decide

example (w : Weights toy) :
    ∑ q ∈ options.tokens,
      (decide w ids extents [.voxel site 256, .sound site 8 word] (site.point 8) options 1).probabilities q = 1 :=
  decide_sum w ids extents _ _ options 1

end Transformer.Capri.VolumeChoice
