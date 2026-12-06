module

public import Transformer.LFM3.Vision

/-!
# Causal audio encoder

Liquid AI, LFM3 technical report (arXiv:2612.00514), §4.2 and Figure 7.
The audio encoder uses the LFM2 pre-norm block. The released configuration's
nominal FFN dimension 2560 is adjusted to 1792 by the LFM2 implementation.
-/

@[expose] public section

namespace Transformer.LFM3

open scoped BigOperators

def audioSchedule : List MixerKind :=
  [.convolution, .convolution, .window, .convolution, .convolution, .window,
   .convolution, .convolution, .window, .convolution, .convolution, .window,
   .convolution, .convolution, .window, .window, .window]

/-- §4.2 uses ten kernel-3 convolutions and seven windowed attention layers. -/
theorem audio_layer_counts :
    audioSchedule.length = 17 ∧
      audioSchedule.count .convolution = 10 ∧ audioSchedule.count .window = 7 := by decide

def halfLength (n : ℕ) : ℕ := (n + 1) / 2

def audioLength (n : ℕ) : ℕ := halfLength (halfLength (halfLength n))

/-- §4.2, three stride-two stages give one token per eight feature frames,
rounding up for the final partially filled group in the released processor. -/
theorem audio_length (n : ℕ) : audioLength n = (n + 7) / 8 := by
  unfold audioLength halfLength
  omega

example : audioLength 17 = 3 := by decide

noncomputable section

/-- Periodic Hann window, shared by the two audio frontends. -/
def hann (width sample : ℕ) : ℝ :=
  (1 - Real.cos (2 * Real.pi * sample / width)) / 2

/-- §4.2 at 16 kHz: apply a 400-sample periodic Hann window every 160 samples.
The fixed Slaney filter bank is supplied as a 128 × 201 matrix. The caller
supplies length-aligned frames and zero-pads the final frame as needed. -/
def logMel {frames : ℕ} (filters : Fin 128 → Vec 201)
    (samples : ℕ → ℝ) (t : Fin frames) : Vec 128 :=
  let spectrum := fun (k : Fin 201) =>
    let phase := fun (i : Fin 400) => 2 * Real.pi * k.val * i.val / 400
    let sample := fun (i : Fin 400) => hann 400 i.val * samples (160 * t.val + i.val)
    (∑ i, sample i * Real.cos (phase i)) ^ 2 + (∑ i, sample i * Real.sin (phase i)) ^ 2
  fun bin =>
    let power := project filters spectrum bin
    (Real.log (max (1 / 1000000000000) power) / Real.log 10 + 4) / 4

abbrev AudioMap (time mel channels : ℕ) := Fin time → Fin mel → Vec channels

/-- One 3 × 3 stride-two convolution, with padding one on both axes. -/
def strideSample {time mel channels : ℕ} (x : AudioMap time mel channels)
    (t : Fin (halfLength time)) (m : Fin (halfLength mel)) (o : SpatialOffset) :
    Vec channels :=
  let f := 2 * m.val + o.1.val
  let s := 2 * t.val + o.2.val
  if h : 0 < s ∧ s ≤ time ∧ 0 < f ∧ f ≤ mel then
    x ⟨s - 1, by omega⟩ ⟨f - 1, by omega⟩
  else 0

structure AudioDownsampler where
  first : Fin 256 → SpatialOffset → ℝ
  firstBias : Vec 256
  depthwise : Fin 2 → Fin 256 → SpatialOffset → ℝ
  depthBias : Fin 2 → Vec 256
  pointwise : Fin 2 → Affine 256 256
  output : (Fin 768 → (Fin 256 × Fin 16) → ℝ) × Vec 768

def AudioDownsampler.separable {time mel : ℕ} (w : AudioDownsampler)
    (stage : Fin 2) (x : AudioMap time mel 256) :
    AudioMap (halfLength time) (halfLength mel) 256 :=
  fun t m =>
    let depth := fun c =>
      w.depthBias stage c + ∑ o, w.depthwise stage c o * strideSample x t m o c
    let projected := affine (w.pointwise stage) depth
    fun c => Transformer.Landscape.Neural.silu (projected c)

/-- The first convolution is dense (one input channel); the next two are
depthwise-separable. The last affine map reads channels before mel bins. -/
def AudioDownsampler.forward {n : ℕ} (w : AudioDownsampler) (x : Feature (Fin n) 128) :
    Feature (Fin (audioLength n)) 768 :=
  let input : AudioMap n 128 1 := fun t m _ => x t m
  let first : AudioMap (halfLength n) 64 256 := fun t m c =>
    Transformer.Landscape.Neural.silu
      (w.firstBias c + ∑ o, w.first c o * strideSample input t m o 0)
  let third := w.separable 1 (w.separable 0 first)
  fun t => project w.output.1 (fun (c, m) => third t m c) + w.output.2

def AudioMixer : MixerKind → Type
  | .convolution => ConvWeights 768 (Fin 3)
  | .window | .global => AttentionWeights 768 4 2 48

def audioMix {n : ℕ} (kind : MixerKind) (w : AudioMixer kind)
    (x : Feature (Fin n) 768) : Feature (Fin n) 768 :=
  match kind with
  | .convolution => ConvWeights.forward w causalNeighbor x
  | .window | .global => AttentionWeights.forward w normEps (windowKeys 32)
      (fun t => rotaryAngle 1000000 48 t.val) (fun _ _ => 1) x

structure AudioEncoderWeights where
  downsample : AudioDownsampler
  layers : (i : Fin audioSchedule.length) →
    LayerWeights 768 1792 (AudioMixer (audioSchedule.get i)) false
  finalNorm : Vec 768
  projectorNormScale : Vec 768
  projectorNormBias : Vec 768
  projectorFirst : Affine 768 Width
  projectorLast : Affine Width Width

/-- §4.2 and Figure 7, from one unpadded log-mel sequence to language embeddings. -/
def AudioEncoderWeights.encode {n : ℕ} (w : AudioEncoderWeights)
    (features : Feature (Fin n) 128) : Feature (Fin (audioLength n)) Width :=
  let x := runStack (fun i =>
    (w.layers i).forward normEps (audioMix (audioSchedule.get i))) (w.downsample.forward features)
  fun t =>
    let y := centeredNorm normEps w.projectorNormScale w.projectorNormBias
      (rms normEps w.finalNorm (x t))
    let hidden := affine w.projectorFirst y
    affine w.projectorLast (fun c => gelu (hidden c))

end

end Transformer.LFM3
