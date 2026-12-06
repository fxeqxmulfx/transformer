module

public import Transformer.LFM3.AudioEncoder

/-!
# LiquidCodec

Liquid AI, LFM3 technical report (arXiv:2612.00514), §4.3, Figure 8 and
Appendix H, Table 51. The public codec configuration supplies the dimensions
and the released implementation specifies the spectral frontend and synthesis.
-/

@[expose] public section

namespace Transformer.LFM3

open scoped BigOperators

abbrev Codebook := Fin 12
abbrev CodecCode := Fin 2016
abbrev CodecFrame := Codebook → CodecCode
abbrev Spectrum := Fin 641 → ℝ × ℝ

def codecSchedule (attention : MixerKind) : List MixerKind :=
  [.convolution, .convolution, attention, .convolution, attention, .convolution,
   attention, .convolution]

/-- §4.3, Table 51. Both codec trunks have eight layers, five of them convolutions. -/
theorem codec_layer_counts :
    (codecSchedule .global).length = 8 ∧
      (codecSchedule .global).count .convolution = 5 ∧
      (codecSchedule .window).count .window = 3 := by decide

def fsqLevels (i : Fin 4) : ℕ := (![8, 7, 6, 6] : Fin 4 → ℕ) i
def fsqBasis (i : Fin 4) : ℕ := (![1, 8, 56, 336] : Fin 4 → ℕ) i

/-- §4.3, Table 51. The four FSQ radices give 2016 codes in each group. -/
theorem codec_codebook_size : List.prod [fsqLevels 0, fsqLevels 1, fsqLevels 2, fsqLevels 3] =
    2016 := by decide

noncomputable section

/-- The finite scalar quantizer bounds a real latent then rounds to nearest,
with ties to even. The integer digit shifts the signed level by half its radix. -/
def fsqDigit (i : Fin 4) (x : ℝ) : ℕ :=
  let level := fsqLevels i
  let half := ((level : ℝ) - 1) * (1 + 1 / 1000) / 2
  let offset : ℝ := if level % 2 = 0 then 1 / 2 else 0
  let ratio := offset / half
  let shift := Real.log ((1 + ratio) / (1 - ratio)) / 2
  let e := Real.exp (2 * (x + shift))
  let bounded := (e - 1) / (e + 1) * half - offset
  let left := ⌊bounded⌋
  let rounded := if bounded - left < 1 / 2 ∨
      (bounded - left = 1 / 2 ∧ left % 2 = 0) then left else left + 1
  min (level - 1) ((rounded + (level / 2 : ℕ)).toNat)

def packCode (digits : Fin 4 → ℕ) : CodecCode :=
  let code := ∑ i, digits i * fsqBasis i
  ⟨code % 2016, Nat.mod_lt _ (by decide)⟩

def unpackCode (code : CodecCode) (i : Fin 4) : ℝ :=
  let radix := fsqLevels i
  (((code.val / fsqBasis i % radix : ℕ) : ℝ) - (radix / 2 : ℕ)) / (radix / 2 : ℕ)

/-- A periodic Hann-windowed spectrum, with the released reflect padding of
480 samples at either end. The input has already been padded to whole frames. -/
def codecSTFT {frames : ℕ} (samples : Fin (1920 * frames) → ℝ)
    (t : Fin (6 * frames)) : Spectrum :=
  let read := fun i =>
    let length := 1920 * frames
    let index := if i < 480 then 480 - i
      else if i < length + 480 then i - 480 else 2 * length + 479 - i - 1
    if h : index < length then samples ⟨index, h⟩ else 0
  fun k =>
    let phase := fun (j : Fin 1280) => 2 * Real.pi * k.val * j.val / 1280
    let sample := fun (j : Fin 1280) => hann 1280 j.val * read (320 * t.val + j.val)
    (∑ j, sample j * Real.cos (phase j), -(∑ j, sample j * Real.sin (phase j)))

def spectralFeatures (z : Spectrum) (i : Fin 3 × Fin 641) : ℝ :=
  let (real, imag) := z i.2
  let magnitude := Real.sqrt (real ^ 2 + imag ^ 2)
  if i.1 = 0 then Real.log (1 + magnitude)
  else (if i.1 = 1 then real else imag) / max normEps magnitude

/-- Inverse real DFT and window-square-normalized overlap-add, trimmed by
480 samples on each side as in the released batch decoder. -/
def codecISTFT {frames : ℕ} (spectra : Fin (6 * frames) → Spectrum)
    (sample : Fin (1920 * frames)) : ℝ :=
  let atSample := sample.val + 480
  let covers := (Finset.univ : Finset (Fin (6 * frames))).filter fun t =>
    320 * t.val ≤ atSample ∧ atSample < 320 * t.val + 1280
  let offset := fun (t : Fin (6 * frames)) => atSample - 320 * t.val
  let inv := fun t =>
    (∑ k : Fin 641,
      let (re, im) := spectra t k
      let phase := 2 * Real.pi * k.val * offset t / 1280
      let symmetry : ℝ := if k = 0 ∨ k = 640 then 1 else 2
      symmetry * (re * Real.cos phase - im * Real.sin phase)) / 1280
  (∑ t ∈ covers, hann 1280 (offset t) * inv t) /
    ∑ t ∈ covers, hann 1280 (offset t) ^ 2

structure CodecTrunk (attention : MixerKind) where
  layers : (i : Fin (codecSchedule attention).length) →
    TemporalLayer 512 2304 7 2 4 32 true ((codecSchedule attention).get i)
  finalNorm : Vec 512

def CodecTrunk.forward {n : ℕ} {kind : MixerKind} (w : CodecTrunk kind)
    (keys : Fin n → Finset (Fin n)) (x : Feature (Fin n) 512) : Feature (Fin n) 512 :=
  let hidden := runStack (fun i =>
    (w.layers i).forward normEps (temporalMix ((codecSchedule kind).get i) keys
      (fun t => rotaryAngle 1000000 32 t.val))) x
  fun t => rms normEps w.finalNorm (hidden t)

structure CodecEncoder where
  input : (Fin 256 → (Fin 3 × Fin 641) → ℝ) × Vec 256
  conv : Fin 256 → Fin 3 → Vec 256
  convBias : Vec 256
  stride : Fin 512 → Fin 6 → Vec 256
  strideBias : Vec 512
  trunk : CodecTrunk .global
  latent : Affine 512 256
  quantizer : Codebook → Fin 4 → Vec 256
  quantizerBias : Codebook → Vec 4

/-- §4.3. STFT, convolutional striding, LFM3 encoder and grouped FSQ. -/
def CodecEncoder.encode {frames : ℕ} (w : CodecEncoder)
    (samples : Fin (1920 * frames) → ℝ) : Fin frames → CodecFrame :=
  let features := fun t => spectralFeatures (codecSTFT samples t)
  let input := fun t c =>
    Transformer.Landscape.Neural.silu (project w.input.1 (features t) c + w.input.2 c)
  let conv := fun (t : Fin (6 * frames)) c =>
    Transformer.Landscape.Neural.silu (w.convBias c + ∑ j,
      ((causalNeighbor t j).map fun s => project (w.conv c) (input s) j).getD 0)
  let strided : Feature (Fin frames) 512 := fun t c =>
    w.strideBias c + ∑ j : Fin 6, project (w.stride c) (conv ⟨6 * t.val + j.val, by omega⟩) j
  let hidden := w.trunk.forward causalKeys strided
  fun t book => packCode (fun i =>
    fsqDigit i (project (w.quantizer book) (affine w.latent (hidden t)) i + w.quantizerBias book i))

structure CodecDecoder where
  fromCodes : (Fin 256 → (Codebook × Fin 4) → ℝ) × Vec 256
  fromLatent : Affine 256 512
  trunk : CodecTrunk .window
  logAmplitude : Affine 512 641
  phase : Affine 512 641

/-- §4.3 and Table 51. Repeat each codec embedding six times, decode with
30-frame causal attention, and synthesize a 24 kHz waveform. -/
def CodecDecoder.decode {frames : ℕ} (w : CodecDecoder) (codes : Fin frames → CodecFrame) :
    Fin (1920 * frames) → ℝ :=
  let embed : Feature (Fin (6 * frames)) 512 := fun t =>
    let frame : Fin frames := ⟨t.val / 6, by omega⟩
    affine w.fromLatent (project w.fromCodes.1 (fun (book, i) => unpackCode (codes frame book) i) +
      w.fromCodes.2)
  let hidden := w.trunk.forward (windowKeys 30) embed
  codecISTFT fun t k =>
    let amplitude := Real.exp (affine w.logAmplitude (hidden t) k)
    let phase := affine w.phase (hidden t) k
    (amplitude * Real.cos phase, amplitude * Real.sin phase)

end

end Transformer.LFM3
