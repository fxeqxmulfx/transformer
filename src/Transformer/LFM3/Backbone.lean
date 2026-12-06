module

public import Transformer.LFM3.Operators

/-!
# The shared LFM3 backbone

Liquid AI, LFM3 technical report (arXiv:2612.00514), §3.1, Figure 2 and
Table 3. The layer order and dimensions match the released checkpoint configs.
-/

@[expose] public section

namespace Transformer.LFM3

open scoped BigOperators

inductive MixerKind where
  | convolution
  | window
  | global
  deriving DecidableEq, Repr

/-- Figure 2, in the same zero-based order as the checkpoint configs. -/
def backboneSchedule : List MixerKind :=
  [.convolution, .convolution, .global, .convolution, .window, .convolution,
   .global, .convolution, .window, .convolution, .global, .convolution,
   .window, .convolution, .global, .convolution, .window, .convolution,
   .global, .convolution, .window, .convolution, .global, .convolution]

/-- Figure 2 has 13 convolution, 5 windowed and 6 global layers. -/
theorem backbone_layer_counts :
    backboneSchedule.length = 24 ∧
      backboneSchedule.count .convolution = 13 ∧
      backboneSchedule.count .window = 5 ∧
      backboneSchedule.count .global = 6 := by decide

abbrev Width := 2048
abbrev Vocabulary := 128000
abbrev Token := Fin Vocabulary

/-- Real-arithmetic epsilon used by backbone and head RMSNorm. -/
noncomputable def normEps : ℝ := 1 / 100000

def causalKeys {n : ℕ} (t : Fin n) : Finset (Fin n) :=
  Finset.univ.filter fun s => s.val ≤ t.val

def windowKeys {n : ℕ} (width : ℕ) (t : Fin n) : Finset (Fin n) :=
  Finset.univ.filter fun s => s.val ≤ t.val ∧ t.val < s.val + width

/-- §3.1, equation (2). A 256-token window includes the current token and
excludes the key exactly 256 positions behind it. -/
theorem window_boundary {n : ℕ} (t s : Fin n) :
    s ∈ windowKeys 256 t ↔ s.val ≤ t.val ∧ t.val - s.val < 256 := by
  simp only [windowKeys, Finset.mem_filter, Finset.mem_univ, true_and]
  omega

example : (⟨1, by decide⟩ : Fin 257) ∈ windowKeys 256 ⟨256, by decide⟩ :=
  (window_boundary _ _).mpr (by decide)

noncomputable section

/-- The mixer type fixes the weights of each layer to those of its operator. -/
def TemporalMixer (d kernel kv share pairs : ℕ) : MixerKind → Type
  | .convolution => ConvWeights d (Fin kernel)
  | .window | .global => GatedAttention d kv share pairs

abbrev TemporalLayer (d hidden kernel kv share pairs : ℕ) (sandwich : Bool)
    (kind : MixerKind) :=
  LayerWeights d hidden (TemporalMixer d kernel kv share pairs kind) sandwich

/-- Temporal helper shared by the backbone, depth decoder and LiquidCodec.
The mask and position IDs are explicit because d1 changes the global pattern. -/
def temporalMix {n d kernel kv share pairs : ℕ} (kind : MixerKind)
    (keys : Fin n → Finset (Fin n)) (angle : Fin n → Fin pairs → ℝ)
    (w : TemporalMixer d kernel kv share pairs kind) (x : Feature (Fin n) d) :
    Feature (Fin n) d :=
  match kind with
  | .convolution => ConvWeights.forward w causalNeighbor x
  | .window | .global => GatedAttention.forward w normEps keys angle x

structure BackboneWeights where
  embedding : Token → Vec Width
  layers : (i : Fin backboneSchedule.length) →
    TemporalLayer Width 7680 7 4 4 64 true (backboneSchedule.get i)
  finalNorm : Vec Width

/-- §3.1, partial global RoPE and full sliding-window RoPE. -/
def backboneAngle (kind : MixerKind) (position : ℕ) : Fin 64 → ℝ :=
  match kind with
  | .global => rotaryAngle 1000000 32 position
  | .window | .convolution => rotaryAngle 10000 64 position

/-- §3.1 leaves the 32 lowest-frequency pairs of every global head unrotated. -/
theorem global_tail_angle (position : ℕ) (i : Fin 64) (hi : 32 ≤ i.val) :
    backboneAngle .global position i = 0 := by
  simp [backboneAngle, rotaryAngle, Nat.not_lt.mpr hi]

example : backboneAngle .global 10 ⟨63, by decide⟩ = 0 :=
  global_tail_angle _ _ (by decide)

/-- Run the 24 layers and final RMSNorm on text embeddings or projected media.
The default is the causal language model. d1 supplies its set mask explicitly. -/
def BackboneWeights.hidden {n : ℕ} (w : BackboneWeights) (x : Feature (Fin n) Width)
    (pos : Fin n → ℕ := Fin.val) (globalKeys : Fin n → Finset (Fin n) := causalKeys) :
    Feature (Fin n) Width :=
  let stack := runStack (fun i =>
    let kind := backboneSchedule.get i
    let keys := if kind = .window then windowKeys 256 else globalKeys
    (w.layers i).forward normEps (temporalMix kind keys (fun t => backboneAngle kind (pos t)))) x
  fun t => rms normEps w.finalNorm (stack t)

/-- Figure 2 ties input embeddings and vocabulary projection. -/
def BackboneWeights.logits (w : BackboneWeights) (x : Vec Width) : Token → ℝ :=
  project w.embedding x

def BackboneWeights.forward {n : ℕ} (w : BackboneWeights) (tokens : Fin n → Token) :
    Feature (Fin n) Vocabulary :=
  let hidden := w.hidden (fun s => w.embedding (tokens s))
  fun t => w.logits (hidden t)

end

/-- §3.1, Table 3. Each global layer stores a key and value for four heads,
with 128 channels at two bytes per channel. -/
def globalKVBytesPerToken : ℕ := backboneSchedule.count .global * 2 * 4 * 128 * 2

/-- The six global layers add 12 KiB of KV state per token (Table 3). -/
theorem global_kv_bytes : globalKVBytesPerToken = 12 * 1024 := by decide

end Transformer.LFM3
