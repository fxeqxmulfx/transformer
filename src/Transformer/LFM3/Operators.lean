module

public import Transformer.Landscape.Neural.Basic
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic

/-!
# LFM3 sequence operators

Liquid AI, LFM3 technical report (arXiv:2612.00514), §3.1, equations (1)–(4).
These forward equations use real arithmetic and typed weight tensors.
-/

@[expose] public section
namespace Transformer.LFM3

open scoped BigOperators

abbrev Vec (width : ℕ) := Fin width → ℝ
abbrev Feature (position : Type*) (width : ℕ) := position → Vec width
abbrev Affine (input output : ℕ) := (Fin output → Vec input) × Vec output

noncomputable section

/-- PyTorch linear weights have output channels as their first index. -/
def project {α β : Type*} [Fintype α] (weight : β → α → ℝ) (x : α → ℝ) (o : β) : ℝ :=
  ∑ i, weight o i * x i

def affine {input output : ℕ} (w : Affine input output) (x : Vec input) : Vec output :=
  project w.1 x + w.2

def rms {d : ℕ} (eps : ℝ) (scale x : Vec d) : Vec d :=
  fun c => scale c * Transformer.Landscape.Neural.rmsNorm eps x c

/-- Bias-free SwiGLU, used after the mixer in every backbone layer. -/
structure FeedForward (d hidden : ℕ) where
  gate : Fin hidden → Vec d
  up : Fin hidden → Vec d
  down : Fin d → Vec hidden

def FeedForward.forward {d hidden : ℕ} (w : FeedForward d hidden) (x : Vec d) : Vec d :=
  project w.down fun i =>
    Transformer.Landscape.Neural.swiglu (project w.gate x i) (project w.up x i)

/-- Three input projections and one output projection in equation (1). -/
structure ConvWeights (d : ℕ) (offset : Type*) where
  inputGate : Fin d → Vec d
  outputGate : Fin d → Vec d
  inputValue : Fin d → Vec d
  kernel : offset → Vec d
  output : Fin d → Vec d

/-- The neighborhood selects a sample or supplies zero padding. -/
def ConvWeights.forward {position offset : Type*} [Fintype offset] {d : ℕ}
    (w : ConvWeights d offset) (neighbor : position → offset → Option position)
    (x : Feature position d) (t : position) : Vec d :=
  project w.output fun c =>
    project w.outputGate (x t) c *
      ∑ lag, w.kernel lag c * ((neighbor t lag).map fun s =>
        project w.inputGate (x s) c * project w.inputValue (x s) c).getD 0

/-- Causal kernel in checkpoint storage order, from oldest to newest. -/
def causalNeighbor {n kernel : ℕ} (t : Fin n) (j : Fin kernel) : Option (Fin n) :=
  let lag := kernel - 1 - j.val
  if lag ≤ t.val then some ⟨t.val - lag, by omega⟩ else none

/-- Softmax over allowed keys. The empty sum gives a zero attention update. -/
def maskedSoftmax {α : Type*} (keys : Finset α) (score : α → ℝ) (s : α) : ℝ :=
  Real.exp (score s) / ∑ k ∈ keys, Real.exp (score k)

/-- Each KV head services one contiguous group of query heads. The product
index represents the flattened checkpoint order, with the group offset last. -/
structure AttentionWeights (d kv share pairs : ℕ) where
  query : (Fin kv × Fin share) → Fin (2 * pairs) → Vec d
  key : Fin kv → Fin (2 * pairs) → Vec d
  value : Fin kv → Fin (2 * pairs) → Vec d
  output : Fin d → ((Fin kv × Fin share) × Fin (2 * pairs)) → ℝ
  queryScale : Vec (2 * pairs)
  keyScale : Vec (2 * pairs)

/-- Apply the split-half rotation used by the released checkpoints. -/
def rotate {pairs : ℕ} (angle : Fin pairs → ℝ) (x : Vec (2 * pairs))
    (c : Fin (2 * pairs)) : ℝ :=
  if h : c.val < pairs then
    let i : Fin pairs := ⟨c.val, h⟩
    Real.cos (angle i) * x c - Real.sin (angle i) * x ⟨c.val + pairs, by omega⟩
  else
    let i : Fin pairs := ⟨c.val - pairs, by omega⟩
    Real.cos (angle i) * x c + Real.sin (angle i) * x ⟨i.val, by omega⟩

/-- §3.1 uses the full-head frequency progression even when the tail is frozen. -/
def rotaryAngle {pairs : ℕ} (base : ℝ) (active position : ℕ) (i : Fin pairs) : ℝ :=
  if i.val < active then (position : ℝ) / base ^ ((i.val : ℝ) / pairs) else 0

/-- Equations (2)–(3). The gate is evaluated once for each query head and
multiplies its value vector before the output projection. -/
def AttentionWeights.forward {position : Type*} {d kv share pairs : ℕ}
    (w : AttentionWeights d kv share pairs) (eps : ℝ) (keys : position → Finset position)
    (angle : position → Fin pairs → ℝ) (gate : Vec d → Fin kv × Fin share → ℝ)
    (x : Feature position d) (t : position) : Vec d :=
  project w.output fun (h, c) =>
    let q := rotate (angle t) (rms eps w.queryScale (project (w.query h) (x t)))
    let score := fun s =>
      let k := rotate (angle s) (rms eps w.keyScale (project (w.key h.1) (x s)))
      (∑ i, q i * k i) / Real.sqrt (2 * (pairs : ℝ))
    gate (x t) h * ∑ s ∈ keys t,
      maskedSoftmax (keys t) score s * project (w.value h.1) (x s) c

structure GatedAttention (d kv share pairs : ℕ) extends AttentionWeights d kv share pairs where
  gate : (Fin kv × Fin share) → Vec d

def GatedAttention.forward {position : Type*} {d kv share pairs : ℕ}
    (w : GatedAttention d kv share pairs) (eps : ℝ) (keys : position → Finset position)
    (angle : position → Fin pairs → ℝ) (x : Feature position d) : Feature position d :=
  w.toAttentionWeights.forward eps keys angle (fun y h => (1 + Real.exp (-project w.gate y h))⁻¹) x

structure LayerWeights (d hidden : ℕ) (Mixer : Type) (sandwich : Bool) where
  mixer : Mixer
  inputNorm : Vec d
  outputNorm : if sandwich then Vec d else Unit
  ff : FeedForward d hidden
  ffInputNorm : Vec d
  ffOutputNorm : if sandwich then Vec d else Unit

def postNorm {d : ℕ} (eps : ℝ) (sandwich : Bool)
    (scale : if sandwich then Vec d else Unit) (x : Vec d) : Vec d :=
  match sandwich with
  | true => rms eps scale x
  | false => x

/-- Equation (4), also usable for the pre-norm-only encoders. -/
def LayerWeights.forward {position : Type*} {Mixer : Type} {d hidden : ℕ} {sandwich : Bool}
    (w : LayerWeights d hidden Mixer sandwich) (eps : ℝ)
    (mix : Mixer → Feature position d → Feature position d) (x : Feature position d) :
    Feature position d :=
  let mixed := mix w.mixer (fun t => rms eps w.inputNorm (x t))
  fun t =>
    let y := x t + postNorm eps sandwich w.outputNorm (mixed t)
    y + postNorm eps sandwich w.ffOutputNorm (w.ff.forward (rms eps w.ffInputNorm y))

def runStack {position : Type*} {depth d : ℕ}
    (step : Fin depth → Feature position d → Feature position d)
    (x : Feature position d) : Feature position d :=
  (List.finRange depth).foldl (fun state i => step i state) x

end

end Transformer.LFM3
