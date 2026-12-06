module

public import Transformer.CapriInitialization.V1
public import Transformer.CapriMilli.ScoreNormalization

/-!
# Capri-Milli v1

Real-arithmetic forward pass for Field Notes “Capri-Milli v1”, “Where does a
token go?”. The middle stack uses the specified positive pass count.
A block uses mask 12290 for attention and SiLU for the feed-forward activation.
Raw dot products enter score RMSNorm with epsilon `10⁻⁸`, then SSMax uses
the learned head gain times `ln(t + e)` on zero-based query row `t`. Initialization
uses the division experiment's independent fan-in draws.
-/

@[expose] public section

namespace Transformer.CapriMilli.V1

open Capri (Shape Weights Band Head HeadChannel Layer MiddlePasses Row Token addWrite baseFrequency
  dot embedRow gain project qkEps realOps rowEps runStack)
open Landscape.Neural (rmsNorm silu)

variable {s : Shape} {document : ℕ+}

/-- Capri-Milli v1 initialization. The table, Up and the four attention
projections have variance `1/d`, and Down has variance `1/H`. The head
gain starts at one and the log-frequency offset starts at zero. -/
noncomputable abbrev initializationLaw (shape : Shape) :=
  CapriInitialization.V1.initializationLaw shape

/-- The same normalized row serves token lookup and the classifier. -/
noncomputable def embeddingRow (w : Weights s) (token : Token s) : Row s ℝ :=
  rmsNorm rowEps (embedRow w token)

/-- The learned split-half LeRoPE rotation with a coordinate for each band. -/
noncomputable def rotateHeadAt (base : Band s → ℝ) (w : Weights s) (position : Band s → ℝ)
    (x : HeadChannel s → ℝ) : HeadChannel s → ℝ := fun (side, j) =>
  let θ := position j * (base j * Real.exp (w (.frequency j)))
  if side = 0 then Real.cos θ * x (0, j) - Real.sin θ * x (1, j)
  else Real.sin θ * x (0, j) + Real.cos θ * x (1, j)

/-- Milli uses the same sequence position for every rotary band. -/
noncomputable abbrev rotateHead (w : Weights s) (t : ℕ) := rotateHeadAt (baseFrequency s) w (fun _ => t)

/-- Bit 4096 uses one divisor for the projected queries and keys of each
token and head. LeRoPE then rotates each member of the pair. -/
noncomputable def queryKeyAtWith (base : Band s → ℝ) (qkε : ℝ) (w : Weights s) (l : Layer s) (h : Head s)
    (position : Band s → ℝ) (x : Row s ℝ) : (HeadChannel s → ℝ) × (HeadChannel s → ℝ) :=
  let q := project realOps x (fun i j => w (.matrix l 0 i (h, j)))
  let k := project realOps x (fun i j => w (.matrix l 1 i (h, j)))
  let mean := (dot realOps q q + dot realOps k k) / (2 * (s.headWidth : ℝ))
  let divisor := Real.sqrt (mean + qkε)
  (rotateHeadAt base w position (fun j => q j / divisor), rotateHeadAt base w position (fun j => k j / divisor))

noncomputable abbrev queryKeyAt (w : Weights s) := queryKeyAtWith (baseFrequency s) qkEps w

noncomputable abbrev queryKey (w : Weights s) (l : Layer s) (h : Head s) (t : ℕ) :=
  queryKeyAt w l h (fun _ => t)

/-- Bits 8192 and 2. RMS-normalize the raw score row before SSMax, mix the
values, and RMS-normalize the projected attention write. -/
noncomputable def attentionWriteAtWith (base : Band s → ℝ) (qkε scoreε : ℝ) (w : Weights s) (l : Layer s) (t : ℕ)
    (position : Fin (t + 1) → Band s → ℝ)
    (x : Row s ℝ) (visible : Fin (t + 1) → Row s ℝ) : Row s ℝ :=
  let value (u : Fin (t + 1)) := project realOps (visible u) (fun i j => w (.matrix l 2 i j))
  let mix : Row s ℝ := fun (h, i) =>
    let q := (queryKeyAtWith base qkε w l h (position (Fin.last t)) x).1
    let scores := fun u : Fin (t + 1) =>
      dot realOps q (queryKeyAtWith base qkε w l h (position u) (visible u)).2
    let weights := beforeSSMaxWeights scoreε (w (.scoreScale l h)) scores
    ∑ u, weights u * value u (h, i)
  rmsNorm rowEps (project realOps mix (fun i j => w (.matrix l 3 i j)))

noncomputable abbrev attentionWriteAt (w : Weights s) := attentionWriteAtWith (baseFrequency s) qkEps (1 / 100000000) w

noncomputable abbrev attentionWrite (w : Weights s) (l : Layer s) (t : ℕ) :=
  attentionWriteAt w l t (fun i _ => i.val)

/-- The feed-forward update reads Up, SiLU, RMSNorm, Down and RMSNorm in order. -/
noncomputable def ffnWrite (w : Weights s) (l : Layer s) (x : Row s ℝ) : Row s ℝ :=
  let up := project realOps x (fun i j => w (.ffnUp l i j))
  let activated := rmsNorm rowEps (fun j => silu (up j))
  rmsNorm rowEps (project realOps activated (fun i j => w (.ffnDown l i j)))

/-- Milli v1 and Centi, attention and FFN residual writes with a shared stack gain. -/
noncomputable def blockAtWithGain (γ : ℝ) (base : Band s → ℝ) (qkε scoreε : ℝ) (position : Fin (document : ℕ) → Band s → ℝ) (w : Weights s) (l : Layer s)
    (x : Fin (document : ℕ) → Row s ℝ) (t : Fin (document : ℕ)) : Row s ℝ :=
  let afterAttention := addWrite realOps γ (x t)
    (attentionWriteAtWith base qkε scoreε w l t.val (fun u => position (u.castLE t.isLt))
      (x t) (fun u => x (u.castLE t.isLt)))
  addWrite realOps γ afterAttention (ffnWrite w l afterAttention)

/-- The Milli v1 reference uses its physical-depth gain. -/
noncomputable abbrev blockAtWith := @blockAtWithGain s document (gain s)

noncomputable abbrev blockAt (position : Fin (document : ℕ) → Band s → ℝ) (w : Weights s) :=
  blockAtWith (baseFrequency s) qkEps (1 / 100000000) position w

noncomputable abbrev block (w : Weights s) := blockAt (document := document) (fun t _ => t.val) w

/-- Run the boundary blocks once and reuse the middle stack for the given
number of passes. Later passes read the previous pass's raw output. -/
noncomputable def forwardAtWith (qkε scoreε : ℝ) (position : Fin (document : ℕ) → Band s → ℝ)
    (passes : MiddlePasses) (w : Weights s)
    (tokens : Fin (document : ℕ) → Token s) (t : Fin (document : ℕ)) : Token s → ℝ :=
  let input := fun i => embeddingRow w (tokens i)
  let hidden := runStack realOps (blockAtWith (baseFrequency s) qkε scoreε position w) id passes input
  fun token => dot realOps (hidden t) (embeddingRow w token)

noncomputable abbrev forwardAt (position : Fin (document : ℕ) → Band s → ℝ) (passes : MiddlePasses) (w : Weights s) :=
  forwardAtWith qkEps (1 / 100000000) position passes w

noncomputable abbrev forward (passes : MiddlePasses) (w : Weights s) :=
  forwardAt (document := document) (fun t _ => t.val) passes w

end Transformer.CapriMilli.V1
