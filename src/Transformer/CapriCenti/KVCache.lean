module

public import Transformer.CapriCenti.Blocks

/-!
# Incremental keys and values for the typed Capri-Centi stream

Source: the native experiment README, “Two-level KV cache”. The cache of one
execution visit contains the rotated keys and projected values of its visible
rows. Distinct visits to shared weights receive distinct residuals.
-/

@[expose] public section

namespace Transformer.CapriCenti.KVCache

open Capri
open CapriMilli (beforeSSMaxWeights)
open CapriMilli.V1 (queryKeyAtWith attentionWriteAtWith)
open Landscape.Neural (rmsNorm)

variable {s : Shape} {n : ℕ}

structure Entry (s : Shape) where
  key : Head s → HeadChannel s → ℝ
  value : Row s ℝ

abbrev Cache (s : Shape) (n : ℕ) := Fin n → Entry s

noncomputable def entry (w : Weights s) (l : Layer s) (pos : Band s → ℝ) (x : Row s ℝ) : Entry s :=
  ⟨fun h => (queryKeyAtWith (pairedBaseFrequency s) rowEps w l h pos x).2,
   project realOps x (fun i j => w (.matrix l 2 i j))⟩

/-- Append the new row at the current cursor. A local tile starts from the
global prefix and receives its own continuation. -/
noncomputable def append (c : Cache s n) (w : Weights s) (l : Layer s)
    (pos : Band s → ℝ) (x : Row s ℝ) : Cache s (n + 1) :=
  Fin.snoc c (entry w l pos x)

/-- One query reads the entire visible prefix, including its own new entry.
The absolute causal index n determines both the score RMS and SSMax scale. -/
noncomputable def write (c : Cache s (n + 1)) (w : Weights s) (l : Layer s)
    (pos : Band s → ℝ) (x : Row s ℝ) : Row s ℝ :=
  let mix : Row s ℝ := fun (h, i) =>
    let q := (queryKeyAtWith (pairedBaseFrequency s) rowEps w l h pos x).1
    let scores := fun u => dot realOps q ((c u).key h)
    let weights := beforeSSMaxWeights rowEps (w (.scoreScale l h)) scores
    ∑ u, weights u * (c u).value (h, i)
  rmsNorm rowEps (project realOps mix (fun i j => w (.matrix l 3 i j)))

/-- Two-level KV cache, attention at one execution visit. Extending a prefilled
prefix with the current row gives the same write as full causal attention. -/
theorem append_write_eq_full (w : Weights s) (l : Layer s)
    (pos : Fin n → Band s → ℝ) (past : Fin n → Row s ℝ) (p : Band s → ℝ) (x : Row s ℝ) :
    write (append (fun u => entry w l (pos u) (past u)) w l p x) w l p x =
      attentionWriteAtWith (pairedBaseFrequency s) rowEps rowEps w l n
        (Fin.snoc pos p) x (Fin.snoc past x) := by
  have entries : append (fun u => entry w l (pos u) (past u)) w l p x =
      fun u => entry w l (Fin.snoc (α := fun _ => Band s → ℝ) pos p u) (Fin.snoc (α := fun _ => Row s ℝ) past x u) := by
    funext u
    refine Fin.lastCases ?_ (fun i => ?_) u
    · simp [append]
    · simp [append]
  rw [entries]
  simp only [write, attentionWriteAtWith, entry, Fin.snoc_last]

/-- The cache axis counts execution visits, including each turn of the middle blocks. -/
abbrev Visits (s : Shape) (layers : List (Layer s)) (length : ℕ) :=
  Fin layers.length → Cache s length

/-- Increment one logical row through the complete schedule using each visit's own cache.
The FFN reads the residual immediately after the attention write. -/
noncomputable def extendVisits (γ : ℝ) (w : Weights s) (p : Band s → ℝ) :
    (layers : List (Layer s)) → Visits s layers n → Row s ℝ →
      Visits s layers (n + 1) × Row s ℝ
  | [], _, x => (Fin.elim0, x)
  | l :: ls, prior, x =>
    let c := append (prior 0) w l p x
    let y := addWrite realOps γ x (write c w l p x)
    let z := addWrite realOps γ y (CapriMilli.V1.ffnWrite w l y)
    let (later, last) := extendVisits γ w p ls (fun i => prior i.succ) z
    (Fin.cons c later, last)

/-- Advancing a cursor preserves every earlier key and value at every visit. -/
theorem extendVisits_prefix (γ : ℝ) (w : Weights s) (p : Band s → ℝ) (layers : List (Layer s))
    (prior : Visits s layers n) (x : Row s ℝ) (v : Fin layers.length) (i : Fin n) :
    (extendVisits γ w p layers prior x).1 v i.castSucc = prior v i := by
  induction layers generalizing x with
  | nil => exact Fin.elim0 v
  | cons l ls ih =>
    refine Fin.cases ?_ (fun j => ?_) v
    · simp [extendVisits, append]
    · simpa only [extendVisits, Fin.cons_succ] using ih (fun k => prior k.succ) _ j

/-- Finish a tile from the saved global cursor. Its normalized final hidden
row uses the window grid translated by the image origin for LeRoPE at causal row n. -/
noncomputable def finishTile (w : Weights s) (stack : StackConfig) (global : Visits s (ringSchedule s stack.turns) n)
    (imageOrigin : ℕ) (grid : AxialPoint 2) (localLast : Row s ℝ) : Visits s (ringSchedule s stack.turns) (n + 1) × Row s ℝ :=
  extendVisits (stack.gamma s) w (fun j => (imageOrigin : ℝ) + (grid.get (bandAxis j) : ℝ)) (ringSchedule s stack.turns) global (rmsNorm rowEps localLast)

end Transformer.CapriCenti.KVCache
