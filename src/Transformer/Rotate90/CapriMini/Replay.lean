module

public import Transformer.InklingLoop
public import Transformer.Rotate90.CapriMini.Gradient

/-!
# Middle-layer replay for capri-mini

Adapt the additive replay in `Transformer.Capri.Forward` and “Middle-layer
loop” in `experiments/capri/README.md` to the single residual row of
capri-mini. Each middle pass starts at the first layer's output. Each middle
block after the first pass receives the normalized output of the preceding
pass, scaled by the stored-depth gain. The two boundary layers run once.
Replay starts at three stored layers, with just the second layer in the
middle. The pass budget counts the first middle pass.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMini.Replay

open Landscape.Neural
open scoped BigOperators

def middleLayers (depth : ℕ+) : List (Fin (depth : ℕ)) :=
  ((List.finRange (depth : ℕ)).drop 1).take ((depth : ℕ) - 2)

/-- The middle range between the two boundaries in Capri's “Middle-layer loop”. -/
theorem middleLayers_length (depth : ℕ+) : (middleLayers depth).length = (depth : ℕ) - 2 := by
  simp only [middleLayers, List.length_take, List.length_drop, List.length_finRange]
  omega

/-- The same indexed block function serves every pass. The shared Inkling
evaluator is applied at the one token position of the modular-division model. -/
def applyStack {S : Type*} (depth middlePasses : ℕ+) (block : Fin (depth : ℕ) → S → S)
    (readMessage : S → S) (addMessage : S → S → S) (input : S) : S :=
  if 2 < (depth : ℕ) ∧ 1 < (middlePasses : ℕ) then
    let prelude := block ⟨0, depth.pos⟩ input
    let last : Fin (depth : ℕ) := ⟨(depth : ℕ) - 1, by have := depth.pos; omega⟩
    let middle (pre : ℕ → S) (message : ℕ → Option S) (t : ℕ) :=
      (middleLayers depth).foldl (fun x layer =>
        block layer (match message t with
          | none => x
          | some m => addMessage x m)) (pre t)
    let lastPass := InklingLoop.passes middle (fun prev t => readMessage (prev t))
      (fun _ => prelude) ((middlePasses : ℕ) - 1) 0
    block last lastPass
  else
    (List.finRange (depth : ℕ)).foldl (fun x layer => block layer x) input

/-- With one or two stored layers, the model is the ordinary layer sequence
for every requested pass budget, as in Capri's “Middle-layer loop”. -/
theorem applyStack_shallow {S : Type*} {depth : ℕ+} (h : (depth : ℕ) ≤ 2)
    (middlePasses : ℕ+) (block : Fin (depth : ℕ) → S → S)
    (readMessage : S → S) (addMessage : S → S → S) (input : S) :
    applyStack depth middlePasses block readMessage addMessage input =
      (List.finRange (depth : ℕ)).foldl (fun x layer => block layer x) input := by
  simp [applyStack, show ¬ 2 < (depth : ℕ) by omega]

/-- One middle pass recovers the original capri-mini layer order at any depth. -/
theorem applyStack_once {S : Type*} (depth : ℕ+) (block : Fin (depth : ℕ) → S → S)
    (readMessage : S → S) (addMessage : S → S → S) (input : S) :
    applyStack depth 1 block readMessage addMessage input =
      (List.finRange (depth : ℕ)).foldl (fun x layer => block layer x) input := by
  simp [applyStack]

private def taggedBlock {n : ℕ} (i : Fin n) (x : ℕ) : ℕ := 2 * x + i.val

example : applyStack 1 3 taggedBlock id (· + ·) 1 = 2 := by decide

example : applyStack 2 3 taggedBlock id (· + ·) 1 = 5 := by
  rw [applyStack_shallow (by decide)]
  decide

example : middleLayers 3 = [1] := by decide

example : applyStack 3 1 taggedBlock id (· + ·) 1 = 12 := by decide

example : applyStack 3 3 taggedBlock id (· + ·) 1 = 72 := by decide

example : applyStack 4 1 taggedBlock id (· + ·) 1 = 27 := by
  rw [applyStack_once]
  decide

example : middleLayers 4 = [1, 2] := by decide

example : applyStack 4 2 taggedBlock id (· + ·) 1 = 171 := by decide

example : applyStack 4 3 taggedBlock id (· + ·) 1 = 1035 := by decide

abbrev Row (pairs : ℕ+) := Paired.Channel pairs → ℝ

/-- Add the fixed-gain RMS-normalized message to each middle input. -/
noncomputable def primal {pairs : ℕ+} (depth middlePasses : ℕ+)
    (block : Fin (depth : ℕ) → Row pairs → Row pairs) (x : Row pairs) : Row pairs :=
  applyStack depth middlePasses block (rmsNorm epsilon)
    (fun y m i => y i + residualGain depth * m i) x

/-- The tangent of the preceding pass travels through message RMSNorm.
Both the saved prelude and the accumulated message depend on the weights. -/
noncomputable def withTangent {pairs : ℕ+} (depth middlePasses : ℕ+)
    (block : Fin (depth : ℕ) → (Row pairs × Row pairs) → Row pairs × Row pairs)
    (x dx : Row pairs) : Row pairs × Row pairs :=
  applyStack depth middlePasses block
    (fun (y, dy) => (rmsNorm epsilon y, Paired.rmsTangent y dy))
    (fun (y, dy) (m, dm) => (fun i => y i + residualGain depth * m i,
      fun i => dy i + residualGain depth * dm i)) (x, dx)

/-- Pair every coordinate's logit tangent with the full softmax residual. -/
noncomputable def gradientFromLogits {I : Type*}
    (logits : Token → Token → Token → ℝ)
    (tangent : (I → ℝ) → Token → Token → Token → ℝ) (batch : List (Fin 9312)) :
    I → ℝ := by
  classical
  exact fun k =>
    let unit : I → ℝ := fun j => if j = k then 1 else 0
    (batch.map fun slot =>
      let row := Reference.operands slot
      let expLogit := fun q => Real.exp (logits row.1 row.2 q)
      let normalizer := ∑ q, expLogit q
      let direction := tangent unit row.1 row.2
      (∑ q, expLogit q / normalizer * direction q) -
        direction (Reference.quotient row)).sum / batch.length

end Transformer.Rotate90.CapriMini.Replay
