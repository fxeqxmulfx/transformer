module

public import Transformer.Rotate90.CapriNano.Input
public import Transformer.Rotate90.CapriNano.Top

/-!
# One training row on the grid

`rowK` runs the forward and backward pass of one row and keeps the factors
of its gradient with their error radii.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNano

open Transformer.Rotate90.CapriMini Paired Finset Landscape.Neural

noncomputable section

/-- The weights as the row program uses them. -/
structure Net where
  gainGrid : ℕ
  gainUp : ℕ
  degree : ℕ
  scale : ℕ
  table : Table
  rows : List (List ℕ)
  radii : List ℕ
  layers : List Layer

variable {depth : ℕ+}

/-- What the packed weights say about the real ones. -/
structure NetNear (p : ℕ) (net : Net) (w : Paired.Weights 16 depth) : Prop where
  precision : 32 ≤ p
  gain : GainNear p net.gainGrid net.gainUp (residualGain depth)
  scale : 1 ≤ net.scale
  taylor : 2 ^ (p + (net.scale + 7) + 8) ≤ (net.degree + 1).factorial * 2 ^ (net.scale * (net.degree + 1))
  table : TableNear p net.table (embedding w) net.rows
  radii : ∀ q : Token, nrm (fun i => embedding w q i - tab p net.rows q i) ≤ at' net.radii q.val * ulp p
  layers : List.Forall₂ (fun l t => LayerNear p l (blockMatrix w t)) net.layers (List.ofFn id)

/-- What a row keeps for the gradient of its chunk. -/
structure RowOut where
  left : ℕ
  right : ℕ
  top : Top
  radius : ℕ
  input : List ℕ
  inputBack : List ℕ
  outers : List Outer

/-- The forward and backward pass of the row with operands `a`, `b` and answer `t`. -/
def rowK (p : ℕ) (net : Net) (a b t : ℕ) (k : RowOut → Bool) : Bool :=
  rotK p (nth [] (Net.rows net) b) fun V => addK (Nat.add p 10) (nth [] (Net.rows net) a) V fun x =>
  force (Nat.add (nth 0 (Net.radii net) a) (nth 0 (Net.radii net) b)) fun ρ =>
  stackK p (Net.gainGrid net) (Net.gainUp net) (topK p (Net.degree net) (Net.scale net) (Net.table net) t)
    (Net.layers net) ρ x fun T ρv v gs => rotBackK p v fun vr => k (RowOut.mk a b T ρv v vr gs)

/-- The kept data of a row with operands `a`, `b` describe its exact gradient. -/
structure RowNear (p : ℕ) (R : RowOut) (w : Paired.Weights 16 depth) (a b : Token) : Prop where
  left : R.left = a.val
  right : R.right = b.val
  embedding : ∃ (h : Channel → ℝ) (d : Token → ℝ) (v : Channel → ℝ), TopNear p R.top h d ∧ Near p R.radius R.input v ∧
    Near p R.radius R.inputBack (fun i => -rotate90 v i) ∧
    ∀ q i, rowGradient w a b (.inl (q, i)) = h i * d q + inputAdjoint a b q v i
  length : R.outers.length = depth
  matrices : ∀ (l : Fin depth) (hl : l.val < R.outers.length), ∃ n z : Channel → ℝ, OuterNear p R.outers[l.val] n z ∧
    ∀ i j, rowGradient w a b (.inr (l, i, j)) = n i * z j

theorem embedding_near {p : ℕ} {net : Net} {w : Paired.Weights 16 depth} (hw : NetNear p net w) (q : Token) :
    Near p (at' net.radii q.val) (row net.rows q.val) (embedding w q) := by
  have hlt : q.val < net.rows.length := by rw [hw.table.mat.length]; exact q.isLt
  have hmem : row net.rows q.val ∈ net.rows := by
    rw [row, List.getD_eq_getElem _ _ hlt]
    exact List.getElem_mem hlt
  exact ⟨hw.table.mat.width _ hmem, hw.table.mat.digits _ hmem, hw.radii q⟩

theorem rowK_spec {p : ℕ} {net : Net} {w : Paired.Weights 16 depth} (hw : NetNear p net w) {a b t : Token}
    (ht : Reference.quotient (a, b) = t) {k : RowOut → Bool} (h : rowK p net a.val b.val t.val k = true) :
    ∃ R, RowNear p R w a b ∧ k R = true := by
  simp only [rowK, force_eq, nth_eq] at h
  obtain ⟨X, hX, h⟩ := input_near (embedding_near hw a) (embedding_near hw b) h
  obtain ⟨T, ρv, v, gs, hT, hv, hgs, h⟩ := stackK_spec hw.precision hw.gain
    (Q := fun T x => TopNear p T (rmsNorm epsilon x) (cotangent (tiedReadout (embedding w) (rmsNorm epsilon x)) t))
    (fun hx hf => topK_spec hw.precision hw.scale hw.taylor hw.table hx hf) hw.layers hX h
  obtain ⟨vr, hvr, hk⟩ := rotBack_near hv h
  refine ⟨_, ?_, hk⟩
  have hmap : (List.ofFn id).map (blockMatrix w) = List.ofFn (blockMatrix w) := by
    rw [List.map_ofFn]
    rfl
  set d := lossCotangent (rowProbabilities w a b) t
  have hd : cotangent (logit w a b) t = d := rfl
  have hfin : stackAdjoint (residualGain depth) (blockMatrix w) (finish (embedding w) t) (List.ofFn id)
      (tiedInput (embedding w) a b) = stackAdjoint (residualGain depth) (blockMatrix w)
      (fun x => rmsTangent x (readoutAdjoint (embedding w) d)) (List.ofFn id) (tiedInput (embedding w) a b) := by
    apply stackAdjoint_finish_congr
    rw [hmap]
    rfl
  change Near p ρv v (stackAdjoint _ _ _ _ (tiedInput (embedding w) a b)).input at hv
  change GradList p gs _ (stackAdjoint _ _ _ _ (tiedInput (embedding w) a b)).matrices at hgs
  rw [hmap] at hT
  change TopNear p T (hidden w a b) (cotangent (logit w a b) t) at hT
  rw [hd] at hT
  have hlen : gs.length = depth := hgs.length.trans List.length_ofFn
  rw [hfin] at hgs
  refine ⟨rfl, rfl, ⟨hidden w a b, d, _, hT, hv, hvr, fun q i => ?_⟩, hlen, fun l hl => ?_⟩
  · rw [rowGradient, ht]
    change hidden w a b i * d q + inputAdjoint a b q (stackAdjoint _ _ _ _ _).input i = _
    rw [hfin]
  · obtain ⟨n, z, hnz, hm⟩ := hgs.get (List.nodup_ofFn.2 Function.injective_id) l.val
      (by rw [List.length_ofFn]; exact l.isLt) hl
    refine ⟨n, z, hnz, fun i j => ?_⟩
    rw [rowGradient, ht]
    have := hm i j
    rw [List.getElem_ofFn] at this
    exact this

end

end Transformer.Rotate90.CapriNano
