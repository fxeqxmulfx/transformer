module

public import Transformer.Grokking.FiniteRecovery.CapriMini
public import Transformer.Rotate90.CapriNano.ChunkTable
public import Transformer.Rotate90.CapriNano.Net

/-!
# The rows of a chunk

The operands of a slot are its quotient and remainder by 96, and the
claimed answer is checked by one multiplication modulo 97.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNano

open Transformer.Rotate90.CapriMini Paired Finset Landscape.Neural

noncomputable section

/-- Run the rows with slots `ss` and answers `ts`. -/
def rowsK (p : ℕ) (net : Net) (ss : List ℕ) : List ℕ → (List RowOut → Bool) → Bool :=
  List.rec (motive := fun _ => List ℕ → (List RowOut → Bool) → Bool) (fun _ k => k [])
    (fun s _ ih ts k => List.rec (motive := fun _ => Bool) false (fun t tt _ =>
      force (Nat.div s 96) fun a => force (Nat.succ (Nat.mod s 96)) fun b => guard (Nat.ble (Nat.succ t) 97) <|
      guard (Nat.beq (Nat.mod (Nat.mul t b) 97) a) <| rowK p net a b t fun R => ih tt fun Rs => k (List.cons R Rs)) ts) ss

variable {depth : ℕ+}

/-- The kept data of each row describe the row's exact gradient. -/
abbrev RowsNear (p : ℕ) (w : Paired.Weights 16 depth) (Rs : List RowOut) (slots : List (Fin 9312)) : Prop :=
  List.Forall₂ (fun R slot => RowNear p R w (Reference.operands slot).1 (Reference.operands slot).2) Rs slots

theorem quotient_of_mul {slot : Fin 9312} {t : ℕ} (ht : t < 97) (h : t * (slot.val % 96 + 1) % 97 = slot.val / 96) :
    Reference.quotient (Reference.operands slot) = ⟨t, ht⟩ := by
  rw [Grokking.FiniteRecovery.CapriMini.quotient_eq_iff]
  change (t : ZMod 97) * ((slot.val % 96 + 1 : ℕ) : ZMod 97) = ((slot.val / 96 : ℕ) : ZMod 97)
  rw [← h, ← Nat.cast_mul, ZMod.natCast_mod]

theorem rowsK_spec {p : ℕ} {net : Net} {w : Paired.Weights 16 depth} (hw : NetNear p net w) (slots : List (Fin 9312)) :
    ∀ {ts : List ℕ} {k : List RowOut → Bool}, rowsK p net (slots.map Fin.val) ts k = true →
    ∃ Rs, RowsNear p w Rs slots ∧ k Rs = true := by
  induction slots with
  | nil => exact fun h => ⟨[], List.Forall₂.nil, h⟩
  | cons slot slots ih =>
    intro ts k h
    cases ts with
    | nil => exact absurd h Bool.false_ne_true
    | cons t ts =>
      change force (Nat.div slot.val 96) (fun a => force (Nat.succ (Nat.mod slot.val 96)) fun b =>
        guard (Nat.ble (Nat.succ t) 97) <| guard (Nat.beq (Nat.mod (Nat.mul t b) 97) a) <|
          rowK p net a b t fun R => rowsK p net (slots.map Fin.val) ts fun Rs => k (List.cons R Rs)) = true at h
      rw [force_eq, force_eq] at h
      obtain ⟨h₁, h⟩ := of_guard h
      obtain ⟨h₂, h⟩ := of_guard h
      have ht : t < 97 := Nat.le_of_ble_eq_true h₁
      have hq := quotient_of_mul (slot := slot) ht (Nat.eq_of_beq_eq_true h₂)
      obtain ⟨R, hR, h⟩ := rowK_spec hw (a := (Reference.operands slot).1) (b := (Reference.operands slot).2)
        (t := ⟨t, ht⟩) hq h
      obtain ⟨Rs, hRs, hk⟩ := ih h
      exact ⟨R :: Rs, List.Forall₂.cons hR hRs, hk⟩

/-- What a state's digits and radii say about the real weights. -/
structure DataNear (p : ℕ) (d : NetData) (w : Paired.Weights 16 depth) : Prop where
  precision : 32 ≤ p
  gain : GainNear p d.gainGrid d.gainUp (residualGain depth)
  scale : 1 ≤ d.scale
  taylor : 2 ^ (p + (d.scale + 7) + 8) ≤ (d.degree + 1).factorial * 2 ^ (d.scale * (d.degree + 1))
  radii : ∀ q : Token, nrm (fun i => embedding w q i - tab p d.table q i) ≤ at' d.radii q.val * ulp p
  radius : ∀ q : Token, at' d.radii q.val ≤ d.radius
  size : ∀ q : Token, nrm (embedding w q) ≤ fx d.size
  sizeGrid : ∀ q : Token, nrm (tab p d.table q) ≤ fx d.size
  layers : List.Forall₂ (fun l t =>
    frob (fun i j => blockMatrix w t i j - (matv p l.mat i j : ℝ)) ≤ l.radius * ulp p ∧
      OpBound (blockMatrix w t) (fx l.op) ∧ OpBound (matv p l.mat : Channel → Channel → ℝ) (fx l.op)) d.layers (List.ofFn id)

private theorem layersK_spec {p : ℕ} {w : Paired.Weights 16 depth} {lds : List LayerData} {ts : List (Fin depth)}
    (h : List.Forall₂ (fun l t =>
      frob (fun i j => blockMatrix w t i j - (matv p l.mat i j : ℝ)) ≤ l.radius * ulp p ∧
        OpBound (blockMatrix w t) (fx l.op) ∧ OpBound (matv p l.mat : Channel → Channel → ℝ) (fx l.op)) lds ts) :
    ∀ {k : List Layer → Bool}, layersK p lds k = true →
    ∃ ls, List.Forall₂ (fun l t => LayerNear p l (blockMatrix w t)) ls ts ∧ k ls = true := by
  induction h with
  | nil => exact fun hk => ⟨[], List.Forall₂.nil, hk⟩
  | @cons l t lds ts hl _ ih =>
    intro k hk
    obtain ⟨Xs, s, Ys, u, C, hA, hP, hC, hCP, hT, hk⟩ := packBothK_spec hk
    obtain ⟨ls, hls, hk⟩ := ih hk
    have hw : MatNear p l.radius l.op l.mat (blockMatrix w t) := ⟨hA, hl.1, hl.2.1, hl.2.2⟩
    have hCT : ∀ i j : Channel, (matv p C j i : ℝ) = matv p l.mat i j := fun i j =>
      congrArg (dec p (p + 10)) (hT (idx i) (idx j) (idx_lt i) (idx_lt j))
    have hL : LayerNear p ⟨Xs, s, Ys, u, l.radius, l.op⟩ (blockMatrix w t) := ⟨⟨l.mat, C, hw, hP, hC, hCP, hCT⟩⟩
    exact ⟨_, List.Forall₂.cons hL hls, hk⟩

theorem netK_spec {p : ℕ} {d : NetData} {w : Paired.Weights 16 depth} (hd : DataNear p d w) {k : Net → Bool}
    (h : netK p d k = true) : ∃ net, NetNear p net w ∧ k net = true := by
  unfold netK at h
  obtain ⟨Xs, s, Ys, u, C, hA, hP, hC, hCP, hT, h⟩ := packBothK_spec h
  obtain ⟨ls, hls, hk⟩ := layersK_spec hd.layers h
  have hCT : ∀ (q : Token) (i : Channel), tabT p C i q = tab p d.table q i := fun q i =>
    congrArg (dec p (p + 10)) (hT (idx q) (idx i) (idx_lt q) (idx_lt i))
  have hT' : TableNear p ⟨Xs, s, Ys, u, d.radius, d.size⟩ (embedding w) d.table :=
    ⟨hA, hP, ⟨C, hC, hCP, hCT⟩, fun q => (hd.radii q).trans
      (mul_le_mul_of_nonneg_right (by exact_mod_cast hd.radius q) (ulp_pos p).le), hd.size, hd.sizeGrid⟩
  have hN : NetNear p ⟨d.gainGrid, d.gainUp, d.degree, d.scale, ⟨Xs, s, Ys, u, d.radius, d.size⟩, d.table, d.radii, ls⟩ w := by
    constructor
    · exact hd.precision
    · exact hd.gain
    · exact hd.scale
    · exact hd.taylor
    · exact hT'
    · exact hd.radii
    · exact hls
  exact ⟨_, hN, hk⟩

end

end Transformer.Rotate90.CapriNano
