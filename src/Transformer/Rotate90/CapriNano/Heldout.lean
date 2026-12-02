module

public import Transformer.Rotate90.CapriNano.ChunkRows

/-!
# Answers on held-out rows

`heldK` runs the forward pass of rows and checks that the answer's logit is
above all others by more than the radii.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNano

open Transformer.Rotate90.CapriMini Paired Finset Landscape.Neural

noncomputable section

/-- The forward pass of the layers. -/
def forwardK (p gn gj : ℕ) (fin : ℕ → List ℕ → Bool) (ls : List Layer) : ℕ → List ℕ → Bool :=
  List.rec (motive := fun _ => ℕ → List ℕ → Bool) (fun ρ x => fin ρ x)
    (fun l _ ih ρ x => blockK p gn gj l ρ x fun _ _ _ _ _ _ _ _ ρ' x' => ih ρ' x') ls

/-- All digits but the one at `t` are below `top` by more than `gap`. -/
def gapK (t top gap : ℕ) (Z : List ℕ) : ℕ → Bool :=
  List.rec (motive := fun _ => ℕ → Bool) (fun _ => true)
    (fun z _ ih q => guard (Bool.rec (motive := fun _ => Bool) (Nat.ble (Nat.succ (Nat.add z gap)) top) true (Nat.beq q t)) <|
      ih (Nat.succ q)) Z

/-- The answer `t` of the row with operands `a`, `b`. -/
def answerK (p : ℕ) (net : Net) (a b t : ℕ) : Bool :=
  rotK p (nth [] (Net.rows net) b) fun V => addK (Nat.add p 10) (nth [] (Net.rows net) a) V fun x =>
  force (Nat.add (nth 0 (Net.radii net) a) (nth 0 (Net.radii net) b)) fun ρ =>
  forwardK p (Net.gainGrid net) (Net.gainUp net) (fun ρ x => logitsK p (Net.table net) ρ x fun _ _ _ _ Z ζ =>
    force (nth 0 Z t) fun top => force (Nat.add ζ ζ) fun gap => gapK t top gap Z 0) (Net.layers net) ρ x

/-- The answers `ts` of the rows `ss`. -/
def heldK (p : ℕ) (net : Net) (ss : List ℕ) : List ℕ → Bool :=
  List.rec (motive := fun _ => List ℕ → Bool) (fun _ => true)
    (fun s _ ih ts => List.rec (motive := fun _ => Bool) false (fun t tt _ =>
      force (Nat.div s 96) fun a => force (Nat.succ (Nat.mod s 96)) fun b => guard (Nat.ble (Nat.succ t) 97) <|
      guard (Nat.beq (Nat.mod (Nat.mul t b) 97) a) <| guard (answerK p net a b t) (ih tt)) ts) ss

variable {depth : ℕ+}

theorem forwardK_spec {p gn gj : ℕ} {gain : ℝ} (hg : GainNear p gn gj gain) {I : Type*}
    {A : I → Channel → Channel → ℝ} {fin : ℕ → List ℕ → Bool} {ls : List Layer} {layers : List I}
    (hls : List.Forall₂ (fun l t => LayerNear p l (A t)) ls layers) :
    ∀ {ρ X x}, Near p ρ X x → forwardK p gn gj fin ls ρ X = true →
    ∃ ρ' X', Near p ρ' X' (Scale.stack epsilon gain (layers.map A) x) ∧ fin ρ' X' = true := by
  induction hls with
  | nil => exact fun hx h => ⟨_, _, hx, h⟩
  | @cons l t ls layers hl _ ih =>
    intro ρ X x hx h
    obtain ⟨I, j, ρn, N, I', j', ρy, Y, ρ', X', -, -, -, hX', h⟩ := blockK_spec hg hl hx h
    exact ih hX' h

private theorem gapK_spec {t top gap : ℕ} (Z : List ℕ) : ∀ {q : ℕ}, gapK t top gap Z q = true →
    ∀ i, i < Z.length → q + i ≠ t → at' Z i + gap < top := by
  induction Z with
  | nil => exact fun _ i hi => absurd hi (Nat.not_lt_zero i)
  | cons z Z ih =>
    intro q h i hi hne
    obtain ⟨h₁, h⟩ := of_guard h
    cases i with
    | zero =>
      have hb : Nat.beq q t = false := by
        rw [← Bool.not_eq_true]
        exact fun hb => hne (Nat.eq_of_beq_eq_true hb)
      rw [hb] at h₁
      exact Nat.le_of_ble_eq_true h₁
    | succ i => exact ih h i (by simpa using hi) (by omega)

/-- Logits near digits with a gap give the prediction. -/
private theorem predict_of_gap {p ζ : ℕ} {Z : List ℕ} {z : Token → ℝ} (hz : ∀ q : Token, |z q - (vec p Z : Token → ℝ) q| ≤ ζ * ulp p)
    {t : Token} (h : ∀ q : Token, q ≠ t → at' Z q.val + (ζ + ζ) < at' Z t.val) : Grokking.Protocol.predict z = t := by
  have hlt (q : Token) (hq : q ≠ t) : z q < z t := by
    have h₁ := (abs_le.1 (hz q)).2
    have h₂ := (abs_le.1 (hz t)).1
    have hd : (vec p Z : Token → ℝ) q + (ζ + ζ) * ulp p < (vec p Z : Token → ℝ) t := by
      have hr : (at' Z q.val : ℝ) + (ζ + ζ) < at' Z t.val := by exact_mod_cast h q hq
      have hu := ulp_pos p
      change dec p (p + 10) (at' Z q.val) + _ < dec p (p + 10) (at' Z t.val)
      have e (D : ℕ) : dec p (p + 10) D = ((D : ℝ) - 2 ^ (p + 10)) * ulp p := by
        unfold dec ulp
        ring
      rw [e, e, ← add_mul]
      exact mul_lt_mul_of_pos_right (by linarith) hu
    linarith
  rw [Grokking.Protocol.predict_eq_iff]
  refine ⟨fun c => ?_, fun c hc => hlt c hc.ne⟩
  by_cases hc : c = t
  · rw [hc]
  · exact (hlt c hc).le

private theorem answerK_spec {p : ℕ} {net : Net} {w : Paired.Weights 16 depth} (hw : NetNear p net w) {a b t : Token}
    (h : answerK p net a.val b.val t.val = true) : Grokking.Protocol.predict (logit w a b) = t := by
  simp only [answerK, force_eq, nth_eq] at h
  obtain ⟨X, hX, h⟩ := input_near (embedding_near hw a) (embedding_near hw b) h
  obtain ⟨ρ, X', hX', h⟩ := forwardK_spec hw.gain hw.layers hX h
  obtain ⟨I, j, ρh, H, Z, ζ, -, hlen, hz, h⟩ := logitsK_spec hw.table hX' h
  have hmap : (List.ofFn id).map (blockMatrix w) = List.ofFn (blockMatrix w) := by
    rw [List.map_ofFn]
    rfl
  rw [hmap] at hz
  refine predict_of_gap (z := logit w a b) hz fun q hq => ?_
  have := gapK_spec Z h q.val (by rw [hlen]; exact q.isLt) (by rw [zero_add]; exact fun e => hq (Fin.ext e))
  exact this

theorem heldK_spec {p : ℕ} {net : Net} {w : Paired.Weights 16 depth} (hw : NetNear p net w) (slots : List (Fin 9312)) :
    ∀ {ts : List ℕ}, heldK p net (slots.map Fin.val) ts = true → ∀ slot ∈ slots,
      Grokking.Protocol.predict (logit w (Reference.operands slot).1 (Reference.operands slot).2) =
        Reference.quotient (Reference.operands slot) := by
  induction slots with
  | nil => exact fun _ slot hs => absurd hs List.not_mem_nil
  | cons s slots ih =>
    intro ts h
    cases ts with
    | nil => exact absurd h Bool.false_ne_true
    | cons t ts =>
      change force (s.val / 96) (fun a => force (s.val % 96 + 1) fun b => guard (Nat.ble (Nat.succ t) 97) <|
        guard (Nat.beq (Nat.mod (Nat.mul t b) 97) a) <| guard (answerK p net a b t)
          (heldK p net (slots.map Fin.val) ts)) = true at h
      rw [force_eq, force_eq] at h
      obtain ⟨h₁, h⟩ := of_guard h
      obtain ⟨h₂, h⟩ := of_guard h
      obtain ⟨h₃, h⟩ := of_guard h
      have ht : t < 97 := Nat.le_of_ble_eq_true h₁
      have hq := quotient_of_mul (slot := s) ht (Nat.eq_of_beq_eq_true h₂)
      intro slot hs
      rcases List.mem_cons.1 hs with rfl | hs
      · rw [hq]
        exact answerK_spec hw (a := (Reference.operands slot).1) (b := (Reference.operands slot).2) (t := ⟨t, ht⟩) h₃
      · exact ih h slot hs

end

end Transformer.Rotate90.CapriNano
