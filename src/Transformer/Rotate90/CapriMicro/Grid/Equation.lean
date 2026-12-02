module

public import Transformer.Rotate90.CapriMicro.Grid.Net
public import Transformer.Rotate90.Defs

/-!
# One division equation on the grid

Source: the margin statement `fourBlock_division97_positiveMargin` in
`Transformer.Rotate90.CapriMicro.BlockMargins`, for one numerator at a time.

`equationK` finds the answer `t = a b ^ 95 mod 97` of `a / b`, checks `t b ≡ a`, and runs
the tied input, the four layers and the scores. `numeratorsK` builds the net and the gain
digit once and checks all 96 denominators of a run of numerators. `numeratorsK_covered`
turns a passing check into the margin `μ / 2 ^ p` of the real logits of `Data.weights` on
those numerators (`Covered`).
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro.Grid

open Transformer.Rotate90.CapriNano
open Transformer.Rotate90.CapriMini (residualGain)
open Finset Landscape.Neural

noncomputable section

/-- A class `t` with `t b ≡ a` is the label of `a / b`. -/
theorem division97Label_eq {a b t : Token} (hb : b ≠ 0) (h : t.val * b.val % 97 = a.val) :
    division97Label a b = t := by
  have : Fact (Nat.Prime 97) := ⟨by norm_num⟩
  have ha : ((a.val : ℕ) : ZMod 97) = (t.val : ZMod 97) * (b.val : ZMod 97) := by
    rw [← h, ZMod.natCast_mod, Nat.cast_mul]
  have eb : ((b.val : ℕ) : ZMod 97) = (b : ZMod 97) := ZMod.natCast_zmod_val (n := 97) b
  have hb' : ((b.val : ℕ) : ZMod 97) ≠ 0 := by
    rw [eb]
    exact hb
  unfold division97Label
  rw [ha, mul_div_cancel_right₀ _ hb']
  exact ZMod.natCast_zmod_val (n := 97) t

/-- The equation `a / b`: its answer, the forward pass and the margin `μ` at the answer. -/
def equationK (p d μ : ℕ) (net : Net) (a b : ℕ) : Bool :=
  force (Nat.mod (Nat.mul a (Nat.pow b 95)) 97) fun t =>
  guard (Nat.beq (Nat.mod (Nat.mul t b) 97) a) <|
  inputK p (nthL [] (Net.rows net) a) (nthL [] (Net.rows net) b) fun X =>
  passK p d (fun ρ Y => scoresK p (Net.tabRows net) (Net.tabSums net) μ t ρ Y) (Net.stages net) 4 X

/-- The logits are the scores of the hidden state against the net's table. -/
theorem logits_eq_dense {p : ℕ} {net : Net} {D : Data} (hn : NetNear p net D) {T : List (List ℕ)}
    (hT : ∀ i q, (matv p T : CapriMini.Paired.Channel 8 → Fin 97 → ℝ) i q = D.rowValue q i)
    (a b q : Token) :
    CapriNorm.logits D.weights a b q =
      dense (matv p T : CapriMini.Paired.Channel 8 → Fin 97 → ℝ) (CapriNorm.hidden D.weights a b) q := by
  simp only [CapriNorm.logits, tiedReadout, dense, hT, Data.rows_weights D (hn.square q)]

theorem equationK_margin {p d μ : ℕ} {net : Net} {D : Data} (hn : NetNear p net D)
    (hg : GainNear p d (residualGain 4)) {a b : Token} (hb : b ≠ 0)
    (h : equationK p d μ net a.val b.val = true) (q : Token) (hq : q ≠ division97Label a b) :
    μ * ulp p ≤ CapriNorm.logits D.weights a b (division97Label a b) - CapriNorm.logits D.weights a b q := by
  rw [equationK, force_eq] at h
  obtain ⟨ht, h⟩ := of_guard h
  set t : Token := ⟨a.val * b.val ^ 95 % 97, Nat.mod_lt _ (by norm_num)⟩ with ht_def
  have hl : division97Label a b = t := division97Label_eq hb (Nat.eq_of_beq_eq_true ht)
  rw [hl] at hq ⊢
  rw [nthL_eq, nthL_eq] at h
  obtain ⟨hla, hda, hva⟩ := hn.rows a
  obtain ⟨hlb, hdb, hvb⟩ := hn.rows b
  obtain ⟨X, hX, h⟩ := inputK_near hla hlb hdb h
  have hx : (fun i => vec p (row net.rows a.val) i + rotate90 (vec p (row net.rows b.val)) i) =
      tiedInput (CapriNorm.rows D.weights) a b := by
    funext i
    simp only [tiedInput, Data.rows_weights D (hn.square a), Data.rows_weights D (hn.square b)]
    congr 1
    · exact hva i
    · unfold rotate90
      split_ifs <;> rw [hvb]
  rw [hx] at hX
  obtain ⟨ρ', Y, hY, h⟩ := passK_near hg hn.stages hX h
  obtain ⟨T, hT, hP, hTv⟩ := hn.table
  have hmargin := scoresK_margin hT hP hY (t := t) h q hq
  rw [logits_eq_dense hn hTv, logits_eq_dense hn hTv, CapriNorm.hidden_eq_fold]
  exact hmargin

/-- The denominators `1, …, n` of the numerator `a`. -/
def denomsK (p d μ : ℕ) (net : Net) (a : ℕ) (n : ℕ) : Bool :=
  Nat.rec (motive := fun _ => Bool) true (fun m ih => guard (equationK p d μ net a (Nat.succ m)) ih) n

theorem denomsK_spec {p d μ : ℕ} {net : Net} {a : ℕ} (n : ℕ) :
    denomsK p d μ net a n = true → ∀ b, 0 < b → b ≤ n → equationK p d μ net a b = true := by
  induction n with
  | zero => exact fun _ b h0 hn => absurd hn (by omega)
  | succ n ih =>
    intro h b h0 hn
    have h' : guard (equationK p d μ net a (n + 1)) (denomsK p d μ net a n) = true := h
    obtain ⟨h₁, h₂⟩ := of_guard h'
    rcases Nat.lt_or_ge b (n + 1) with hb | hb
    · exact ih h₂ b h0 (by omega)
    · obtain rfl : b = n + 1 := by omega
      exact h₁

/-- Every numerator in `[lo, lo + n)` has the margin `m` on every nonzero denominator. -/
def Covered (w : Weights 8 16 4) (m : ℝ) (lo n : ℕ) : Prop :=
  ∀ a : Token, lo ≤ a.val → a.val < lo + n → ∀ b : Token, b ≠ 0 → ∀ q : Token,
    q ≠ division97Label a b → m ≤ CapriNorm.logits w a b (division97Label a b) - CapriNorm.logits w a b q

theorem Covered.append {w : Weights 8 16 4} {m : ℝ} {lo n k : ℕ} (h₁ : Covered w m lo n)
    (h₂ : Covered w m (lo + n) k) : Covered w m lo (n + k) := fun a ha₁ ha₂ =>
  (Nat.lt_or_ge a.val (lo + n)).elim (fun h => h₁ a ha₁ h) fun h => h₂ a h (by omega)

/-- The numerators `lo, …, lo + n - 1`, with one net and one gain digit. -/
def numeratorsK (p μ : ℕ) (D : Data) (lo n : ℕ) : Bool :=
  netK p D fun net => gainK p fun d =>
    Nat.rec (motive := fun _ => Bool) true (fun m ih => guard (denomsK p d μ net (Nat.add lo m) 96) ih) n

theorem numerators_rec {p d μ : ℕ} {net : Net} {lo : ℕ} (n : ℕ)
    (h : Nat.rec (motive := fun _ => Bool) true
      (fun m ih => guard (denomsK p d μ net (Nat.add lo m) 96) ih) n = true) :
    ∀ m, m < n → denomsK p d μ net (lo + m) 96 = true := by
  induction n with
  | zero => exact fun m hm => absurd hm (Nat.not_lt_zero m)
  | succ n ih =>
    intro m hm
    have h' : guard (denomsK p d μ net (Nat.add lo n) 96) (Nat.rec (motive := fun _ => Bool) true
        (fun m ih => guard (denomsK p d μ net (Nat.add lo m) 96) ih) n) = true := h
    obtain ⟨h₁, h₂⟩ := of_guard h'
    rcases Nat.lt_or_ge m n with hmn | hmn
    · exact ih h₂ m hmn
    · obtain rfl : m = n := by omega
      exact h₁

/-- **A passing check of the numerators `lo, …, lo + n - 1` gives the margin `μ / 2 ^ p`**
on each of their nonzero denominators. -/
theorem numeratorsK_covered {p μ : ℕ} (hp : 12 ≤ p) {D : Data} {lo n : ℕ}
    (h : numeratorsK p μ D lo n = true) : Covered D.weights (μ * ulp p) lo n := by
  intro a ha₁ ha₂ b hb q hq
  obtain ⟨net, hn, h⟩ := netK_spec hp h
  obtain ⟨d, hg, h⟩ := gainK_spec h
  have hd := numerators_rec n h (a.val - lo) (by omega)
  rw [show lo + (a.val - lo) = a.val by omega] at hd
  have hb0 : 0 < b.val := Nat.pos_of_ne_zero fun e => hb (Fin.ext e)
  exact equationK_margin hn hg hb (denomsK_spec 96 hd b.val hb0 (by omega)) q hq

end

end Transformer.Rotate90.CapriMicro.Grid
