module

public import Transformer.Rotate90.CapriNano.DataSound

/-!
# The packed weights of a state

`packedK` checks that a packed net comes from the digits of a state, once
for all chunks of the state's batch.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNano

open Transformer.Rotate90.CapriMini Paired Finset Landscape.Neural

noncomputable section

/-- Equality of lists of lists of numerals. -/
def eqLL (as : List (List ℕ)) : List (List ℕ) → Bool :=
  List.rec (motive := fun _ => List (List ℕ) → Bool)
    (fun bs => List.rec (motive := fun _ => Bool) true (fun _ _ _ => false) bs)
    (fun a _ ih bs => List.rec (motive := fun _ => Bool) false (fun b bt _ => guard (eqL a b) (ih bt)) bs) as

/-- Equality of packed layers. -/
def eqLayers (as : List Layer) : List Layer → Bool :=
  List.rec (motive := fun _ => List Layer → Bool)
    (fun bs => List.rec (motive := fun _ => Bool) true (fun _ _ _ => false) bs)
    (fun a _ ih bs => List.rec (motive := fun _ => Bool) false (fun b bt _ =>
      guard (eqL (Layer.rows a) (Layer.rows b)) <| guard (eqL (Layer.rowSums a) (Layer.rowSums b)) <|
      guard (eqL (Layer.cols a) (Layer.cols b)) <| guard (eqL (Layer.colSums a) (Layer.colSums b)) <|
      guard (Nat.beq (Layer.radius a) (Layer.radius b)) <| guard (Nat.beq (Layer.op a) (Layer.op b)) <| ih bt) bs) as

/-- Equality of packed nets. -/
def eqNet (a b : Net) : Bool :=
  guard (Nat.beq (Net.gainGrid a) (Net.gainGrid b)) <| guard (Nat.beq (Net.gainUp a) (Net.gainUp b)) <|
  guard (Nat.beq (Net.degree a) (Net.degree b)) <| guard (Nat.beq (Net.scale a) (Net.scale b)) <|
  guard (eqL (Table.rows (Net.table a)) (Table.rows (Net.table b))) <|
  guard (eqL (Table.rowSums (Net.table a)) (Table.rowSums (Net.table b))) <|
  guard (eqL (Table.cols (Net.table a)) (Table.cols (Net.table b))) <|
  guard (eqL (Table.colSums (Net.table a)) (Table.colSums (Net.table b))) <|
  guard (Nat.beq (Table.radius (Net.table a)) (Table.radius (Net.table b))) <|
  guard (Nat.beq (Table.size (Net.table a)) (Table.size (Net.table b))) <|
  guard (eqLL (Net.rows a) (Net.rows b)) <| guard (eqL (Net.radii a) (Net.radii b)) <|
  eqLayers (Net.layers a) (Net.layers b)

/-- The net is the packed form of the digits. -/
def packedK (p : ℕ) (d : NetData) (net : Net) : Bool := netK p d fun a => eqNet a net

private theorem eqLL_spec (as : List (List ℕ)) : ∀ {bs : List (List ℕ)}, eqLL as bs = true → as = bs := by
  induction as with
  | nil =>
    intro bs h
    cases bs with
    | nil => rfl
    | cons b bs => exact absurd h Bool.false_ne_true
  | cons a as ih =>
    intro bs h
    cases bs with
    | nil => exact absurd h Bool.false_ne_true
    | cons b bs =>
      obtain ⟨h₁, h₂⟩ := of_guard h
      rw [eqL_spec _ h₁, ih h₂]

private theorem eqLayers_spec (as : List Layer) : ∀ {bs : List Layer}, eqLayers as bs = true → as = bs := by
  induction as with
  | nil =>
    intro bs h
    cases bs with
    | nil => rfl
    | cons b bs => exact absurd h Bool.false_ne_true
  | cons a as ih =>
    intro bs h
    cases bs with
    | nil => exact absurd h Bool.false_ne_true
    | cons b bs =>
      obtain ⟨h₁, h⟩ := of_guard h
      obtain ⟨h₂, h⟩ := of_guard h
      obtain ⟨h₃, h⟩ := of_guard h
      obtain ⟨h₄, h⟩ := of_guard h
      obtain ⟨h₅, h⟩ := of_guard h
      obtain ⟨h₆, h⟩ := of_guard h
      have e : a = b := by
        cases a
        cases b
        have e₁ := eqL_spec _ h₁
        have e₂ := eqL_spec _ h₂
        have e₃ := eqL_spec _ h₃
        have e₄ := eqL_spec _ h₄
        have e₅ := Nat.eq_of_beq_eq_true h₅
        have e₆ := Nat.eq_of_beq_eq_true h₆
        dsimp only at e₁ e₂ e₃ e₄ e₅ e₆
        rw [e₁, e₂, e₃, e₄, e₅, e₆]
      rw [e, ih h]

private theorem eqNet_spec {a b : Net} (h : eqNet a b = true) : a = b := by
  obtain ⟨h₁, h⟩ := of_guard h
  obtain ⟨h₂, h⟩ := of_guard h
  obtain ⟨h₃, h⟩ := of_guard h
  obtain ⟨h₄, h⟩ := of_guard h
  obtain ⟨h₅, h⟩ := of_guard h
  obtain ⟨h₆, h⟩ := of_guard h
  obtain ⟨h₇, h⟩ := of_guard h
  obtain ⟨h₈, h⟩ := of_guard h
  obtain ⟨h₉, h⟩ := of_guard h
  obtain ⟨h₁₀, h⟩ := of_guard h
  obtain ⟨h₁₁, h⟩ := of_guard h
  obtain ⟨h₁₂, h⟩ := of_guard h
  obtain ⟨g, gu, n, s, ⟨r₁, r₂, r₃, r₄, r₅, r₆⟩, rows, radii, ls⟩ := a
  obtain ⟨g', gu', n', s', ⟨r₁', r₂', r₃', r₄', r₅', r₆'⟩, rows', radii', ls'⟩ := b
  have e₁ := Nat.eq_of_beq_eq_true h₁
  have e₂ := Nat.eq_of_beq_eq_true h₂
  have e₃ := Nat.eq_of_beq_eq_true h₃
  have e₄ := Nat.eq_of_beq_eq_true h₄
  have e₅ := eqL_spec _ h₅
  have e₆ := eqL_spec _ h₆
  have e₇ := eqL_spec _ h₇
  have e₈ := eqL_spec _ h₈
  have e₉ := Nat.eq_of_beq_eq_true h₉
  have e₁₀ := Nat.eq_of_beq_eq_true h₁₀
  have e₁₁ := eqLL_spec _ h₁₁
  have e₁₂ := eqL_spec _ h₁₂
  have e₁₃ := eqLayers_spec _ h
  dsimp only at e₁ e₂ e₃ e₄ e₅ e₆ e₇ e₈ e₉ e₁₀ e₁₁ e₁₂ e₁₃
  rw [e₁, e₂, e₃, e₄, e₅, e₆, e₇, e₈, e₉, e₁₀, e₁₁, e₁₂, e₁₃]

theorem packedK_spec {depth : ℕ+} {p : ℕ} {d : NetData} {net : Net} {w : Paired.Weights 16 depth} (hd : DataNear p d w)
    (h : packedK p d net = true) : NetNear p net w := by
  obtain ⟨a, ha, h⟩ := netK_spec hd h
  rwa [eqNet_spec h] at ha

end

end Transformer.Rotate90.CapriNano
