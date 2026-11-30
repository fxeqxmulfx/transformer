module

public import Transformer.Rotate90.CapriNano.Row

/-!
# Pack the weights of a state

`netK` packs the table and the matrices by rows and by columns for one
chunk of rows. The scalar certificates of a state, such as its operator
bounds, are checked once for the state.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNano

open Transformer.Rotate90.CapriMini Paired Finset Landscape.Neural

noncomputable section

/-- The digits of a matrix with its Frobenius radius and an operator bound. -/
structure LayerData where
  mat : List (List ℕ)
  radius : ℕ
  op : ℕ

/-- The digits of all weights with their radii and bounds. -/
structure NetData where
  gainGrid : ℕ
  gainUp : ℕ
  degree : ℕ
  scale : ℕ
  table : List (List ℕ)
  radii : List ℕ
  radius : ℕ
  size : ℕ
  layers : List LayerData

/-- Pack a matrix by rows and by columns. -/
def packBothK (p m n : ℕ) (A : List (List ℕ)) (k : List ℕ → List ℕ → List ℕ → List ℕ → Bool) : Bool :=
  guard (Nat.beq (List.rec (motive := fun _ => ℕ) 0 (fun _ _ ih => Nat.succ ih) A) m) <|
  packK p n A fun Xs s => columnsK n A fun C => packK p m C fun Ys t => k Xs s Ys t

/-- Pack each layer. -/
def layersK (p : ℕ) (ls : List LayerData) : (List Layer → Bool) → Bool :=
  List.rec (motive := fun _ => (List Layer → Bool) → Bool) (fun k => k [])
    (fun l _ ih k => packBothK p 32 32 (LayerData.mat l) fun Xs s Ys t =>
      ih fun ls => k (List.cons (Layer.mk Xs s Ys t (LayerData.radius l) (LayerData.op l)) ls)) ls

/-- Pack all weights. -/
def netK (p : ℕ) (d : NetData) (k : Net → Bool) : Bool :=
  packBothK p 97 32 (NetData.table d) fun Xs s Ys t =>
  layersK p (NetData.layers d) fun ls =>
  k (Net.mk (NetData.gainGrid d) (NetData.gainUp d) (NetData.degree d) (NetData.scale d)
    (Table.mk Xs s Ys t (NetData.radius d) (NetData.size d)) (NetData.table d) (NetData.radii d) ls)

theorem length_rec {α : Type} (A : List α) : List.rec (motive := fun _ => ℕ) 0 (fun _ _ ih => Nat.succ ih) A = A.length := by
  induction A with
  | nil => rfl
  | cons a A ih => exact congrArg Nat.succ ih

theorem packBothK_spec {p m n : ℕ} {A : List (List ℕ)} {k : List ℕ → List ℕ → List ℕ → List ℕ → Bool}
    (h : packBothK p m n A k = true) : ∃ Xs s Ys t C, IsMat p m n A ∧ Packed p n A Xs s ∧ IsMat p n m C ∧
      Packed p m C Ys t ∧ (∀ i j, i < m → j < n → at' (row C j) i = at' (row A i) j) ∧ k Xs s Ys t = true := by
  obtain ⟨hlen, h⟩ := of_guard h
  have hlen := Nat.eq_of_beq_eq_true hlen
  rw [length_rec] at hlen
  obtain ⟨Xs, s, hA, hP, h⟩ := packK_spec A h
  obtain ⟨C, hC, hCA, h⟩ := columnsK_spec n h
  obtain ⟨Ys, t, hCm, hCP, hk⟩ := packK_spec C h
  rw [hlen] at hA hCA
  rw [hC] at hCm
  exact ⟨Xs, s, Ys, t, C, hA, hP, hCm, hCP, fun i j hi hj => (hCA j hj).2 i hi, hk⟩

end

end Transformer.Rotate90.CapriNano
