module

public import Transformer.Rotate90.CapriMicro.Grid.Data

/-!
# The certificate's view of capri-micro weights

Source: the capri-norm model `Transformer.Rotate90.CapriMicro.CapriNorm` at W16/D4/FFN16.

`netK` builds, in the kernel, what the forward checks need from `Data` at precision `p`:
the lifted rows, each layer's packed matrices (`stagesK`) and the transposed table packed
for the scores. It checks that every row has mean square below one (`squaresK`) and the
Frobenius bounds. `NetNear` records what this says about the real weights
`Data.weights`, and `netK_spec` proves it.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro.Grid

open Transformer.Rotate90.CapriNano
open Finset Landscape.Neural

noncomputable section

/-- Each row of 12-bit digits has mean square below one: `∑ X² < 16 · 2 ^ 24`. -/
def squaresK : List (List ℕ) → Bool :=
  List.rec (motive := fun _ => Bool) true
    (fun r _ ih => guard (Nat.ble (Nat.succ (sumSq 22 r)) 268435456) ih)

theorem squaresK_spec : ∀ {A : List (List ℕ)}, squaresK A = true →
    ∀ j, j < A.length → sumSq 22 (row A j) < 268435456
  | [], _, j, hj => absurd hj (Nat.not_lt_zero j)
  | r :: A, h, j, hj => by
    have h' : guard (Nat.ble (Nat.succ (sumSq 22 r)) 268435456) (squaresK A) = true := h
    obtain ⟨h₁, h₂⟩ := of_guard h'
    cases j with
    | zero => exact Nat.le_of_ble_eq_true h₁
    | succ j => exact squaresK_spec h₂ j (by simpa using hj)

theorem meanSquare_lt_one {D : Data} {q : Token} (hl : (row D.rows q.val).length = 16)
    (h : sumSq 22 (row D.rows q.val) < 268435456) : meanSquare (D.rowValue q) < 1 := by
  have hs : (sumSq 22 (row D.rows q.val) : ℝ) = (∑ i, (D.rowValue q i) ^ 2) * 2 ^ 24 :=
    sumSq_vec (ι := CapriMini.Paired.Channel 8) hl
  have hr : ((sumSq 22 (row D.rows q.val) : ℕ) : ℝ) < ((268435456 : ℕ) : ℝ) := Nat.cast_lt.2 h
  rw [hs, show ((268435456 : ℕ) : ℝ) = 16 * 2 ^ 24 by norm_num] at hr
  have hsum : ∑ i, (D.rowValue q i) ^ 2 < 16 := lt_of_mul_lt_mul_right hr (by positivity)
  unfold meanSquare
  rw [card_enum, div_lt_one (by norm_num)]
  exact_mod_cast hsum

/-- Lift, pack and bound each layer. -/
def stagesK (p : ℕ) : List LayerData → (List Stage → Bool) → Bool :=
  List.rec (motive := fun _ => (List Stage → Bool) → Bool) (fun k => k [])
    (fun l _ ih k =>
      guard (Nat.beq (countL (LayerData.up l)) 16) <| guard (Nat.beq (countL (LayerData.down l)) 16) <|
      liftRowsK p (LayerData.up l) fun A => packK p 16 A fun Xs s =>
      guard (Nat.ble (sqSum (Nat.add p 10) A)
        (Nat.mul (Nat.mul (LayerData.upF l) (LayerData.upF l)) (Nat.pow 2 (Nat.mul 2 p)))) <|
      liftRowsK p (LayerData.down l) fun B => packK p 16 B fun Ys t =>
      guard (Nat.ble (sqSum (Nat.add p 10) B)
        (Nat.mul (Nat.mul (LayerData.downF l) (LayerData.downF l)) (Nat.pow 2 (Nat.mul 2 p)))) <|
      ih fun ss => k (List.cons (Stage.mk Xs s (LayerData.upF l) Ys t (LayerData.downF l)) ss))

/-- A lifted, packed and bounded matrix is the grid matrix of the 12-bit one. -/
theorem lifted_near {p F : ℕ} (hp : 12 ≤ p) {A : List (List ℕ)} (hA : A.length = 16)
    {κ ι : Type*} [Fintype κ] [Fintype ι] [Enum κ 16] [Enum ι 16] {k : List ℕ → List ℕ → Bool}
    (h : liftRowsK p A (fun B => packK p 16 B fun Xs s =>
      guard (Nat.ble (sqSum (Nat.add p 10) B) (Nat.mul (Nat.mul F F) (Nat.pow 2 (Nat.mul 2 p))))
        (k Xs s)) = true) :
    ∃ Xs s, (∃ B, IsMat p 16 16 B ∧ Packed p 16 B Xs s ∧ frob (matv 12 A : κ → ι → ℝ) ≤ F ∧
      (matv 12 A : κ → ι → ℝ) = matv p B) ∧ k Xs s = true := by
  obtain ⟨B, hB, hrows, h⟩ := liftRowsK_spec A h
  obtain ⟨Xs, s, hM, hP, h⟩ := packK_spec B h
  obtain ⟨hF, hk⟩ := of_guard h
  rw [hB, hA] at hM
  have heq : (matv 12 A : κ → ι → ℝ) = matv p B :=
    matv_lift hp fun j hj i hi => (hrows j (by rw [hA]; exact hj)).2.2.2 i hi
  refine ⟨Xs, s, ⟨B, hM, hP, ?_, heq⟩, hk⟩
  rw [heq]
  exact frob_le hM (by rw [show 2 * p = Nat.mul 2 p from rfl]; exact hF)

theorem stagesK_spec {p : ℕ} (hp : 12 ≤ p) (ls : List LayerData) : ∀ {k : List Stage → Bool},
    stagesK p ls k = true → ∃ ss : List Stage,
      List.Forall₂ (fun s l => StageNear p s (matv 12 l.up) (matv 12 l.down)) ss ls ∧ k ss = true := by
  induction ls with
  | nil => exact fun h => ⟨[], List.Forall₂.nil, h⟩
  | cons l ls ih =>
    intro k h
    obtain ⟨hu, h⟩ := of_guard h
    obtain ⟨hd, h⟩ := of_guard h
    have hul : l.up.length = 16 := (countL_eq _).symm.trans (Nat.eq_of_beq_eq_true hu)
    have hdl : l.down.length = 16 := (countL_eq _).symm.trans (Nat.eq_of_beq_eq_true hd)
    obtain ⟨Xs, s, hU, h⟩ := lifted_near (κ := CapriMini.Paired.Channel 8)
      (ι := CapriMini.Projected.Inner 16) (F := l.upF) hp hul h
    obtain ⟨Ys, t, hW, h⟩ := lifted_near (κ := CapriMini.Projected.Inner 16)
      (ι := CapriMini.Paired.Channel 8) (F := l.downF) hp hdl h
    obtain ⟨ss, hss, hk⟩ := ih h
    exact ⟨_, List.Forall₂.cons ⟨hU, hW⟩ hss, hk⟩

/-- What the forward checks use: lifted rows, packed layers and the packed transposed table. -/
structure Net where
  rows : List (List ℕ)
  stages : List Stage
  tabRows : List ℕ
  tabSums : List ℕ

/-- What a net's data says about the real weights of `D`. -/
structure NetNear (p : ℕ) (net : Net) (D : Data) : Prop where
  rows : ∀ q : Token, (row net.rows q.val).length = 16 ∧ Digits (p + 10) (row net.rows q.val) ∧
    ∀ i, (vec p (row net.rows q.val) : CapriMini.Paired.Channel 8 → ℝ) i = D.rowValue q i
  square : ∀ q : Token, meanSquare (D.rowValue q) < 1
  stages : List.Forall₂ (fun s l => StageNear p s l.up l.down) net.stages
    (CapriNorm.layers D.weights)
  table : ∃ T, IsMat p 16 97 T ∧ Packed p 97 T net.tabRows net.tabSums ∧
    ∀ i q, (matv p T : CapriMini.Paired.Channel 8 → Fin 97 → ℝ) i q = D.rowValue q i

/-- Build the net of `D` at precision `p`. -/
def netK (p : ℕ) (D : Data) (k : Net → Bool) : Bool :=
  guard (Nat.beq (countL (Data.rows D)) 97) <| guard (squaresK (Data.rows D)) <|
  guard (Nat.beq (countL (Data.layers D)) 4) <|
  liftRowsK p (Data.rows D) fun R =>
  columnsK 16 R fun T => packK p 97 T fun Xs s =>
  stagesK p (Data.layers D) fun ss => k (Net.mk R ss Xs s)

theorem stages_layers {p : ℕ} {D : Data} {ss : List Stage} (h4 : D.layers.length = 4)
    (hss : List.Forall₂ (fun s l => StageNear p s (matv 12 l.up) (matv 12 l.down)) ss D.layers) :
    List.Forall₂ (fun s l => StageNear p s l.up l.down) ss (CapriNorm.layers D.weights) := by
  rw [List.forall₂_iff_get] at hss ⊢
  refine ⟨by rw [hss.1, CapriNorm.layers_length, h4]; rfl, fun i h₁ h₂ => ?_⟩
  have hi : i < D.layers.length := hss.1 ▸ h₁
  have hl := hss.2 i h₁ hi
  have hi4 : i < 4 := h4 ▸ hi
  have e := CapriNorm.layers_getElem D.weights ⟨i, hi4⟩
  simp only [List.get_eq_getElem] at hl ⊢
  rw [e]
  change StageNear p _ (matv 12 (D.layerAt i).up) (matv 12 (D.layerAt i).down)
  rw [Data.layerAt, List.getD_eq_getElem _ _ hi]
  exact hl

theorem netK_spec {p : ℕ} (hp : 12 ≤ p) {D : Data} {k : Net → Bool} (h : netK p D k = true) :
    ∃ net, NetNear p net D ∧ k net = true := by
  obtain ⟨h97, h⟩ := of_guard h
  obtain ⟨hsq, h⟩ := of_guard h
  obtain ⟨h4, h⟩ := of_guard h
  have h97' : D.rows.length = 97 := (countL_eq _).symm.trans (Nat.eq_of_beq_eq_true h97)
  have h4' : D.layers.length = 4 := (countL_eq _).symm.trans (Nat.eq_of_beq_eq_true h4)
  obtain ⟨R, hR, hrows, h⟩ := liftRowsK_spec D.rows h
  obtain ⟨T, hT, hcols, h⟩ := columnsK_spec 16 h
  obtain ⟨Xs, s, hM, hP, h⟩ := packK_spec T h
  obtain ⟨ss, hss, hk⟩ := stagesK_spec hp D.layers h
  rw [hT] at hM
  have hvec (q : Token) (i : CapriMini.Paired.Channel 8) :
      dec p (p + 10) (at' (row R q.val) (idx i)) = D.rowValue q i := by
    rw [(hrows q.val (by rw [h97']; exact q.isLt)).2.2.2 _ (idx_lt i), dec_lift hp]
    rfl
  refine ⟨Net.mk R ss Xs s, ⟨fun q => ?_, fun q => ?_, stages_layers h4' hss, ⟨T, hM, hP, ?_⟩⟩, hk⟩
  · obtain ⟨-, hl, hd, -⟩ := hrows q.val (by rw [h97']; exact q.isLt)
    exact ⟨hl, hd, hvec q⟩
  · obtain ⟨hl, -⟩ := hrows q.val (by rw [h97']; exact q.isLt)
    exact meanSquare_lt_one hl (squaresK_spec hsq q.val (by rw [h97']; exact q.isLt))
  · intro i q
    obtain ⟨-, hc⟩ := hcols (idx i) (idx_lt i)
    change dec p (p + 10) (at' (row T (idx i)) q.val) = _
    rw [hc q.val (by rw [hR, h97']; exact q.isLt)]
    exact hvec q i

end

end Transformer.Rotate90.CapriMicro.Grid
