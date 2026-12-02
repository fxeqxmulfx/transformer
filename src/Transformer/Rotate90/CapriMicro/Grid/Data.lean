module

public import Transformer.Rotate90.CapriMicro.Grid.Scores
public import Transformer.Rotate90.CapriMicro.CapriNorm

/-!
# Capri-micro weights from 12-bit digits

Source: the capri-norm model `Transformer.Rotate90.CapriMicro.CapriNorm` at W16/D4/FFN16.

`Data` lists digits with 12 fractional bits and bias `2 ^ 22`: the normalized tied rows,
and for each layer its up and down matrices with bounds of their Frobenius norms. Its
real weights `Data.weights` take the matrices as they are. For the tied table they take
each row `r_q`, of mean square `m_q < 1`, times `c_q = √(ε / (1 - m_q))`. Then
`ε + c_q² m_q = c_q²`, so RMSNorm returns `r_q` exactly (`Data.rows_weights`): the
normalized rows are exact grid values, and only the residual stream needs a radius.

`liftRowsK` moves 12-bit digits to the certificate's precision `p` by a shift, which keeps
their values (`dec_lift`); `stagesK` packs each layer's lifted matrices for `linK` and
checks its Frobenius bounds.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro.Grid

open Transformer.Rotate90.CapriNano
open Transformer.Rotate90.CapriMini (epsilon)
open Finset Landscape.Neural

noncomputable section

/-- One layer: the up matrix by channel, the down matrix by inner coordinate, and integer
bounds of their Frobenius norms. -/
structure LayerData where
  up : List (List ℕ)
  upF : ℕ
  down : List (List ℕ)
  downF : ℕ

/-- The weights of a W16/D4/FFN16 capri-norm model in 12-bit digits. -/
structure Data where
  rows : List (List ℕ)
  layers : List LayerData

namespace Data

/-- Row `q` of the table at channel `i`. -/
def rowValue (D : Data) (q : Token) (i : CapriMini.Paired.Channel 8) : ℝ :=
  dec 12 22 (at' (row D.rows q.val) (idx i))

/-- The factor that makes RMSNorm return the row exactly. -/
def rowScale (D : Data) (q : Token) : ℝ :=
  Real.sqrt (epsilon / (1 - meanSquare (D.rowValue q)))

/-- Layer `l`, or an empty one. -/
def layerAt (D : Data) (l : ℕ) : LayerData := D.layers.getD l ⟨[], 0, [], 0⟩

/-- The real weights of the digits. -/
def weights (D : Data) : Weights 8 16 4
  | .inl (q, i) => D.rowScale q * D.rowValue q i
  | .inr (l, .inl (i, j)) => matv 12 (D.layerAt l.val).up i j
  | .inr (l, .inr (j, i)) => matv 12 (D.layerAt l.val).down j i

theorem meanSquare_smul (c : ℝ) (v : CapriMini.Paired.Channel 8 → ℝ) :
    meanSquare (fun i => c * v i) = c ^ 2 * meanSquare v := by
  simp only [meanSquare, mul_pow, ← Finset.mul_sum, mul_div_assoc]

/-- Rows of mean square below one are the normalized rows of the weights. -/
theorem rows_weights (D : Data) {q : Token} (hq : meanSquare (D.rowValue q) < 1) :
    CapriNorm.rows D.weights q = D.rowValue q := by
  funext i
  set m := meanSquare (D.rowValue q)
  have he : (0 : ℝ) < epsilon := by norm_num [epsilon]
  have hm : 0 < 1 - m := by linarith
  have hc : 0 < D.rowScale q := Real.sqrt_pos.2 (div_pos he hm)
  have hc2 : D.rowScale q ^ 2 = epsilon / (1 - m) := Real.sq_sqrt (div_pos he hm).le
  have hden : epsilon + meanSquare (fun j => D.rowScale q * D.rowValue q j) = D.rowScale q ^ 2 := by
    rw [meanSquare_smul, hc2]
    field_simp
    ring
  change D.rowScale q * D.rowValue q i /
    Real.sqrt (epsilon + meanSquare (fun j => D.rowScale q * D.rowValue q j)) = D.rowValue q i
  rw [hden, Real.sqrt_sq hc.le, mul_div_cancel_left₀ _ hc.ne']

end Data

/-- Shifting a 12-bit digit to precision `p` keeps its value. -/
theorem dec_lift {p : ℕ} (hp : 12 ≤ p) (D : ℕ) :
    dec p (p + 10) (D <<< (p - 12)) = dec 12 22 D := by
  obtain ⟨s, rfl⟩ := Nat.exists_eq_add_of_le hp
  rw [Nat.add_sub_cancel_left, Nat.shiftLeft_eq]
  unfold dec
  push_cast
  rw [show 12 + s + 10 = 22 + s by ring, pow_add, pow_add]
  field_simp

/-- The length of a list. -/
def countL {α : Type} (l : List α) : ℕ := List.rec (motive := fun _ => ℕ) 0 (fun _ _ ih => Nat.succ ih) l

theorem countL_eq {α : Type} (l : List α) : countL l = l.length := by
  induction l with
  | nil => rfl
  | cons a l ih => exact congrArg Nat.succ ih

/-- A row of 12-bit digits at precision `p`. -/
def liftK (p : ℕ) (l : List ℕ) (k : List ℕ → Bool) : Bool :=
  mapK (Nat.pow 2 (Nat.succ (Nat.add p 10))) (fun _ => true) (fun D => Nat.shiftLeft D (Nat.sub p 12)) l k

/-- Rows of 16 12-bit digits at precision `p`. -/
def liftRowsK (p : ℕ) : List (List ℕ) → (List (List ℕ) → Bool) → Bool :=
  List.rec (motive := fun _ => (List (List ℕ) → Bool) → Bool) (fun k => k [])
    (fun r _ ih k => guard (Nat.beq (lenL r) 16) <| liftK p r fun r' => ih fun rs => k (List.cons r' rs))

theorem liftRowsK_spec {p : ℕ} (A : List (List ℕ)) : ∀ {k : List (List ℕ) → Bool},
    liftRowsK p A k = true → ∃ B : List (List ℕ), B.length = A.length ∧
      (∀ j, j < A.length → (row A j).length = 16 ∧ (row B j).length = 16 ∧ Digits (p + 10) (row B j) ∧
        ∀ i, i < 16 → at' (row B j) i = at' (row A j) i <<< (p - 12)) ∧ k B = true := by
  induction A with
  | nil => exact fun h => ⟨[], rfl, fun j hj => absurd hj (Nat.not_lt_zero j), h⟩
  | cons r A ih =>
    intro k h
    obtain ⟨hl, h⟩ := of_guard h
    obtain ⟨r', hlen, hdig, hout, h⟩ := mapK_spec (e := p + 10) r h
    obtain ⟨B, hB, hrows, hk⟩ := ih h
    have hr : r.length = 16 := (lenL_eq r).symm.trans (Nat.eq_of_beq_eq_true hl)
    refine ⟨r' :: B, by simp [hB], fun j hj => ?_, hk⟩
    cases j with
    | zero => exact ⟨hr, hlen.trans hr, hdig, fun i hi => (hout i (by rw [hr]; exact hi)).2⟩
    | succ j => exact hrows j (by simpa using hj)

/-- The lifted matrix has the values of the 12-bit one. -/
theorem matv_lift {p : ℕ} (hp : 12 ≤ p) {A B : List (List ℕ)}
    (h : ∀ j, j < 16 → ∀ i, i < 16 → at' (row B j) i = at' (row A j) i <<< (p - 12))
    {κ ι : Type*} [Fintype κ] [Fintype ι] [Enum κ 16] [Enum ι 16] :
    (matv 12 A : κ → ι → ℝ) = matv p B := by
  funext k i
  simp only [matv]
  rw [h _ (idx_lt k) _ (idx_lt i), dec_lift hp]

end

end Transformer.Rotate90.CapriMicro.Grid
