module

public import Transformer.Rotate90.CapriNano.ChunkSound
public import Transformer.Rotate90.CapriNano.OperatorSound

/-!
# Scalar certificates of a state

`dataK` checks everything that the row program assumes of a state beyond
its distance to the real weights: the residual gain, the degree of the
Taylor polynomial, the sizes of the table's rows and the operator bounds.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNano

open Transformer.Rotate90.CapriMini Paired Finset Landscape.Neural

noncomputable section

/-- The factorial. -/
def factN (n : ℕ) : ℕ := Nat.rec (motive := fun _ => ℕ) 1 (fun i ih => Nat.mul (Nat.succ i) ih) n

theorem factN_eq (n : ℕ) : factN n = n.factorial := by
  induction n with
  | zero => rfl
  | succ n ih => rw [Nat.factorial_succ, ← ih]; rfl

/-- The rows of the table have norm at most `size` with room for the radius. -/
def sizesOkK (p size : ℕ) (A : List (List ℕ)) : List ℕ → Bool :=
  List.rec (motive := fun _ => List ℕ → Bool) (fun rs => List.rec (motive := fun _ => Bool) true (fun _ _ _ => false) rs)
    (fun r _ ih rs => List.rec (motive := fun _ => Bool) false (fun ρ rt _ =>
      force (Nat.sub (Nat.shiftLeft size (Nat.sub p 32)) ρ) fun s =>
      guard (Nat.ble ρ (Nat.shiftLeft size (Nat.sub p 32))) <|
      guard (Nat.beq (lenL r) 32) <| guard (Nat.ble (sumSq (Nat.add p 10) r) (Nat.mul s s)) (ih rt)) rs) A

/-- All radii are at most `r`. -/
def radiiOk (r : ℕ) (rs : List ℕ) : Bool :=
  List.rec (motive := fun _ => Bool) true (fun ρ _ ih => guard (Nat.ble ρ r) ih) rs

/-- The integers of a matrix at 16 fractional bits, with bias `2 ^ 100`. -/
def coarseK (s c : ℕ) (r : List ℕ) : (List ℕ → Bool) → Bool :=
  List.rec (motive := fun _ => (List ℕ → Bool) → Bool) (fun k => k [])
    (fun d _ ih k => force (Nat.add (Nat.shiftRight d s) c) fun x => ih fun l => k (List.cons x l)) r

/-- All rows. -/
def coarseRowsK (s c : ℕ) (A : List (List ℕ)) : (List (List ℕ) → Bool) → Bool :=
  List.rec (motive := fun _ => (List (List ℕ) → Bool) → Bool) (fun k => k [])
    (fun r _ ih k => coarseK s c r fun x => ih fun l => k (List.cons x l)) A

/-- The operator bound of a layer, with room for the radius. -/
def opOkK (p : ℕ) (l : LayerData) : Bool :=
  force (Nat.sub (Nat.shiftRight (LayerData.op l) 16) 33) fun c =>
  guard (Nat.ble 33 (Nat.shiftRight (LayerData.op l) 16)) <|
  guard (Nat.ble (Nat.shiftLeft (LayerData.radius l) 16) (Nat.pow 2 p)) <|
  guard (Nat.beq (List.rec (motive := fun _ => ℕ) 0 (fun _ _ ih => Nat.succ ih) (LayerData.mat l)) 32) <|
  coarseRowsK (Nat.sub p 16) (Nat.sub (Nat.pow 2 100) (Nat.pow 2 26)) (LayerData.mat l) fun A => gramK A c

/-- All layers. -/
def opsOkK (p : ℕ) (ls : List LayerData) : Bool :=
  List.rec (motive := fun _ => Bool) true (fun l _ ih => guard (opOkK p l) ih) ls

/-- The scalar certificates of a state. -/
def dataK (p : ℕ) (d : NetData) : Bool :=
  guard (Nat.ble 32 p) <|
  guard (Nat.ble (Nat.mul 8 (Nat.mul (NetData.gainGrid d) (NetData.gainGrid d))) (Nat.pow 2 (Nat.mul 2 p))) <|
  guard (Nat.ble (Nat.pow 2 (Nat.mul 2 p)) (Nat.mul 8 (Nat.mul (Nat.succ (NetData.gainGrid d)) (Nat.succ (NetData.gainGrid d))))) <|
  guard (Nat.beq (NetData.gainUp d) 1518500250) <| guard (Nat.ble 1 (NetData.scale d)) <|
  guard (Nat.ble (Nat.pow 2 (Nat.add (Nat.add p (Nat.add (NetData.scale d) 7)) 8))
    (Nat.mul (factN (Nat.succ (NetData.degree d))) (Nat.pow 2 (Nat.mul (NetData.scale d) (Nat.succ (NetData.degree d)))))) <|
  guard (radiiOk (NetData.radius d) (NetData.radii d)) <|
  guard (sizesOkK p (NetData.size d) (NetData.table d) (NetData.radii d)) <|
  opsOkK p (NetData.layers d)

theorem sizesOkK_spec {p size : ℕ} (hp : 32 ≤ p) (A : List (List ℕ)) : ∀ {rs : List ℕ}, sizesOkK p size A rs = true →
    ∀ i, i < A.length → nrm (vec p (row A i) : Channel → ℝ) + at' rs i * ulp p ≤ fx size := by
  induction A with
  | nil => exact fun _ i hi => absurd hi (Nat.not_lt_zero i)
  | cons r A ih =>
    intro rs h i hi
    cases rs with
    | nil => exact absurd h Bool.false_ne_true
    | cons ρ rs =>
      change force (size <<< (p - 32) - ρ) (fun s => guard (Nat.ble ρ (size <<< (p - 32))) <|
        guard (Nat.beq (lenL r) 32) <| guard (Nat.ble (sumSq (p + 10) r) (Nat.mul s s)) (sizesOkK p size A rs)) = true at h
      rw [force_eq] at h
      obtain ⟨h₁, h⟩ := of_guard h
      obtain ⟨h₂, h⟩ := of_guard h
      obtain ⟨h₃, h⟩ := of_guard h
      cases i with
      | succ i => exact ih h i (by simpa using hi)
      | zero =>
        have hl := Nat.eq_of_beq_eq_true h₂
        rw [lenL_eq] at hl
        have hρ := Nat.le_of_ble_eq_true h₁
        have hsq : ((sumSq (p + 10) r : ℕ) : ℝ) ≤ ((size <<< (p - 32) - ρ : ℕ) : ℝ) * ((size <<< (p - 32) - ρ : ℕ) : ℝ) := by
          exact_mod_cast Nat.le_of_ble_eq_true h₃
        rw [sumSq_vec (ι := Channel) hl] at hsq
        have hpp : (0 : ℝ) < 2 ^ p := by positivity
        have hfx : fx size = ((size <<< (p - 32) : ℕ) : ℝ) * ulp p := by
          rw [Nat.shiftLeft_eq, fx, ulp, mul_one_div, div_eq_div_iff (by positivity) (by positivity)]
          push_cast
          rw [mul_assoc, ← pow_add, show p - 32 + 32 = p by omega]
        have hn : nrm (vec p r : Channel → ℝ) ≤ ((size <<< (p - 32) - ρ : ℕ) : ℝ) * ulp p := by
          refine Real.sqrt_le_iff.2 ⟨mul_nonneg (Nat.cast_nonneg _) (ulp_pos p).le, ?_⟩
          rw [ulp, mul_one_div, div_pow, le_div_iff₀ (by positivity), ← pow_mul, mul_comm p 2, pow_two (_ : ℝ)]
          exact hsq
        rw [Nat.cast_sub hρ, sub_mul, ← hfx] at hn
        change nrm (vec p r : Channel → ℝ) + ρ * ulp p ≤ fx size
        linarith

theorem radiiOk_spec {r : ℕ} (rs : List ℕ) (h : radiiOk r rs = true) (i : ℕ) : at' rs i ≤ r := by
  induction rs generalizing i with
  | nil => simp
  | cons ρ rs ih =>
    obtain ⟨h₁, h⟩ := of_guard h
    cases i with
    | zero => exact Nat.le_of_ble_eq_true h₁
    | succ i => exact ih h i

end

end Transformer.Rotate90.CapriNano
