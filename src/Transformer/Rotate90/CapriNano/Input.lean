module

public import Transformer.Rotate90.CapriNano.Logits
public import Transformer.Rotate90.CapriNano.BlockBack
public import Transformer.Rotate90.CapriMini.RowAdjoint

/-!
# The tied input on the grid

The quarter-turn swaps the two digits of a pair and negates one of them,
which on a digit `D` with bias `G` is `2 G - D`.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNano

open Transformer.Rotate90.CapriMini Paired Finset Landscape.Neural

noncomputable section

/-- Entry `n` of a list. -/
def nth {α : Type} (d : α) (l : List α) : ℕ → α :=
  List.rec (motive := fun _ => ℕ → α) (fun _ => d)
    (fun a _ ih n => Nat.rec (motive := fun _ => α) a (fun m _ => ih m) n) l

theorem nth_eq {α : Type} (d : α) (l : List α) : ∀ n, nth d l n = l.getD n d := by
  induction l with
  | nil => exact fun n => by simp [nth]
  | cons a l ih =>
    intro n
    cases n with
    | zero => rfl
    | succ n => exact ih n

/-- A map of `n` pairs of digits, whose images are below `G2`. -/
def pairsK (G2 : ℕ) (f g : ℕ → ℕ → ℕ) (n : ℕ) : List ℕ → (List ℕ → Bool) → Bool :=
  Nat.rec (motive := fun _ => List ℕ → (List ℕ → Bool) → Bool) (fun _ k => k [])
    (fun _ ih l k => List.rec (motive := fun _ => Bool) false (fun a t _ =>
      List.rec (motive := fun _ => Bool) false (fun b t _ =>
        force (f a b) fun x => force (g a b) fun y => guard (Nat.ble (Nat.succ x) G2) <|
          guard (Nat.ble (Nat.succ y) G2) <| ih t fun o => k (List.cons x (List.cons y o))) t) l) n

private theorem pairsK_spec {e : ℕ} {f g : ℕ → ℕ → ℕ} (n : ℕ) : ∀ {l : List ℕ} {k : List ℕ → Bool},
    pairsK (2 ^ (e + 1)) f g n l k = true → ∃ o : List ℕ, o.length = 2 * n ∧ Digits e o ∧
      (∀ j, j < n → at' o (2 * j) = f (at' l (2 * j)) (at' l (2 * j + 1)) ∧
        at' o (2 * j + 1) = g (at' l (2 * j)) (at' l (2 * j + 1))) ∧ k o = true := by
  induction n with
  | zero => exact fun h => ⟨[], rfl, Digits.nil e, fun j hj => absurd hj (Nat.not_lt_zero j), h⟩
  | succ n ih =>
    intro l k h
    rcases l with _ | ⟨a, _ | ⟨b, l⟩⟩
    · exact absurd h Bool.false_ne_true
    · exact absurd h Bool.false_ne_true
    · change force (f a b) (fun x => force (g a b) fun y => guard (Nat.ble (Nat.succ x) (2 ^ (e + 1))) <|
        guard (Nat.ble (Nat.succ y) (2 ^ (e + 1))) <|
          pairsK (2 ^ (e + 1)) f g n l fun o => k (List.cons x (List.cons y o))) = true at h
      rw [force_eq, force_eq] at h
      obtain ⟨h₁, h⟩ := of_guard h
      obtain ⟨h₂, h⟩ := of_guard h
      obtain ⟨o, hlen, hdig, ho, hk⟩ := ih h
      refine ⟨_, by simp [hlen]; omega,
        (hdig.cons (Nat.le_of_ble_eq_true h₂)).cons (Nat.le_of_ble_eq_true h₁), fun j hj => ?_, hk⟩
      cases j with
      | zero => exact ⟨rfl, rfl⟩
      | succ j =>
        have := ho j (by omega)
        rw [show 2 * (j + 1) = 2 * j + 1 + 1 by ring]
        exact this

/-- The quarter-turn `(a, b) ↦ (-b, a)`. -/
def rotK (p : ℕ) (l : List ℕ) (k : List ℕ → Bool) : Bool :=
  force (Nat.pow 2 (Nat.add p 11)) fun G2 => pairsK G2 (fun _ b => Nat.sub G2 b) (fun a _ => a) 16 l k

/-- The inverse quarter-turn `(a, b) ↦ (b, -a)`. -/
def rotBackK (p : ℕ) (l : List ℕ) (k : List ℕ → Bool) : Bool :=
  force (Nat.pow 2 (Nat.add p 11)) fun G2 => pairsK G2 (fun _ b => b) (fun a _ => Nat.sub G2 a) 16 l k

private theorem dec_reflect {p D : ℕ} (h : D < 2 ^ (p + 10 + 1)) :
    dec p (p + 10) (2 ^ (p + 10 + 1) - D) = -dec p (p + 10) D := by
  unfold dec
  rw [Nat.cast_sub h.le]
  push_cast
  rw [pow_succ 2 (p + 10)]
  ring

private theorem rotK_spec {p : ℕ} {l : List ℕ} (hl : Digits (p + 10) l) {k : List ℕ → Bool} (h : rotK p l k = true) :
    ∃ o, o.length = 32 ∧ Digits (p + 10) o ∧
      (∀ i : Channel, (vec p o : Channel → ℝ) i = rotate90 (vec p l : Channel → ℝ) i) ∧ k o = true := by
  simp only [rotK, force_eq] at h
  obtain ⟨o, hlen, hdig, ho, hk⟩ := pairsK_spec (e := p + 10) 16 h
  refine ⟨o, hlen, hdig, ?_, hk⟩
  rintro ⟨j, b⟩
  obtain ⟨h₁, h₂⟩ := ho j.val j.isLt
  rw [rotate90]
  unfold vec
  rw [idx_channel, idx_channel, idx_channel]
  match b with
  | 0 =>
    rw [ite_eq_left rfl]
    change dec p (p + 10) (at' o (2 * j.val)) = -dec p (p + 10) (at' l (2 * j.val + 1))
    rw [h₁]
    exact dec_reflect (hl _)
  | 1 =>
    rw [ite_eq_right (by norm_num)]
    exact congrArg (dec p (p + 10)) h₂

private theorem rotBackK_spec {p : ℕ} {l : List ℕ} (hl : Digits (p + 10) l) {k : List ℕ → Bool} (h : rotBackK p l k = true) :
    ∃ o, o.length = 32 ∧ Digits (p + 10) o ∧
      (∀ i : Channel, (vec p o : Channel → ℝ) i = -rotate90 (vec p l : Channel → ℝ) i) ∧ k o = true := by
  simp only [rotBackK, force_eq] at h
  obtain ⟨o, hlen, hdig, ho, hk⟩ := pairsK_spec (e := p + 10) 16 h
  refine ⟨o, hlen, hdig, ?_, hk⟩
  rintro ⟨j, b⟩
  obtain ⟨h₁, h₂⟩ := ho j.val j.isLt
  rw [rotate90]
  unfold vec
  rw [idx_channel, idx_channel, idx_channel]
  match b with
  | 0 =>
    rw [ite_eq_left rfl, neg_neg]
    exact congrArg (dec p (p + 10)) h₁
  | 1 =>
    rw [ite_eq_right (by norm_num)]
    change dec p (p + 10) (at' o (2 * j.val + 1)) = -dec p (p + 10) (at' l (2 * j.val))
    rw [h₂]
    exact dec_reflect (hl _)

private theorem nrm_rotate90 (v : Channel → ℝ) : nrm (rotate90 v) = nrm v := by
  unfold nrm
  rw [Fintype.sum_prod_type, Fintype.sum_prod_type]
  congr 1
  refine sum_congr rfl fun j _ => ?_
  simp only [Fin.sum_univ_two, rotate90, ite_true, Fin.isValue]
  norm_num
  ring

private theorem rotate90_sub (u v : Channel → ℝ) (i : Channel) : rotate90 u i - rotate90 v i = rotate90 (fun j => u j - v j) i := by
  unfold rotate90
  split <;> ring

/-- The tied input from the digits of both operands' rows. -/
theorem input_near {p ρ σ : ℕ} {U V : List ℕ} {u v : Channel → ℝ} (hu : Near p ρ U u) (hv : Near p σ V v)
    {k : List ℕ → Bool} (h : rotK p V (fun V' => addK (p + 10) U V' k) = true) :
    ∃ X, Near p (ρ + σ) X (fun i => u i + rotate90 v i) ∧ k X = true := by
  obtain ⟨V', hlen, hdig, hV, h⟩ := rotK_spec hv.digits h
  refine sum_near hu ⟨hlen, hdig, ?_⟩ h
  simp only [hV, rotate90_sub]
  rw [nrm_rotate90]
  exact hv.near

theorem rotBack_near {p ρ : ℕ} {V : List ℕ} {v : Channel → ℝ} (hv : Near p ρ V v) {k : List ℕ → Bool}
    (h : rotBackK p V k = true) : ∃ X, Near p ρ X (fun i => -rotate90 v i) ∧ k X = true := by
  obtain ⟨V', hlen, hdig, hV, hk⟩ := rotBackK_spec hv.digits h
  refine ⟨V', ⟨hlen, hdig, ?_⟩, hk⟩
  have e : (fun i => -rotate90 v i - (vec p V' : Channel → ℝ) i) = fun i =>
      -rotate90 (fun j => v j - (vec p V : Channel → ℝ) j) i := by
    funext i
    rw [hV, ← rotate90_sub]
    ring
  rw [e, nrm_neg, nrm_rotate90]
  exact hv.near

end

end Transformer.Rotate90.CapriNano
