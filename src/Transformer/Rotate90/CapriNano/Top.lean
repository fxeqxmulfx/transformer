module

public import Transformer.Rotate90.CapriNano.BlockBack
public import Transformer.Rotate90.CapriNano.Logits
public import Transformer.Rotate90.CapriNano.Stack

/-!
# The top of a row: readout, softmax and their adjoint
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNano

open Transformer.Rotate90.CapriMini Paired Finset Landscape.Neural

noncomputable section

/-- The cotangent at the last state, with what the gradient of the table needs. -/
def topK (p N s : ℕ) (T : Table) (t ρ : ℕ) (x : List ℕ) (ku : Top → ℕ → List ℕ → Bool) : Bool :=
  logitsK p T ρ x fun I j ρh H Z ζ => cotK p N s ζ t Z fun D =>
  force (Nat.pow 2 (Nat.add p 10)) fun G => sizesK G (Nat.sub p 32) D fun a => force (sumL a) fun A1 =>
  linK p (Nat.add p 10) (Nat.add (Nat.mul 2 p) 32) D (Table.rows T) (Table.rowSums T) fun u =>
  force (Nat.add (Nat.shiftRight (Nat.mul 129 ζ) 6) 1) fun κ =>
  force (Nat.add (Nat.add (mulUp (Nat.add (mulUp κ A1) 291) (Table.size T)) (mulUp (Table.radius T) A1)) 6) fun ρu =>
  nrmUpK p u fun U => backK p I j ρh H ρu U u fun ρv v =>
  force (Nat.add (Nat.add ρh (Nat.shiftRight (Nat.mul 1449 κ) 8)) 1) fun κh => ku (Top.mk H D a κh) ρv v

/-- What the top keeps for the table's gradient. -/
structure TopNear (p : ℕ) (T : Top) (h : Channel → ℝ) (d : Token → ℝ) : Prop where
  hidden : T.hidden.length = 32 ∧ Digits (p + 10) T.hidden
  cotangent : T.cotangent.length = 97 ∧ Digits (p + 10) T.cotangent
  sizes : T.sizes.length = 97
  near : ∀ q : Token, nrm (fun i => h i * d q - vec p T.hidden i * (vec p T.cotangent : Token → ℝ) q) ≤
    (mulUp T.scale (at' T.sizes q.val) + 17 : ℕ) * ulp p

private theorem sum_fx (a : List ℕ) (h : a.length = 97) : ∑ q : Token, fx (at' a q.val) = fx (sumL a) := by
  unfold fx
  rw [← sum_div, sumL_eq, h, Nat.cast_sum]
  congr 1

private theorem nrm_sum_le {ι κ : Type*} [Fintype ι] [Fintype κ] (f : κ → ι → ℝ) :
    nrm (fun i => ∑ k, f k i) ≤ ∑ k, nrm (f k) := by
  classical
  induction (univ : Finset κ) using Finset.induction_on with
  | empty =>
    simp only [sum_empty]
    simp [nrm]
  | insert k s hk ih =>
    simp only [sum_insert hk]
    exact (nrm_add_le _ _).trans (add_le_add_right ih _)

/-- The pulled back cotangent. -/
private theorem readout_near {p κ : ℕ} {T : Table} {E : Token → Channel → ℝ} {A : List (List ℕ)} {D a : List ℕ}
    {d : Token → ℝ} (hT : TableNear p T E A) (hD : D.length = 97) (hdig : Digits (p + 10) D) (ha : a.length = 97)
    (hsize : ∀ q : Token, |(vec p D : Token → ℝ) q| ≤ fx (at' a q.val))
    (hd : ∀ q : Token, |d q - vec p D q| ≤ (κ * fx (at' a q.val) + 3) * ulp p) {k : List ℕ → Bool}
    (h : linK p (p + 10) (2 * p + 32) D T.rows T.rowSums k = true) :
    ∃ u, Near p (mulUp (mulUp κ (sumL a) + 291) T.size + mulUp T.radius (sumL a) + 6) u (readoutAdjoint E d) ∧
      k u = true := by
  obtain ⟨u, hl, hud, hu, hk⟩ := linK_matv (κ := Token) (ι := Channel) hT.mat hT.packed hD hdig (by norm_num) h
  refine ⟨u, ⟨hl, hud, ?_⟩, hk⟩
  have hu0 := ulp_pos p
  have hs := fx_nonneg T.size
  have e : (fun i => readoutAdjoint E d i - dense (tab p A) (vec p D : Token → ℝ) i) = fun i =>
      (∑ q, (d q - vec p D q) * E q i) + ∑ q, (vec p D : Token → ℝ) q * (E q i - tab p A q i) := by
    funext i
    rw [readoutAdjoint, denseAdjoint, dense, ← sum_sub_distrib, ← sum_add_distrib]
    exact sum_congr rfl fun q _ => by ring
  have hκ : (0 : ℝ) ≤ κ := Nat.cast_nonneg κ
  have t₁ : nrm (fun i => ∑ q, (d q - (vec p D : Token → ℝ) q) * E q i) ≤
      (κ * fx (sumL a) + 291) * ulp p * fx T.size := by
    refine (nrm_sum_le _).trans ?_
    have hq (q : Token) : nrm (fun i => (d q - (vec p D : Token → ℝ) q) * E q i) ≤
        (κ * fx (at' a q.val) + 3) * ulp p * fx T.size := by
      rw [nrm_mul]
      exact mul_le_mul (hd q) (hT.size q) (nrm_nonneg _) (by have := fx_nonneg (at' a q.val); positivity)
    refine (sum_le_sum fun q _ => hq q).trans_eq ?_
    rw [← sum_mul, ← sum_mul, sum_add_distrib, ← mul_sum, sum_fx a ha]
    simp only [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
    norm_num
  have t₂ : nrm (fun i => ∑ q, (vec p D : Token → ℝ) q * (E q i - tab p A q i)) ≤ fx (sumL a) * (T.radius * ulp p) := by
    refine (nrm_sum_le _).trans ?_
    rw [← sum_fx a ha, sum_mul]
    refine sum_le_sum fun q _ => ?_
    rw [nrm_mul]
    exact mul_le_mul (hsize q) (hT.near q) (nrm_nonneg _) (fx_nonneg _)
  have t₃ : nrm (fun i => dense (tab p A) (vec p D : Token → ℝ) i - (vec p u : Channel → ℝ) i) ≤ 6 * ulp p :=
    nrm_le_six hu0.le hu
  have t := nrm_sub_le (readoutAdjoint E d) (dense (tab p A) (vec p D : Token → ℝ)) (vec p u : Channel → ℝ)
  rw [e] at t
  have t' := nrm_add_le (fun i => ∑ q, (d q - (vec p D : Token → ℝ) q) * E q i)
    fun i => ∑ q, (vec p D : Token → ℝ) q * (E q i - tab p A q i)
  have m₁ := mul_fx_le_mulUp κ (sumL a)
  have m₂ := mul_fx_le_mulUp (mulUp κ (sumL a) + 291) T.size
  have m₃ := mul_fx_le_mulUp T.radius (sumL a)
  generalize mulUp T.radius (sumL a) = c at m₃ ⊢
  generalize mulUp κ (sumL a) = b at m₁ m₂ ⊢
  generalize mulUp (b + 291) T.size = f at m₂ ⊢
  push_cast at m₂ ⊢
  have m₄ : (κ * fx (sumL a) + 291) * fx T.size ≤ f := by
    have := mul_le_mul_of_nonneg_right (add_le_add_left m₁ 291) hs
    linarith
  have m₅ := mul_le_mul_of_nonneg_right m₄ hu0.le
  have m₆ := mul_le_mul_of_nonneg_right m₃ hu0.le
  linarith

/-- The cotangent at a last state `x`, as a function of that state. -/
def finish (E : Token → Channel → ℝ) (t : Token) (x : Channel → ℝ) : Channel → ℝ :=
  rmsTangent x (readoutAdjoint E (cotangent (tiedReadout E (rmsNorm epsilon x)) t))

theorem topK_spec {p N s ρ : ℕ} {T : Table} {E : Token → Channel → ℝ} {A : List (List ℕ)} {X : List ℕ} {t : Token}
    {x : Channel → ℝ} (hp : 32 ≤ p) (hs : 1 ≤ s)
    (hN : 2 ^ (p + (s + 7) + 8) ≤ (N + 1).factorial * 2 ^ (s * (N + 1))) (hT : TableNear p T E A) (hx : Near p ρ X x)
    {ku : Top → ℕ → List ℕ → Bool} (h : topK p N s T t.val ρ X ku = true) :
    ∃ R ρu u, TopNear p R (rmsNorm epsilon x) (cotangent (tiedReadout E (rmsNorm epsilon x)) t) ∧
      Near p ρu u (finish E t x) ∧ ku R ρu u = true := by
  simp only [topK, force_eq] at h
  obtain ⟨I, j, ρh, H, Z, ζ, hS, hZ, hz, h⟩ := logitsK_spec hT hx h
  obtain ⟨D, hD, hdig, hd, h⟩ := cotK_spec hs hN hZ hz h
  obtain ⟨a, ha, hav, h⟩ := sizesK_spec D h
  rw [hD] at ha hav
  have hsize (q : Token) : |(vec p D : Token → ℝ) q| ≤ fx (at' a q.val) :=
    abs_dec_le_fx hp (hav q.val q.isLt)
  set d := cotangent (tiedReadout E (rmsNorm epsilon x)) t
  set κ := Nat.add (Nat.shiftRight (Nat.mul 129 ζ) 6) 1 with hκ
  have hκζ : (129 / 64 * ζ : ℝ) ≤ κ := by
    have := shift_mul_bound (c := 129) (R := ζ) (s := 6)
    rw [hκ]
    change _ ≤ ((Nat.shiftRight (Nat.mul 129 ζ) 6 + 1 : ℕ) : ℝ)
    push_cast at this ⊢
    norm_num at this ⊢
    exact this
  clear_value κ
  have hu := ulp_pos p
  have hd' (q : Token) : |d q - (vec p D : Token → ℝ) q| ≤ (κ * fx (at' a q.val) + 3) * ulp p := by
    refine (hd q).trans (mul_le_mul_of_nonneg_right (add_le_add_left ?_ 3) hu.le)
    exact mul_le_mul hκζ (hsize q) (abs_nonneg _) (Nat.cast_nonneg _)
  obtain ⟨u, hun, h⟩ := readout_near hT hD hdig ha hsize hd' h
  obtain ⟨U, hU, h⟩ := nrmUpK_spec (ι := Channel) hp hun.length h
  obtain ⟨ρv, v, hv, hk⟩ := backK_spec hS hun hU h
  refine ⟨_, ρv, v, ⟨⟨hS.near.length, hS.near.digits⟩, ⟨hD, hdig⟩, ha, fun q => ?_⟩, hv, hk⟩
  have : Nonempty Channel := ⟨(0, 0)⟩
  have hh : nrm (rmsNorm epsilon x) ≤ 1449 / 256 := (nrm_rmsNorm_le epsilon_pos x).trans sqrt_card_le
  have e : (fun i => rmsNorm epsilon x i * d q - vec p H i * (vec p D : Token → ℝ) q) = fun i =>
      (d q - (vec p D : Token → ℝ) q) * rmsNorm epsilon x i +
        (vec p D : Token → ℝ) q * (rmsNorm epsilon x i - vec p H i) := by
    funext i
    ring
  change nrm (fun i => rmsNorm epsilon x i * d q - vec p H i * (vec p D : Token → ℝ) q) ≤
    ((mulUp (ρh + Nat.shiftRight (Nat.mul 1449 κ) 8 + 1) (at' a q.val) + 17 : ℕ) : ℝ) * ulp p
  rw [e]
  refine (nrm_add_le _ _).trans ?_
  rw [nrm_mul, nrm_mul]
  have hf := fx_nonneg (at' a q.val)
  have h₁ := mul_le_mul (hd' q) hh (nrm_nonneg _) (by positivity)
  have h₂ := mul_le_mul (hsize q) hS.near.near (nrm_nonneg _) hf
  have h₃ := shift_mul_bound (c := 1449) (R := κ) (s := 8)
  have h₄ := mul_fx_le_mulUp (ρh + Nat.shiftRight (Nat.mul 1449 κ) 8 + 1) (at' a q.val)
  generalize (Nat.shiftRight (Nat.mul 1449 κ) 8 : ℕ) = b at h₃ h₄ ⊢
  generalize mulUp (ρh + b + 1) (at' a q.val) = c at h₄ ⊢
  push_cast at h₃ h₄ ⊢
  have h₅ : (1449 / 256 * κ + ρh) * fx (at' a q.val) ≤ c := by
    refine le_trans (mul_le_mul_of_nonneg_right ?_ hf) h₄
    norm_num at h₃
    linarith
  have h₆ : (1449 / 256 * κ * fx (at' a q.val) + ρh * fx (at' a q.val)) * ulp p ≤ c * ulp p := by
    refine mul_le_mul_of_nonneg_right ?_ hu.le
    linarith
  linarith

end

end Transformer.Rotate90.CapriNano
