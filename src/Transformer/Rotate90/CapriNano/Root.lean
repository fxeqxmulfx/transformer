module

public import Transformer.Rotate90.CapriNano.Near

/-!
# Integer square roots and Euclidean norms of digit vectors

The root is found by Newton's iteration and then checked by squaring, so
the iteration itself needs no proof.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNano

open Transformer.Rotate90.CapriMini Finset

noncomputable section

/-- Newton's iteration for the root of `q`. -/
def newton (q fuel : ℕ) : ℕ → (ℕ → Bool) → Bool :=
  Nat.rec (motive := fun _ => ℕ → (ℕ → Bool) → Bool) (fun x k => k x)
    (fun _ ih x k => force (Nat.shiftRight (Nat.add x (Nat.div q x)) 1) fun x => ih x k) fuel

private theorem newton_spec {q fuel : ℕ} {k : ℕ → Bool} : ∀ {x : ℕ}, newton q fuel x k = true → ∃ r, k r = true := by
  induction fuel with
  | zero => exact fun h => ⟨_, h⟩
  | succ fuel ih => exact fun h => ih h

/-- The integer part of `√q`, searched from `x`. -/
def rootK (x q : ℕ) (k : ℕ → Bool) : Bool :=
  newton q 24 x fun r => guard (Nat.ble (Nat.mul r r) q) <|
    guard (Nat.ble (Nat.succ q) (Nat.mul (Nat.succ r) (Nat.succ r))) <| k r

theorem rootK_spec {x q : ℕ} {k : ℕ → Bool} (h : rootK x q k = true) :
    ∃ r, r * r ≤ q ∧ q < (r + 1) * (r + 1) ∧ k r = true := by
  obtain ⟨r, h⟩ := newton_spec h
  obtain ⟨h₁, h⟩ := of_guard h
  obtain ⟨h₂, h⟩ := of_guard h
  exact ⟨r, Nat.le_of_ble_eq_true h₁, Nat.le_of_ble_eq_true h₂, h⟩

/-- A number at least `√q`, searched from `x`. -/
def rootUpK (x q : ℕ) (k : ℕ → Bool) : Bool :=
  newton q 40 x fun r => force (Nat.succ r) fun r => guard (Nat.ble q (Nat.mul r r)) <| k r

private theorem rootUpK_spec {x q : ℕ} {k : ℕ → Bool} (h : rootUpK x q k = true) : ∃ r, q ≤ r * r ∧ k r = true := by
  obtain ⟨r, h⟩ := newton_spec h
  obtain ⟨h₁, h⟩ := of_guard h
  exact ⟨_, Nat.le_of_ble_eq_true h₁, h⟩

/-- The sum of the squared values, in units of `2 ^ (-2 p)`. -/
def sumSq (e : ℕ) (D : List ℕ) : ℕ :=
  Nat.sub (Nat.add (dotP D D) (Nat.mul (lenL D) (Nat.pow 2 (Nat.add e e)))) (Nat.shiftLeft (sumL D) (Nat.succ e))

theorem sumSq_real (e : ℕ) (D : List ℕ) :
    (sumSq e D : ℝ) = ∑ k ∈ range D.length, ((at' D k : ℝ) - 2 ^ e) ^ 2 := by
  have key : (∑ k ∈ range D.length, ((at' D k : ℝ) - 2 ^ e) ^ 2) + ((sumL D : ℕ) : ℝ) * 2 ^ (e + 1) =
      ((dotP D D + D.length * 2 ^ (e + e) : ℕ) : ℝ) := by
    rw [dotP_eq D D rfl, sumL_eq]
    push_cast
    rw [sum_mul, ← sum_add_distrib, ← nsmul_eq_mul, ← card_range D.length, ← sum_const, card_range,
      ← sum_add_distrib]
    refine sum_congr rfl fun k _ => ?_
    rw [pow_succ, pow_add]
    ring
  have hle : sumL D * 2 ^ (e + 1) ≤ dotP D D + D.length * 2 ^ (e + e) := by
    have h0 : (0 : ℝ) ≤ ∑ k ∈ range D.length, ((at' D k : ℝ) - 2 ^ e) ^ 2 := sum_nonneg fun _ _ => sq_nonneg _
    have : ((sumL D * 2 ^ (e + 1) : ℕ) : ℝ) ≤ ((dotP D D + D.length * 2 ^ (e + e) : ℕ) : ℝ) := by
      rw [← key]
      push_cast
      linarith
    exact_mod_cast this
  have e1 : sumSq e D = dotP D D + D.length * 2 ^ (e + e) - sumL D * 2 ^ (e + 1) := by
    change dotP D D + lenL D * 2 ^ (e + e) - sumL D <<< (e + 1) = _
    rw [lenL_eq, Nat.shiftLeft_eq]
  rw [e1, Nat.cast_sub hle, ← key]
  push_cast
  ring

variable {ι : Type*} [Fintype ι] {n : ℕ} [Enum ι n]

theorem sumSq_vec {p : ℕ} {D : List ℕ} (hD : D.length = n) :
    (sumSq (p + 10) D : ℝ) = (∑ i : ι, vec p D i ^ 2) * 2 ^ (2 * p) := by
  rw [sumSq_real, hD, ← sum_idx (ι := ι), sum_mul]
  refine sum_congr rfl fun i _ => ?_
  rw [vec, dec, div_pow, ← pow_mul, mul_comm p 2, div_mul_cancel₀ _ (by positivity)]

/-- An upper bound of the Euclidean norm, with 32 fractional bits. -/
def nrmUpK (p : ℕ) (D : List ℕ) (k : ℕ → Bool) : Bool :=
  force (Nat.add p 10) fun e => force (sumSq e D) fun s =>
  force (Nat.succ (Nat.shiftRight s (Nat.sub (Nat.add p p) 64))) fun q => rootUpK 4294967296 q k

theorem nrmUpK_spec {p : ℕ} (hp : 32 ≤ p) {D : List ℕ} (hD : D.length = n) {k : ℕ → Bool}
    (h : nrmUpK p D k = true) : ∃ U, nrm (vec p D : ι → ℝ) ≤ fx U ∧ k U = true := by
  simp only [nrmUpK, force_eq] at h
  obtain ⟨U, hU, hk⟩ := rootUpK_spec h
  refine ⟨U, ?_, hk⟩
  change sumSq (p + 10) D >>> (p + p - 64) + 1 ≤ U * U at hU
  rw [Nat.shiftRight_eq_div_pow] at hU
  have hlt := Nat.lt_mul_div_succ (sumSq (p + 10) D) (show 0 < 2 ^ (p + p - 64) by positivity)
  have hle : sumSq (p + 10) D ≤ 2 ^ (p + p - 64) * (U * U) := hlt.le.trans (Nat.mul_le_mul_left _ hU)
  have hr : (sumSq (p + 10) D : ℝ) ≤ 2 ^ (p + p - 64) * (U * U) := by exact_mod_cast hle
  rw [sumSq_vec (ι := ι) hD] at hr
  refine Real.sqrt_le_iff.2 ⟨fx_nonneg U, ?_⟩
  have e2 : (2 : ℝ) ^ (2 * p) = 2 ^ (p + p - 64) * 2 ^ 64 := by
    rw [← pow_add]
    congr 1
    omega
  rw [e2, mul_left_comm, mul_le_mul_iff_right₀ (by positivity)] at hr
  rw [fx, div_pow, le_div_iff₀ (by positivity), ← pow_mul, show 32 * 2 = 64 from rfl, pow_two]
  exact hr

end

end Transformer.Rotate90.CapriNano
