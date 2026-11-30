module

public import Transformer.Rotate90.CapriNano.Exp
public import Transformer.Rotate90.CapriNano.Near
public import Transformer.Rotate90.CapriNano.Softmax

/-!
# Softmax on the grid

The logits are moved up by 64, so that the exponentials' arguments are
nonnegative. Each probability is within two grid units of the exact
softmax of the logits' digits.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNano

open Transformer.Rotate90.CapriMini Finset

noncomputable section

/-- The exponentials of the logits moved up by 64. -/
def expsK (p W one N h c lim : ℕ) (zs : List ℕ) : (List ℕ → Bool) → Bool :=
  List.rec (motive := fun _ => (List ℕ → Bool) → Bool) (fun k => k [])
    (fun z _ ih k => guard (Nat.ble c z) <| force (Nat.sub z c) fun X => guard (Nat.ble X lim) <|
      force (expN p W one N h X) fun E => ih fun l => k (List.cons E l)) zs

theorem expsK_spec {p W one N h c lim : ℕ} (zs : List ℕ) : ∀ {k : List ℕ → Bool},
    expsK p W one N h c lim zs k = true → ∃ es : List ℕ, es.length = zs.length ∧
      (∀ i, i < zs.length → c ≤ at' zs i ∧ at' zs i - c ≤ lim ∧ at' es i = expN p W one N h (at' zs i - c)) ∧
      k es = true := by
  induction zs with
  | nil => exact fun h => ⟨[], rfl, fun i hi => absurd hi (Nat.not_lt_zero i), h⟩
  | cons z zs ih =>
    intro k h'
    obtain ⟨h₁, h'⟩ := of_guard h'
    rw [force_eq] at h'
    obtain ⟨h₂, h'⟩ := of_guard h'
    rw [force_eq] at h'
    obtain ⟨es, hlen, hes, hk⟩ := ih h'
    refine ⟨_, by simp [hlen], fun i hi => ?_, hk⟩
    cases i with
    | zero => exact ⟨Nat.le_of_ble_eq_true h₁, Nat.le_of_ble_eq_true h₂, rfl⟩
    | succ i => exact hes i (by simpa using hi)

/-- The digits of the cotangent: the probabilities, less one at the answer `t`. -/
def softK (p G S t : ℕ) (es : List ℕ) : ℕ → (List ℕ → Bool) → Bool :=
  List.rec (motive := fun _ => ℕ → (List ℕ → Bool) → Bool) (fun _ k => k [])
    (fun E _ ih q k =>
      force (Nat.sub (Nat.add G (Nat.div (Nat.shiftLeft E p) S)) (pick (Nat.beq q t) (Nat.pow 2 p) 0)) fun r =>
      ih (Nat.succ q) fun l => k (List.cons r l)) es

theorem softK_spec {p G S t : ℕ} (es : List ℕ) : ∀ {q : ℕ} {k : List ℕ → Bool}, softK p G S t es q k = true →
    ∃ d : List ℕ, d.length = es.length ∧ (∀ i, i < es.length →
      at' d i = G + at' es i * 2 ^ p / S - (if q + i = t then 2 ^ p else 0)) ∧ k d = true := by
  induction es with
  | nil => exact fun h => ⟨[], rfl, fun i hi => absurd hi (Nat.not_lt_zero i), h⟩
  | cons E es ih =>
    intro q k h
    change force (Nat.sub (Nat.add G (Nat.div (Nat.shiftLeft E p) S)) (pick (Nat.beq q t) (Nat.pow 2 p) 0)) (fun r =>
      softK p G S t es (Nat.succ q) fun l => k (List.cons r l)) = true at h
    rw [force_eq] at h
    obtain ⟨d, hlen, hd, hk⟩ := ih h
    refine ⟨_, by simp [hlen], fun i hi => ?_, hk⟩
    cases i with
    | zero =>
      change G + (E <<< p) / S - pick (Nat.beq q t) (2 ^ p) 0 = G + E * 2 ^ p / S - _
      have hb : Nat.beq q t = true ↔ q = t := ⟨Nat.eq_of_beq_eq_true, fun h => h ▸ Nat.beq_refl q⟩
      rw [Nat.shiftLeft_eq, pick_eq, Nat.add_zero]
      simp only [hb]
    | succ i =>
      have := hd i (by simpa using hi)
      rw [show q + (i + 1) = q + 1 + i by omega]
      exact this

/-- The expected sizes of the exponentials give the probabilities to two grid units. -/
theorem soft_bounds {u e E s S : ℝ} {D : ℝ} (hu0 : 0 < u) (hu : u ≤ 1) (hs : 0 < s) (he : 0 ≤ e) (hes : e ≤ s)
    (hE : E ≤ e) (hE' : e * (1 - u / 32) ≤ E) (hS : S ≤ s) (hS' : s * (1 - u / 32) ≤ S)
    (hD : D ≤ E / S) (hD' : E / S ≤ D + u) : |e / s - D| ≤ 2 * u := by
  have hpos : 0 < 1 - u / 32 := by linarith
  have hSpos : 0 < S := lt_of_lt_of_le (by positivity) hS'
  have hP : e / s ≤ 1 := div_le_one_of_le₀ hes hs.le
  have hP0 : 0 ≤ e / s := by positivity
  have up : E / S ≤ e / s + u / 16 := by
    have h1 : E / S ≤ e / (s * (1 - u / 32)) := div_le_div₀ he hE (by positivity) hS'
    have h2 : e / (s * (1 - u / 32)) = e / s * (1 / (1 - u / 32)) := by field_simp
    have h3 : 1 / (1 - u / 32) ≤ 1 + u / 16 := by
      rw [div_le_iff₀ hpos]
      nlinarith
    rw [h2] at h1
    nlinarith
  have lo : e / s - u / 32 ≤ E / S := by
    have h1 : e * (1 - u / 32) / s ≤ E / S := div_le_div₀ ((by positivity : (0 : ℝ) ≤ e * (1 - u / 32)).trans hE') hE' hSpos hS
    have h2 : e * (1 - u / 32) / s = e / s * (1 - u / 32) := by ring
    rw [h2] at h1
    nlinarith
  rw [abs_le]
  constructor <;> linarith

end

end Transformer.Rotate90.CapriNano
