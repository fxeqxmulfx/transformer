module

public import Transformer.Rotate90.CapriNano.Data

/-!
# Soundness of the operator norm certificates

A matrix rounded to 16 fractional bits has a bounded Gram matrix, and the
rounding and the radius are added.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNano

open Transformer.Rotate90.CapriMini Paired Finset Landscape.Neural

noncomputable section

private theorem coarseK_spec {s c : ℕ} (r : List ℕ) : ∀ {k : List ℕ → Bool}, coarseK s c r k = true →
    ∃ o : List ℕ, o.length = r.length ∧ (∀ i, i < r.length → at' o i = at' r i / 2 ^ s + c) ∧ k o = true := by
  induction r with
  | nil => exact fun h => ⟨[], rfl, fun i hi => absurd hi (Nat.not_lt_zero i), h⟩
  | cons d r ih =>
    intro k h
    change force (Nat.add (Nat.shiftRight d s) c) (fun x => coarseK s c r fun l => k (List.cons x l)) = true at h
    rw [force_eq] at h
    obtain ⟨o, hl, ho, hk⟩ := ih h
    refine ⟨_ :: o, congrArg Nat.succ hl, fun i hi => ?_, hk⟩
    cases i with
    | zero => exact congrArg (· + c) (Nat.shiftRight_eq_div_pow d s)
    | succ i => exact ho i (by simpa using hi)

private theorem coarseRowsK_spec {s c n : ℕ} (A : List (List ℕ)) (hA : ∀ r ∈ A, r.length = n) : ∀ {k : List (List ℕ) → Bool},
    coarseRowsK s c A k = true → ∃ B, B.length = A.length ∧
      (∀ i, i < A.length → ∀ j, j < n → at' (row B i) j = at' (row A i) j / 2 ^ s + c) ∧ k B = true := by
  induction A with
  | nil => exact fun h => ⟨[], rfl, fun i hi => absurd hi (Nat.not_lt_zero i), h⟩
  | cons r A ih =>
    intro k h
    obtain ⟨o, -, ho, h⟩ := coarseK_spec r h
    obtain ⟨B, hl, hB, hk⟩ := ih (fun r hm => hA r (List.mem_cons_of_mem _ hm)) h
    refine ⟨o :: B, congrArg Nat.succ hl, fun i hi j hj => ?_, hk⟩
    cases i with
    | zero => exact ho j (by rw [hA r List.mem_cons_self]; exact hj)
    | succ i => exact hB i (by simpa using hi) j hj

variable {ι : Type*} [Fintype ι]

theorem OpBound.mono {A : ι → ι → ℝ} {c c' : ℝ} (h : OpBound A c) (hc : c ≤ c') : OpBound A c' :=
  ⟨h.nonneg.trans hc, fun v => (h.left v).trans (mul_le_mul_of_nonneg_right hc (nrm_nonneg _)),
    fun u => (h.right u).trans (mul_le_mul_of_nonneg_right hc (nrm_nonneg _))⟩

private theorem OpBound.smul {A : ι → ι → ℝ} {c t : ℝ} (h : OpBound A c) (ht : 0 ≤ t) : OpBound (fun i j => t * A i j) (t * c) := by
  refine OpBound.of_right (mul_nonneg ht h.nonneg) fun u => ?_
  have e : (fun i => ∑ j, t * A i j * u j) = fun i => t * ∑ j, A i j * u j := by
    funext i
    rw [mul_sum]
    exact sum_congr rfl fun j _ => by ring
  rw [e, nrm_mul, abs_of_nonneg ht, mul_assoc]
  exact mul_le_mul_of_nonneg_left (h.right u) ht

private theorem coarse_dec {p D : ℕ} (hp : 32 ≤ p) :
    |dec p (p + 10) D - 1 / 2 ^ 16 * dec 0 100 (D / 2 ^ (p - 16) + (2 ^ 100 - 2 ^ 26))| ≤ 1 / 2 ^ 16 := by
  have h₁ : ((D / 2 ^ (p - 16) : ℕ) : ℝ) * 2 ^ (p - 16) ≤ D := by exact_mod_cast Nat.div_mul_le_self D (2 ^ (p - 16))
  have h₂ : (D : ℝ) ≤ 2 ^ (p - 16) * ((D / 2 ^ (p - 16) : ℕ) + 1) := by
    exact_mod_cast (Nat.lt_mul_div_succ D (show 0 < 2 ^ (p - 16) by positivity)).le
  have hd : dec 0 100 (D / 2 ^ (p - 16) + (2 ^ 100 - 2 ^ 26)) = ((D / 2 ^ (p - 16) : ℕ) : ℝ) - 2 ^ 26 := by
    unfold dec
    rw [Nat.cast_add, Nat.cast_sub (by norm_num)]
    push_cast
    ring
  have hpp : (2 : ℝ) ^ p = 2 ^ (p - 16) * 2 ^ 16 := by
    rw [← pow_add]
    congr 1
    omega
  have hv : dec p (p + 10) D = 1 / 2 ^ 16 * (D / 2 ^ (p - 16)) - 2 ^ 10 := by
    unfold dec
    rw [pow_add, hpp]
    field_simp
  rw [hd, hv]
  generalize ((D / 2 ^ (p - 16) : ℕ) : ℝ) = z at h₁ h₂ ⊢
  have hT : (0 : ℝ) < 2 ^ (p - 16) := by positivity
  have h₃ : z ≤ D / 2 ^ (p - 16) := by rwa [le_div_iff₀ hT]
  have h₄ : (D : ℝ) / 2 ^ (p - 16) ≤ z + 1 := by rwa [div_le_iff₀ hT, mul_comm]
  rw [abs_le]
  constructor <;> linarith

theorem opOkK_spec {p : ℕ} (hp : 32 ≤ p) {l : LayerData} {w : Channel → Channel → ℝ} (hm : IsMat p 32 32 l.mat)
    (hw : frob (fun i j => w i j - (matv p l.mat i j : ℝ)) ≤ l.radius * ulp p) (h : opOkK p l = true) :
    OpBound w (fx l.op) ∧ OpBound (matv p l.mat : Channel → Channel → ℝ) (fx l.op) := by
  simp only [opOkK, force_eq] at h
  obtain ⟨h₁, h⟩ := of_guard h
  obtain ⟨h₂, h⟩ := of_guard h
  obtain ⟨h₃, h⟩ := of_guard h
  obtain ⟨B, hB, hBv, h⟩ := coarseRowsK_spec l.mat hm.width h
  have hg := gramK_spec (ι := Channel) (hB.trans hm.length) h
  set c := Nat.sub (Nat.shiftRight l.op 16) 33
  have hc : (c : ℝ) + 33 ≤ l.op / 2 ^ 16 := by
    have h1 : c + 33 = l.op / 2 ^ 16 := by
      have := Nat.le_of_ble_eq_true h₁
      rw [← Nat.shiftRight_eq_div_pow]
      exact Nat.sub_add_cancel this
    have h2 : ((c + 33 : ℕ) : ℝ) * 2 ^ 16 ≤ l.op := by
      rw [h1]
      exact_mod_cast Nat.div_mul_le_self l.op (2 ^ 16)
    rw [le_div_iff₀ (by positivity)]
    push_cast at h2
    exact h2
  have hfx : fx l.op = l.op / 2 ^ 16 * (1 / 2 ^ 16) := by
    rw [fx]
    norm_num
    ring
  have hA : frob (fun i j : Channel => (matv p l.mat i j : ℝ) - 1 / 2 ^ 16 * (intv B i j : ℝ)) ≤ 32 * (1 / 2 ^ 16) := by
    refine frob_le_of_abs_le (ι := Channel) (by positivity) fun i j => ?_
    have e : at' (row B (idx i)) (idx j) = at' (row l.mat (idx i)) (idx j) / 2 ^ (p - 16) + (2 ^ 100 - 2 ^ 26) :=
      hBv (idx i) (by rw [hm.length]; exact idx_lt i) (idx j) (idx_lt j)
    rw [intv, e]
    exact coarse_dec hp
  have hgrid := (hg.smul (t := 1 / 2 ^ 16) (by positivity)).add_frob hA
  have hR : l.radius * ulp p ≤ 1 / 2 ^ 16 := by
    have h1 := Nat.le_of_ble_eq_true h₂
    change l.radius <<< 16 ≤ 2 ^ p at h1
    rw [Nat.shiftLeft_eq] at h1
    have h2 : (l.radius : ℝ) * 2 ^ 16 ≤ 2 ^ p := by exact_mod_cast h1
    rw [ulp, mul_one_div, div_le_div_iff₀ (by positivity) (by positivity)]
    linarith
  have hreal := hgrid.add_frob hw
  have hsum : 1 / 2 ^ 16 * (c : ℝ) + 32 * (1 / 2 ^ 16) + 1 / 2 ^ 16 ≤ fx l.op := by
    rw [hfx]
    have := mul_le_mul_of_nonneg_right hc (by positivity : (0 : ℝ) ≤ 1 / 2 ^ 16)
    linarith
  have hpos : (0 : ℝ) ≤ 1 / 2 ^ 16 := by positivity
  exact ⟨hreal.mono (by linarith), hgrid.mono (by linarith)⟩

theorem opsOkK_spec {p : ℕ} (ls : List LayerData) (h : opsOkK p ls = true) : ∀ l ∈ ls, opOkK p l = true := by
  induction ls with
  | nil => exact fun l hl => absurd hl List.not_mem_nil
  | cons a ls ih =>
    obtain ⟨h₁, h⟩ := of_guard h
    intro l hl
    rcases List.mem_cons.1 hl with rfl | hl
    · exact h₁
    · exact ih h l hl

end

end Transformer.Rotate90.CapriNano
