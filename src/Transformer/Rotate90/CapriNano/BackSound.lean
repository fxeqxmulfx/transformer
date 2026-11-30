module

public import Transformer.Rotate90.CapriNano.Back

/-!
# Soundness of RMSNorm's adjoint, ReLU and its gate on the grid
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNano

open Transformer.Rotate90.CapriMini Paired Finset Landscape.Neural

variable {ι : Type*} [Fintype ι] [Enum ι 32]

private theorem backRadius_le {p j ρ ρn U : ℕ} :
    fx j * (ρ * ulp p + 17 / 32 * (ρn * ulp p) * fx U) + 12 * ulp p ≤
      (Nat.add (mulUp (Nat.add ρ (mulUp (Nat.shiftRight (Nat.mul 17 ρn) 5) U + U)) j) 13 : ℕ) * ulp p := by
  have hu := ulp_pos p
  have hJ := fx_nonneg j
  have hU := fx_nonneg U
  set a := Nat.shiftRight (Nat.mul 17 ρn) 5
  have ha : (17 / 32 * ρn : ℝ) ≤ a + 1 := by
    have h := Nat.lt_mul_div_succ (17 * ρn) (show 0 < 2 ^ 5 by norm_num)
    have e : a = 17 * ρn / 2 ^ 5 := Nat.shiftRight_eq_div_pow (17 * ρn) 5
    rw [← e] at h
    have h' : ((17 * ρn : ℕ) : ℝ) ≤ ((2 ^ 5 * (a + 1) : ℕ) : ℝ) := by exact_mod_cast h.le
    push_cast at h'
    linarith
  have hUle : fx U ≤ U := div_le_self (Nat.cast_nonneg _) (by norm_num)
  have h₁ := mul_fx_le_mulUp a U
  have h₂ := mul_fx_le_mulUp (ρ + (mulUp a U + U)) j
  clear_value a
  generalize mulUp a U = b at h₁ h₂ ⊢
  change _ ≤ ((mulUp (ρ + (b + U)) j + 13 : ℕ) : ℝ) * ulp p
  generalize mulUp (ρ + (b + U)) j = c at h₂ ⊢
  push_cast at h₂ ⊢
  have h₃ : 17 / 32 * ρn * fx U ≤ b + U := by nlinarith
  have h₄ : fx j * (ρ + 17 / 32 * ρn * fx U) ≤ c := by
    have := mul_le_mul_of_nonneg_left h₃ hJ
    nlinarith
  nlinarith

theorem backK_spec {p I j ρn ρ U : ℕ} {N D : List ℕ} {x u : ι → ℝ} (hs : Site p I j ρn N x)
    (hu : Near p ρ D u) (hU : nrm (vec p D : ι → ℝ) ≤ fx U) {k : ℕ → List ℕ → Bool}
    (h : backK p I j ρn N ρ U D k = true) :
    ∃ ρ' out, Near p ρ' out (rmsTangent x u) ∧ k ρ' out = true := by
  simp only [backK, force_eq] at h
  obtain ⟨hle, h⟩ := of_guard h
  obtain ⟨out, hlen, hdig, hout, hk⟩ := lin2K_spec h
  refine ⟨_, out, ⟨hlen.trans hu.length, hdig, le_trans ?_ backRadius_le⟩, hk⟩
  have hu0 := ulp_pos p
  have hle' := Nat.le_of_ble_eq_true hle
  change I * (dotP N D + 32 * 2 ^ (p + 10 + (p + 10))) ≤
    32 * 2 ^ (p + 10 + (p + p)) + I * ((sumL N + sumL D) <<< (p + 10)) at hle'
  rw [Nat.shiftLeft_eq] at hle'
  have hc := coupling_spec (ι := ι) hs.near.length hu.length hle'
  change ∀ i, i < D.length → dec p (p + 10) (at' out i) ≤ I / 2 ^ p * dec p (p + 10) (at' D i) +
    dec p (p + 10) (coupling p (p + 10) I N D) * dec p (p + 10) (at' N i) ∧ _ at hout
  set γ := dec p (p + 10) (coupling p (p + 10) I N D)
  set s := ∑ i : ι, vec p N i * vec p D i
  have hŷ : nrm (vec p N : ι → ℝ) ≤ 567 / 100 := by
    have : Nonempty ι := ⟨(Enum.equiv (ι := ι)).symm 0⟩
    have h1 := nrm_le_add_sub (vec p N) (rmsNorm epsilon x)
    rw [nrm_sub_comm] at h1
    have h2 := (nrm_rmsNorm_le epsilon_pos x).trans sqrt_card_le
    linarith [hs.small, hs.near.near]
  have t₁ := nrm_rmsTangent_sub_centered_le hs u (vec p D)
  have t₂ : nrm (fun i => I * ulp p * centered (vec p N) (vec p D) i -
      (I * ulp p * vec p D i + γ * (vec p N : ι → ℝ) i)) ≤ ulp p * (567 / 100) := by
    have e : (fun i => I * ulp p * centered (vec p N) (vec p D) i -
        (I * ulp p * vec p D i + γ * (vec p N : ι → ℝ) i)) =
        fun i => (-(I * ulp p * (s / 32)) - γ) * (vec p N : ι → ℝ) i := by
      funext i
      simp only [centered, card_enum ι, Nat.cast_ofNat]
      ring
    rw [e, nrm_mul]
    exact mul_le_mul hc hŷ (nrm_nonneg _) hu0.le
  have t₃ : nrm (fun i => (I * ulp p * vec p D i + γ * (vec p N : ι → ℝ) i) - vec p out i) ≤ 6 * ulp p := by
    refine nrm_le_six hu0.le fun i => ?_
    have := abs_floor (hout (idx i) (by rw [hu.length]; exact idx_lt i))
    rwa [← mul_one_div, show (1 : ℝ) / 2 ^ p = ulp p from rfl] at this
  have t := nrm_sub_le (rmsTangent x u) (fun i => I * ulp p * centered (vec p N) (vec p D) i) (vec p out)
  have t' := nrm_sub_le (fun i => I * ulp p * centered (vec p N) (vec p D) i)
    (fun i => I * ulp p * vec p D i + γ * (vec p N : ι → ℝ) i) (vec p out)
  have hJ := fx_nonneg j
  have hδ : 0 ≤ 17 / 32 * (ρn * ulp p) := by positivity
  have t₄ : fx j * (nrm (fun i => u i - vec p D i) + 17 / 32 * (ρn * ulp p) * nrm (vec p D : ι → ℝ)) ≤
      fx j * (ρ * ulp p + 17 / 32 * (ρn * ulp p) * fx U) :=
    mul_le_mul_of_nonneg_left (add_le_add hu.near (mul_le_mul_of_nonneg_left hU hδ)) hJ
  linarith

/-- ReLU keeps the radius and certifies the sign of every entry. -/
theorem reluK_near {p ρ : ℕ} {D : List ℕ} {y : ι → ℝ} (hy : Near p ρ D y) {k : List ℕ → Bool}
    (h : reluK (p + 10) ρ D k = true) :
    ∃ F, Near p ρ F (fun i => max (y i) 0) ∧ (∀ i, 0 < vec p D i ↔ 0 < y i) ∧ k F = true := by
  obtain ⟨F, hlen, hdig, hF, hk⟩ := reluK_spec (p := p) h
  have hv (i : ι) := hF (idx i) (by rw [hy.length]; exact idx_lt i)
  refine ⟨F, ⟨hlen.trans hy.length, hdig, le_trans (nrm_mono fun i => ?_) hy.near⟩, fun i => ?_, hk⟩
  · change |max (y i) 0 - dec p (p + 10) (at' F (idx i))| ≤ _
    rw [(hv i).2]
    exact abs_max_sub_max_le_abs _ _ _
  · have h₁ := (hv i).1
    have h₂ := hy.abs_le i
    change |y i - dec p (p + 10) (at' D (idx i))| ≤ _ at h₂
    change 0 < dec p (p + 10) (at' D (idx i)) ↔ _
    rw [← mul_one_div, show (1 : ℝ) / 2 ^ p = ulp p from rfl] at h₁
    generalize dec p (p + 10) (at' D (idx i)) = v at h₁ h₂ ⊢
    rw [abs_le] at h₂
    rcases lt_abs.1 h₁ with hp | hn
    · constructor <;> intro _ <;> linarith
    · constructor <;> intro _ <;> linarith

theorem gateK_near {p ρ : ℕ} {Y T : List ℕ} {y t : ι → ℝ} (hY : Y.length = 32) (ht : Near p ρ T t)
    (hsign : ∀ i, 0 < (vec p Y : ι → ℝ) i ↔ 0 < y i) {k : List ℕ → Bool} (h : gateK (p + 10) Y T k = true) :
    ∃ F, Near p ρ F (fun i => reluTangent (y i) (t i)) ∧ k F = true := by
  obtain ⟨F, hlen, hdig, hF, hk⟩ := gateK_spec (p := p) h
  refine ⟨F, ⟨hlen.trans hY, hdig, le_trans (nrm_mono fun i => ?_) ht.near⟩, hk⟩
  have hv := hF (idx i) (by rw [hY]; exact idx_lt i)
  change |reluTangent (y i) (t i) - dec p (p + 10) (at' F (idx i))| ≤ _
  rw [hv, reluTangent]
  have hs := hsign i
  change 0 < dec p (p + 10) (at' Y (idx i)) ↔ _ at hs
  by_cases hy : 0 < y i
  · rw [ite_eq_left hy, ite_eq_left (hs.2 hy)]
    exact le_rfl
  · rw [ite_eq_right hy, ite_eq_right fun hp => hy (hs.1 hp), sub_zero, abs_zero]
    exact abs_nonneg _

end Transformer.Rotate90.CapriNano
