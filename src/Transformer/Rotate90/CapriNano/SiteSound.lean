module

public import Transformer.Rotate90.CapriNano.Site

/-!
# Soundness of RMSNorm on the grid
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNano

open Transformer.Rotate90.CapriMini Finset Landscape.Neural

variable {ι : Type*} [Fintype ι] [Enum ι 32]

private theorem abs_one_div_sub_le {a b J c : ℝ} (ha : 0 < a) (hb : 0 < b) (hJa : 1 / a ≤ J) (hJb : 1 / b ≤ J)
    (h : |a - b| ≤ c) : |1 / a - 1 / b| ≤ J * (J * c) := by
  have e : 1 / a - 1 / b = 1 / a * (1 / b * (b - a)) := by
    field_simp
  have hc : 0 ≤ c := (abs_nonneg _).trans h
  have ha' := one_div_pos.2 ha
  have hb' := one_div_pos.2 hb
  rw [e, abs_mul, abs_mul, abs_of_pos ha', abs_of_pos hb', abs_sub_comm]
  have hJ : 0 ≤ J := ha'.le.trans hJa
  gcongr

private theorem one_div_le_of_one_le_mul {a b J : ℝ} (hb : 0 < b) (h : 1 ≤ J * a) (hab : a ≤ b) (hJ : 0 ≤ J) : 1 / b ≤ J := by
  rw [div_le_iff₀ hb]
  exact h.trans (mul_le_mul_of_nonneg_left hab hJ)

theorem normK_spec {p ρ : ℕ} {D : List ℕ} {x : ι → ℝ} (hx : Near p ρ D x) {k : ℕ → ℕ → ℕ → List ℕ → Bool}
    (h : normK p ρ D k = true) :
    ∃ I j ρn N, Site p I j ρn N x ∧ k I j ρn N = true := by
  simp only [normK, force_eq] at h
  obtain ⟨r, h₁, h₂, h⟩ := rootK_spec h
  obtain ⟨g₁, h⟩ := of_guard h
  obtain ⟨g₂, h⟩ := of_guard h
  obtain ⟨g₃, h⟩ := of_guard h
  obtain ⟨N, hlen, hdig, hN, hk⟩ := scaleK_spec h
  set I := Nat.div (Nat.pow 2 (Nat.add p p)) r with hI
  set j := Nat.add (Nat.shiftRight I (Nat.sub p 32)) 2
  set ρn := Nat.add (mulUp ρ j) 8192 with hρn
  refine ⟨I, j, ρn, N, ?_, hk⟩
  have hmul : (ρ : ℝ) * fx j + 8192 ≤ ρn := by
    rw [hρn]
    change (ρ : ℝ) * fx j + 8192 ≤ ((mulUp ρ j + 8192 : ℕ) : ℝ)
    push_cast
    linarith [mul_fx_le_mulUp ρ j]
  clear_value ρn j I
  clear hρn
  have hu := ulp_pos p
  obtain ⟨hρr, hone⟩ := one_le_fx_mul (Nat.le_of_ble_eq_true g₁)
  obtain ⟨hr₁, hr₂⟩ := rms_bounds (ι := ι) (r := r) hx.length rfl h₁ h₂
  have hJ : fx j ≤ 1024 := by
    refine (fx_mono (Nat.le_of_ble_eq_true g₂)).trans_eq ?_
    norm_num [fx]
  have hJ0 := fx_nonneg j
  have hsmall : ρn * ulp p ≤ 1 / 1024 := by
    have : ((ρn * 1024 : ℕ) : ℝ) ≤ ((2 ^ p : ℕ) : ℝ) := by exact_mod_cast Nat.le_of_ble_eq_true g₃
    push_cast at this
    rw [ulp, mul_one_div, div_le_div_iff₀ (by positivity) (by norm_num)]
    linarith
  set R := rms epsilon (vec p D : ι → ℝ)
  have hRpos : 0 < R := rms_pos epsilon_pos _
  have hxpos : 0 < rms epsilon x := rms_pos epsilon_pos x
  have hR : R ≤ 1025 := rms_le_of_abs_le fun i => abs_dec_le (hx.digits _)
  have hρ0 : (0 : ℝ) ≤ ρ := Nat.cast_nonneg ρ
  have hrpos : 0 < r := by
    rcases Nat.eq_zero_or_pos r with hr | hr
    · have hρ : ρ = 0 := by omega
      rw [hr, hρ] at hone
      norm_num at hone
    · exact hr
  have hdiff : |rms epsilon x - R| ≤ ρ * ulp p / Real.sqrt (Fintype.card ι) := by
    have : Nonempty ι := ⟨(Enum.equiv (ι := ι)).symm 0⟩
    exact (abs_rms_sub_le epsilon_pos x _).trans (div_le_div_of_nonneg_right hx.near (Real.sqrt_nonneg _))
  have hdiff' : |rms epsilon x - R| ≤ ρ * ulp p := by
    refine hdiff.trans (div_le_self (by positivity) ?_)
    linarith [le_sqrt_card (ι := ι)]
  have hlow : (r - ρ) * ulp p ≤ rms epsilon x := by
    have := (abs_le.1 hdiff').1
    linarith
  have hJx : 1 / rms epsilon x ≤ fx j := one_div_le_of_one_le_mul hxpos hone hlow hJ0
  have hJR : 1 / R ≤ fx j := by
    refine one_div_le_of_one_le_mul hRpos hone (le_trans ?_ hr₁) hJ0
    nlinarith
  have hIr : (I : ℝ) * r ≤ 2 ^ (p + p) := by
    rw [hI]
    exact_mod_cast Nat.div_mul_le_self (2 ^ (p + p)) r
  have hIJ : I * ulp p ≤ fx j := by
    have h1 : 1 / (r * ulp p) ≤ fx j := by
      refine one_div_le_of_one_le_mul (by positivity) hone ?_ hJ0
      nlinarith
    refine le_trans ?_ h1
    have hr0 : (0 : ℝ) < r := by exact_mod_cast hrpos
    rw [le_div_iff₀ (by positivity)]
    calc I * ulp p * (r * ulp p) = I * r * (ulp p * ulp p) := by ring
      _ ≤ 2 ^ (p + p) * (ulp p * ulp p) := by gcongr
      _ = 1 := by rw [pow_add, mul_mul_mul_comm, two_pow_mul_ulp, one_mul]
  have hinv := mul_inv_bounds (p := p) hI hrpos hJ hIJ hr₁ hr₂ hR
  have hgridInv : |1 / R - I * ulp p| ≤ fx j * (1025 * ulp p) := by
    have e : 1 / R - I * ulp p = 1 / R * (1 - I * ulp p * R) := by
      field_simp
    rw [e, abs_mul, abs_of_pos (one_div_pos.2 hRpos)]
    exact mul_le_mul hJR hinv (abs_nonneg _) hJ0
  refine ⟨⟨hlen.trans hx.length, hdig, ?_⟩, hJx, hIJ, ?_, hsmall⟩
  · have : Nonempty ι := ⟨(Enum.equiv (ι := ι)).symm 0⟩
    have t₁ : nrm (fun i => rmsNorm epsilon x i - rmsNorm epsilon (vec p D) i) ≤ ρ * ulp p * fx j := by
      refine le_of_sq_le_sq ?_ (by positivity)
      have hs := sq_nrm_rmsNorm_sub_le epsilon_pos x (vec p D)
      have hn : nrm (fun i => x i - vec p D i) ^ 2 ≤ (ρ * ulp p) ^ 2 :=
        pow_le_pow_left₀ (nrm_nonneg _) hx.near 2
      have hJ1 : 1 ≤ rms epsilon x * fx j := by rwa [div_le_iff₀ hxpos, mul_comm] at hJx
      have hJ2 : 1 ≤ R * fx j := by rwa [div_le_iff₀ hRpos, mul_comm] at hJR
      have hJJ : 1 ≤ rms epsilon x * R * (fx j * fx j) := by nlinarith
      set d := nrm (fun i => rmsNorm epsilon x i - rmsNorm epsilon (vec p D) i) ^ 2
      have hd : 0 ≤ d := sq_nonneg _
      calc d ≤ d * (rms epsilon x * R * (fx j * fx j)) := le_mul_of_one_le_right hd hJJ
        _ = d * (rms epsilon x * R) * (fx j * fx j) := by ring
        _ ≤ (ρ * ulp p) ^ 2 * (fx j * fx j) :=
          mul_le_mul_of_nonneg_right (hs.trans hn) (mul_self_nonneg _)
        _ = _ := by ring
    have t₂ : nrm (fun i => rmsNorm epsilon (vec p D : ι → ℝ) i - I * ulp p * vec p D i) ≤
        1025 * ulp p * (1449 / 256) := by
      have e : (fun i => rmsNorm epsilon (vec p D : ι → ℝ) i - I * ulp p * vec p D i) =
          fun i => (1 - I * ulp p * R) * rmsNorm epsilon (vec p D : ι → ℝ) i := by
        funext i
        have : rmsNorm epsilon (vec p D : ι → ℝ) i = vec p D i / R := rfl
        rw [this]
        field_simp
      rw [e, nrm_mul]
      exact mul_le_mul hinv ((nrm_rmsNorm_le epsilon_pos _).trans sqrt_card_le) (nrm_nonneg _) (by positivity)
    have t₃ : nrm (fun i => I * ulp p * (vec p D : ι → ℝ) i - vec p N i) ≤ 6 * ulp p := by
      refine nrm_le_six hu.le fun i => ?_
      have := abs_floor (hN (idx i) (by rw [hx.length]; exact idx_lt i))
      rwa [← mul_one_div, show (1 : ℝ) / 2 ^ p = ulp p from rfl] at this
    have t := nrm_sub_le (rmsNorm epsilon x) (rmsNorm epsilon (vec p D : ι → ℝ)) (vec p N)
    have t' := nrm_sub_le (rmsNorm epsilon (vec p D : ι → ℝ)) (fun i => I * ulp p * vec p D i) (vec p N)
    nlinarith
  · have hsplit : |1 / rms epsilon x - I * ulp p| ≤ |1 / rms epsilon x - 1 / R| + |1 / R - I * ulp p| := by
      rw [← sub_add_sub_cancel (1 / rms epsilon x) (1 / R) (I * ulp p)]
      exact abs_add_le _ _
    have h3 := abs_one_div_sub_le hxpos hRpos hJx hJR hdiff
    have h4 : ρ * ulp p / Real.sqrt (Fintype.card ι) ≤ ρ * ulp p * (17678 / 100000) := by
      rw [div_eq_mul_one_div]
      exact mul_le_mul_of_nonneg_left inv_sqrt_card_le (by positivity)
    have h5 : fx j * (fx j * (ρ * ulp p / Real.sqrt (Fintype.card ι))) ≤
        fx j * (fx j * (ρ * ulp p * (17678 / 100000))) := by gcongr
    have h6 : fx j * (ρ * ulp p * (17678 / 100000)) + 1025 * ulp p ≤ 17678 / 100000 * (ρn * ulp p) := by
      nlinarith
    calc |1 / rms epsilon x - I * ulp p| ≤
        fx j * (fx j * (ρ * ulp p * (17678 / 100000)) + 1025 * ulp p) := by linarith
      _ ≤ _ := mul_le_mul_of_nonneg_left h6 hJ0

end Transformer.Rotate90.CapriNano
