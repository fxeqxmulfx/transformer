module

public import Transformer.Rotate90.CapriNano.Site

/-!
# The adjoint of RMSNorm on the grid

`backK` uses the reciprocal RMS and the normalized vector that the forward
pass left at a site. Its error radius needs only the site's radius, the
bound of the reciprocal RMS and an upper bound of the cotangent's norm.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNano

open Transformer.Rotate90.CapriMini Paired Finset Landscape.Neural

noncomputable section

/-- The rounded coefficient `-I ⟨y, u⟩ / 32`, as a digit. -/
def coupling (p e I : ℕ) (y u : List ℕ) : ℕ :=
  Nat.shiftRight (Nat.div (Nat.sub
    (Nat.add (Nat.mul 32 (Nat.pow 2 (Nat.add e (Nat.add p p))))
      (Nat.mul I (Nat.shiftLeft (Nat.add (sumL y) (sumL u)) e)))
    (Nat.mul I (Nat.add (dotP y u) (Nat.mul 32 (Nat.pow 2 (Nat.add e e)))))) 32) (Nat.add p p)

/-- `I (u - y mean (y u))`, with an error radius. -/
def backK (p I j ρn : ℕ) (y : List ℕ) (ρ U : ℕ) (u : List ℕ) (k : ℕ → List ℕ → Bool) : Bool :=
  force (Nat.add p 10) fun e =>
  guard (Nat.ble (Nat.mul I (Nat.add (dotP y u) (Nat.mul 32 (Nat.pow 2 (Nat.add e e)))))
    (Nat.add (Nat.mul 32 (Nat.pow 2 (Nat.add e (Nat.add p p))))
      (Nat.mul I (Nat.shiftLeft (Nat.add (sumL y) (sumL u)) e)))) <|
  force (coupling p e I y u) fun c =>
  force (Nat.add (mulUp (Nat.add ρ (mulUp (Nat.shiftRight (Nat.mul 17 ρn) 5) U + U)) j) 13) fun ρ' =>
  lin2K p e I c u y fun out => k ρ' out

variable {ι : Type*} [Fintype ι] [Enum ι 32]

private theorem inner_digits {e : ℕ} (y u : List ℕ) (h : u.length = y.length) :
    ((dotP y u + y.length * 2 ^ (e + e) : ℕ) : ℝ) - ((sumL y + sumL u) * 2 ^ e : ℕ) =
      ∑ k ∈ range y.length, ((at' y k : ℝ) - 2 ^ e) * ((at' u k : ℝ) - 2 ^ e) := by
  rw [dotP_eq y u h, sumL_eq y, sumL_eq u, h]
  push_cast
  have e1 : ∀ k, ((at' y k : ℝ) - 2 ^ e) * ((at' u k : ℝ) - 2 ^ e) =
      (at' y k : ℝ) * at' u k - (at' y k + at' u k) * 2 ^ e + 2 ^ (e + e) := by
    intro k
    rw [pow_add]
    ring
  rw [sum_congr rfl fun k _ => e1 k, sum_add_distrib, sum_sub_distrib, ← sum_mul, sum_add_distrib, sum_const,
    card_range, nsmul_eq_mul]
  ring

private theorem inner_vec {p : ℕ} {y u : List ℕ} (hy : y.length = 32) (hu : u.length = 32) :
    ((dotP y u + 32 * 2 ^ (p + 10 + (p + 10)) : ℕ) : ℝ) - ((sumL y + sumL u) * 2 ^ (p + 10) : ℕ) =
      (∑ i : ι, vec p y i * vec p u i) * 2 ^ (p + p) := by
  have h := inner_digits (e := p + 10) y u (hu.trans hy.symm)
  rw [hy] at h
  rw [h, ← sum_idx (ι := ι), sum_mul]
  refine sum_congr rfl fun i _ => ?_
  unfold vec dec
  rw [pow_add 2 p p]
  field_simp

/-- The coefficient lies within one grid unit below `-I ⟨y, u⟩ / 32`. -/
theorem coupling_spec {p I : ℕ} {y u : List ℕ} (hy : y.length = 32) (hu : u.length = 32)
    (hle : I * (dotP y u + 32 * 2 ^ (p + 10 + (p + 10))) ≤
      32 * 2 ^ (p + 10 + (p + p)) + I * ((sumL y + sumL u) * 2 ^ (p + 10))) :
    |-(I * ulp p * ((∑ i : ι, vec p y i * vec p u i) / 32)) - dec p (p + 10) (coupling p (p + 10) I y u)| ≤
      ulp p := by
  set s := ∑ i : ι, vec p y i * vec p u i
  set N := 32 * 2 ^ (p + 10 + (p + p)) + I * ((sumL y + sumL u) * 2 ^ (p + 10)) -
    I * (dotP y u + 32 * 2 ^ (p + 10 + (p + 10))) with hN
  have hc : coupling p (p + 10) I y u = N / (32 * 2 ^ (p + p)) := by
    rw [← Nat.div_div_eq_div_mul, ← Nat.shiftRight_eq_div_pow, hN]
    change ((32 * 2 ^ (p + 10 + (p + p)) + I * ((sumL y + sumL u) <<< (p + 10)) -
      I * (dotP y u + 32 * 2 ^ (p + 10 + (p + 10)))) / 32) >>> (p + p) = _
    rw [Nat.shiftLeft_eq]
  have hval : (N : ℝ) = 32 * 2 ^ (p + 10 + (p + p)) - I * (s * 2 ^ (p + p)) := by
    rw [← inner_vec (ι := ι) hy hu, hN, Nat.cast_sub hle]
    push_cast
    ring
  generalize coupling p (p + 10) I y u = C at hc ⊢
  clear_value N s
  have hlo : (C : ℝ) * (32 * 2 ^ (p + p)) ≤ N := by
    rw [hc]
    exact_mod_cast Nat.div_mul_le_self N (32 * 2 ^ (p + p))
  have hhi : (N : ℝ) ≤ 32 * 2 ^ (p + p) * (C + 1) := by
    rw [hc]
    exact_mod_cast (Nat.lt_mul_div_succ N (show 0 < 32 * 2 ^ (p + p) by positivity)).le
  have hT : (0 : ℝ) < 2 ^ (p + p) := by positivity
  have hp : (0 : ℝ) < 2 ^ p := by positivity
  rw [hval, pow_add 2 (p + 10)] at hlo hhi
  have key : -(I * ulp p * (s / 32)) - dec p (p + 10) C = (-(I * s / 32) + 2 ^ (p + 10) - C) * ulp p := by
    unfold dec ulp
    ring
  have h1 : (C : ℝ) ≤ 2 ^ (p + 10) - I * s / 32 := by
    refine le_of_mul_le_mul_right (a := 32 * 2 ^ (p + p)) ?_ (by positivity)
    linarith
  have h2 : 2 ^ (p + 10) - I * s / 32 ≤ C + 1 := by
    refine le_of_mul_le_mul_right (a := 32 * 2 ^ (p + p)) ?_ (by positivity)
    linarith
  rw [key, abs_mul, abs_of_pos (ulp_pos p)]
  exact mul_le_of_le_one_left (ulp_pos p).le (abs_le.2 ⟨by linarith, by linarith⟩)

/-- A scaled projection of `û` along `ŷ` against RMSNorm's adjoint at `x`. -/
theorem nrm_rmsTangent_sub_centered_le {p I j ρn : ℕ} {N : List ℕ} {x : ι → ℝ} (hs : Site p I j ρn N x)
    (u û : ι → ℝ) :
    nrm (fun i => rmsTangent x u i - I * ulp p * centered (vec p N) û i) ≤
      fx j * (nrm (fun i => u i - û i) + 17 / 32 * (ρn * ulp p) * nrm û) := by
  have : Nonempty ι := ⟨(Enum.equiv (ι := ι)).symm 0⟩
  set y := rmsNorm epsilon x
  set ŷ : ι → ℝ := vec p N
  set r := rms epsilon x
  set c := I * ulp p
  set δ := ρn * ulp p
  have hr : 0 < r := rms_pos epsilon_pos x
  have hc : 0 ≤ c := mul_nonneg (Nat.cast_nonneg _) (ulp_pos p).le
  have hδ : 0 ≤ δ := mul_nonneg (Nat.cast_nonneg _) (ulp_pos p).le
  have hJ := fx_nonneg j
  have hy : nrm y ≤ Real.sqrt (Fintype.card ι) := nrm_rmsNorm_le epsilon_pos x
  have hyδ : nrm (fun i => y i - ŷ i) ≤ δ := hs.near.near
  have hU := nrm_nonneg û
  have e : (fun i => rmsTangent x u i - c * centered ŷ û i) = fun i =>
      (1 / r * centered y (fun j => u j - û j) i + (1 / r - c) * centered y û i) +
        c * (centered y û i - centered ŷ û i) := by
    funext i
    rw [← centered_sub]
    change centered y u i / r - c * centered ŷ û i = _
    field_simp
    ring
  have t₁ : |1 / r| * nrm (centered y fun j => u j - û j) ≤ fx j * nrm (fun i => u i - û i) := by
    rw [abs_of_pos (one_div_pos.2 hr)]
    exact mul_le_mul hs.inv (nrm_centered_le hy _) (nrm_nonneg _) hJ
  have t₂ : |1 / r - c| * nrm (centered y û) ≤ fx j * (17678 / 100000 * δ) * nrm û :=
    mul_le_mul hs.scale (nrm_centered_le hy _) (nrm_nonneg _) (by positivity)
  have e₃ : (fun i => centered y û i - centered ŷ û i) = fun i =>
      (-((∑ j, ŷ j * û j) / Fintype.card ι)) * (y i - ŷ i) +
        (-((∑ j, (y j - ŷ j) * û j) / Fintype.card ι)) * y i := by
    funext i
    simp only [centered, sub_mul, Finset.sum_sub_distrib]
    ring
  have hy' : nrm y ≤ 1449 / 256 := hy.trans sqrt_card_le
  have hŷ : nrm ŷ ≤ 1449 / 256 + 1 / 1024 := by
    have h := nrm_le_add_sub ŷ y
    rw [nrm_sub_comm] at h
    linarith [hs.small]
  have t₃ : nrm (fun i => centered y û i - centered ŷ û i) ≤ 3539 / 10000 * δ * nrm û := by
    rw [e₃]
    refine (nrm_add_le _ _).trans ?_
    rw [nrm_mul, nrm_mul, abs_neg, abs_neg, abs_div, abs_div, card_enum ι,
      abs_of_nonneg (by norm_num : (0 : ℝ) ≤ ((32 : ℕ) : ℝ))]
    have h₁ : |∑ j, ŷ j * û j| ≤ (1449 / 256 + 1 / 1024) * nrm û :=
      (abs_inner_le ŷ û).trans (mul_le_mul_of_nonneg_right hŷ hU)
    have h₂ : |∑ j, (y j - ŷ j) * û j| ≤ δ * nrm û :=
      (abs_inner_le _ û).trans (mul_le_mul_of_nonneg_right hyδ hU)
    have h₃ := mul_le_mul (div_le_div_of_nonneg_right h₁ (by norm_num : (0 : ℝ) ≤ ((32 : ℕ) : ℝ))) hyδ
      (nrm_nonneg _) (by positivity)
    have h₄ := mul_le_mul (div_le_div_of_nonneg_right h₂ (by norm_num : (0 : ℝ) ≤ ((32 : ℕ) : ℝ))) hy'
      (nrm_nonneg _) (by positivity)
    have h₅ : 0 ≤ δ * nrm û := mul_nonneg hδ hU
    push_cast at h₃ h₄ ⊢
    nlinarith
  rw [e]
  refine (nrm_add_le _ _).trans ((add_le_add_left (nrm_add_le _ _) _).trans ?_)
  rw [nrm_mul, nrm_mul, nrm_mul, abs_of_nonneg hc]
  have t₃' := mul_le_mul hs.grid t₃ (nrm_nonneg _) hJ
  have h₅ : 0 ≤ fx j * (δ * nrm û) := by positivity
  nlinarith

end

end Transformer.Rotate90.CapriNano
