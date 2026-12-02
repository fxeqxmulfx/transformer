module

public import Transformer.Rotate90.CapriMicro.Grid.Steps

/-!
# Grid steps of capri-micro: RMSNorm and the residual write

Source: the capri-norm forward pass `Transformer.Rotate90.CapriMicro.CapriNorm.hidden_eq_fold`.

`rmsK` normalizes 16 digits. With `r` the RMS of the digits' values, `Q = 100000 · ∑ X² + 16 · 4 ^ p`
is `1600000 · 4 ^ p · r²` for the integers `X`, so the integer root `I` of
`1600000 · 16 ^ p / Q` satisfies `I ≤ 2 ^ p / r < I + 1`. Scaling the digits by `I / 2 ^ p`
misses `x / r` by at most `1025` grid units in each entry. RMSNorm with epsilon `ε`
moves two points at most `1 / √ε < 317` times as far apart, since both RMS values are at
least `√ε` (`sq_nrm_rmsNorm_sub_le`). That bound is coarse, but it does not depend on the
row, and the grid's precision absorbs it.

`writeK` adds the gain times the write to the residual stream.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro.Grid

open Transformer.Rotate90.CapriNano
open Transformer.Rotate90.CapriMini (epsilon)
open Finset Landscape.Neural

noncomputable section

variable {ι : Type*} [Fintype ι] [Enum ι 16]

/-- RMSNorm of 16 digits at a vector with Euclidean radius `ρ`. -/
def rmsK (p ρ : ℕ) (D : List ℕ) (k : ℕ → List ℕ → Bool) : Bool :=
  force (Nat.add (Nat.mul 100000 (sumSq (Nat.add p 10) D)) (Nat.mul 16 (Nat.pow 2 (Nat.add p p))))
    fun Q =>
  force (Nat.div (Nat.mul 1600000 (Nat.pow 2 (Nat.mul 4 p))) Q) fun q =>
  rootK (Nat.pow 2 p) q fun I =>
  scaleK p (Nat.add p 10) I D fun Y => k (Nat.add (Nat.mul 317 ρ) 4100) Y

omit [Enum ι 16] in
theorem sqrt_epsilon_le_rms (v : ι → ℝ) : Real.sqrt epsilon ≤ rms epsilon v :=
  Real.sqrt_le_sqrt (le_add_of_nonneg_right (div_nonneg (sum_sq_nonneg v) (Nat.cast_nonneg _)))

/-- RMSNorm moves two points at most `317` times as far apart. -/
theorem nrm_rmsNorm_sub_le (v w : ι → ℝ) :
    nrm (fun i => rmsNorm epsilon v i - rmsNorm epsilon w i) ≤ 317 * nrm (fun i => v i - w i) := by
  have : Nonempty ι := ⟨(Enum.equiv (ι := ι)).symm ⟨0, by norm_num⟩⟩
  have hL := sq_nrm_rmsNorm_sub_le epsilon_pos v w
  have hv := sqrt_epsilon_le_rms v
  have hw := sqrt_epsilon_le_rms w
  have he : Real.sqrt epsilon * Real.sqrt epsilon = 1 / 100000 := by
    rw [Real.mul_self_sqrt epsilon_pos.le, epsilon]
  have hprod : 1 / 100000 ≤ rms epsilon v * rms epsilon w := by
    rw [← he]
    exact mul_le_mul hv hw (Real.sqrt_nonneg _) ((Real.sqrt_nonneg _).trans hv)
  set L := nrm (fun i => rmsNorm epsilon v i - rmsNorm epsilon w i)
  set R := nrm (fun i => v i - w i)
  have hL0 : 0 ≤ L := nrm_nonneg _
  have hR0 : 0 ≤ R := nrm_nonneg _
  have hsq : L ^ 2 ≤ (317 * R) ^ 2 := by
    have h1 : L ^ 2 * (1 / 100000) ≤ R ^ 2 :=
      (mul_le_mul_of_nonneg_left hprod (sq_nonneg L)).trans hL
    nlinarith
  exact (pow_le_pow_iff_left₀ hL0 (by positivity) two_ne_zero).1 hsq

theorem rmsK_near {p ρ : ℕ} {D : List ℕ} {v : ι → ℝ} (hv : Near p ρ D v) {k : ℕ → List ℕ → Bool}
    (h : rmsK p ρ D k = true) :
    ∃ Y, Near p (317 * ρ + 4100) Y (rmsNorm epsilon v) ∧ k (317 * ρ + 4100) Y = true := by
  simp only [rmsK, force_eq] at h
  obtain ⟨I, hI₁, hI₂, h⟩ := rootK_spec h
  obtain ⟨Y, hlen, hdig, hY, hk⟩ := scaleK_spec h
  refine ⟨Y, ⟨hlen.trans hv.length, hdig, ?_⟩, hk⟩
  set vt : ι → ℝ := vec p D
  set s := sumSq (p + 10) D
  set Q : ℕ := 100000 * s + 16 * 2 ^ (p + p)
  set N : ℕ := 1600000 * 2 ^ (4 * p)
  have hI₁' : I * I ≤ N / Q := hI₁
  have hI₂' : N / Q < (I + 1) * (I + 1) := hI₂
  have hu := ulp_pos p
  have hp : (0 : ℝ) < 2 ^ p := by positivity
  have hQ : 0 < Q := by positivity
  have hs : (s : ℝ) = (∑ i, vt i ^ 2) * 2 ^ (2 * p) := sumSq_vec hv.length
  set r := rms epsilon vt
  have hr : 0 < r := rms_pos epsilon_pos vt
  have hr2 : r ^ 2 = epsilon + (∑ i, vt i ^ 2) / 16 := by
    rw [rms_sq epsilon_pos.le, meanSquare, card_enum ι]
    norm_num
  have hQr : (Q : ℝ) = r ^ 2 * (1600000 * 2 ^ (2 * p)) := by
    simp only [Q]
    push_cast
    rw [hs, hr2, epsilon]
    ring
  set T := 2 ^ p / r
  have hT0 : 0 ≤ T := div_nonneg hp.le hr.le
  have hTQ : T ^ 2 * Q = N := by
    simp only [N, T]
    rw [hQr]
    push_cast
    field_simp
    ring
  have hlo : (I : ℝ) ≤ T := by
    have hn : I * I * Q ≤ N :=
      (Nat.mul_le_mul_right Q hI₁').trans (Nat.div_mul_le_self N Q)
    have hr' : (I : ℝ) ^ 2 * Q ≤ T ^ 2 * Q := by
      rw [hTQ, pow_two]
      exact_mod_cast hn
    exact (pow_le_pow_iff_left₀ (Nat.cast_nonneg I) hT0 two_ne_zero).1
      (le_of_mul_le_mul_right hr' (by exact_mod_cast hQ))
  have hhi : T < I + 1 := by
    have hn : N < Q * ((I + 1) * (I + 1)) :=
      (Nat.lt_mul_div_succ N hQ).trans_le (Nat.mul_le_mul_left Q hI₂')
    have hr' : T ^ 2 * Q < ((I : ℝ) + 1) ^ 2 * Q := by
      rw [hTQ]
      have : (N : ℝ) < Q * ((I + 1) * (I + 1)) := by exact_mod_cast hn
      linarith
    have h2 := lt_of_mul_lt_mul_right hr' (by exact_mod_cast hQ.le)
    nlinarith
  have hentry (i : ι) : |rmsNorm epsilon vt i - (vec p Y : ι → ℝ) i| ≤ 1025 * ulp p := by
    obtain ⟨hy₁, hy₂⟩ := hY (idx i) (by rw [hv.length]; exact idx_lt i)
    have ha : |vt i| ≤ 1024 := abs_vec_le hv.digits i
    change vec p Y i ≤ I / 2 ^ p * vt i at hy₁
    change I / 2 ^ p * vt i < vec p Y i + 1 / 2 ^ p at hy₂
    have e : rmsNorm epsilon vt i - I / 2 ^ p * vt i = vt i * (T - I) / 2 ^ p := by
      change vt i / r - _ = _
      simp only [T]
      field_simp
    have hd : |rmsNorm epsilon vt i - I / 2 ^ p * vt i| ≤ 1024 * ulp p := by
      rw [e, abs_div, abs_mul, abs_of_pos hp, abs_of_nonneg (by linarith : (0 : ℝ) ≤ T - I), ulp,
        mul_one_div]
      exact div_le_div_of_nonneg_right
        (by nlinarith [abs_nonneg (vt i)]) hp.le
    have hround : |I / 2 ^ p * vt i - (vec p Y : ι → ℝ) i| ≤ ulp p := by
      rw [abs_le, ulp]
      constructor <;> linarith
    calc |rmsNorm epsilon vt i - (vec p Y : ι → ℝ) i|
        ≤ |rmsNorm epsilon vt i - I / 2 ^ p * vt i| + |I / 2 ^ p * vt i - (vec p Y : ι → ℝ) i| :=
          abs_sub_le _ _ _
      _ ≤ 1025 * ulp p := by linarith
  have t₁ := nrm_rmsNorm_sub_le v vt
  have t₂ := nrm_le_four (by positivity) hentry
  have t := nrm_sub_le (rmsNorm epsilon v) (rmsNorm epsilon vt) (vec p Y)
  have hn : nrm (fun i => v i - vt i) ≤ ρ * ulp p := hv.near
  push_cast
  nlinarith

/-- `x + g m`, for a gain whose grid value is the digit `d`. -/
def writeK (p d : ℕ) (X M : List ℕ) (k : List ℕ → Bool) : Bool :=
  lin2K p (Nat.add p 10) (Nat.pow 2 p) d X M k

omit [Enum ι 16] in
theorem nrm_add4_le (a b c e : ι → ℝ) :
    nrm (fun i => a i + b i + c i + e i) ≤ nrm a + nrm b + nrm c + nrm e := by
  have h₁ := nrm_add_le (fun i => a i + b i + c i) e
  have h₂ := nrm_add_le (fun i => a i + b i) c
  have h₃ := nrm_add_le a b
  linarith

theorem writeK_near {p ρ σ d : ℕ} {X M : List ℕ} {x m : ι → ℝ} {g : ℝ} (hx : Near p ρ X x)
    (hm : Near p σ M m) (hg0 : 0 ≤ g) (hg1 : g ≤ 1) (hd : |g - dec p (p + 10) d| ≤ ulp p)
    {k : List ℕ → Bool} (h : writeK p d X M k = true) :
    ∃ out, Near p (ρ + σ + 4100) out (fun i => x i + g * m i) ∧ k out = true := by
  obtain ⟨out, hlen, hdig, hout, hk⟩ := lin2K_spec h
  refine ⟨out, ⟨hlen.trans hx.length, hdig, ?_⟩, hk⟩
  have hu := ulp_pos p
  have hone : ((Nat.pow 2 p : ℕ) : ℝ) / 2 ^ p = 1 := by
    rw [show Nat.pow 2 p = 2 ^ p from rfl, Nat.cast_pow, Nat.cast_ofNat, div_self (by positivity)]
  set dd := dec p (p + 10) d
  have e : (fun i => x i + g * m i - (vec p out : ι → ℝ) i) = fun i =>
      (x i - vec p X i) + g * (m i - vec p M i) + (g - dd) * vec p M i +
        (vec p X i + dd * vec p M i - vec p out i) := by
    funext i
    ring
  have hround (i : ι) : |(vec p X : ι → ℝ) i + dd * vec p M i - vec p out i| ≤ ulp p := by
    obtain ⟨h₁, h₂⟩ := hout (idx i) (by rw [hx.length]; exact idx_lt i)
    rw [hone, one_mul] at h₁ h₂
    change vec p out i ≤ vec p X i + dd * vec p M i at h₁
    change vec p X i + dd * vec p M i < vec p out i + 1 / 2 ^ p at h₂
    rw [abs_le, ulp]
    constructor <;> linarith
  have t₁ : nrm (fun i => x i - vec p X i) ≤ ρ * ulp p := hx.near
  have t₂ : nrm (fun i => g * (m i - vec p M i)) ≤ σ * ulp p := by
    rw [nrm_mul, abs_of_nonneg hg0]
    have := hm.near
    have h0 := nrm_nonneg (fun i => m i - vec p M i)
    nlinarith
  have t₃ : nrm (fun i => (g - dd) * (vec p M : ι → ℝ) i) ≤ ulp p * 4096 := by
    rw [nrm_mul]
    exact mul_le_mul hd (nrm_vec_le hm.digits) (nrm_nonneg _) hu.le
  have t₄ := nrm_le_four hu.le hround
  have t := nrm_add4_le (fun i => x i - vec p X i) (fun i => g * (m i - vec p M i))
    (fun i => (g - dd) * (vec p M : ι → ℝ) i) (fun i => vec p X i + dd * vec p M i - vec p out i)
  change nrm (fun i => x i + g * m i - (vec p out : ι → ℝ) i) ≤ _
  rw [e]
  push_cast
  linarith

end

end Transformer.Rotate90.CapriMicro.Grid
