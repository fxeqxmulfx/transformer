module

public import Transformer.DirichletClocks.Model

/-!
# The held-out loss cannot reach 0

Source: Field Notes, *Capri-Micro divides with Dirichlet clocks*, § *Does the answer stay right?*
(`experiments/rotate90_analytic/blog/src/dirichlet-clocks.ts`), hypothesis H1: "It cannot go all
the way to 0: each normalized vector has length at most √128, so no score exceeds
(2 + 1/√2) · 128 ≈ 346 in size, and the loss of every cell stays above about 10⁻²⁹⁹."

The network is the one of `Model`, RMSNorm without its `10⁻⁵` as the note says; the bounds hold
for every choice of the 45,184 numbers.

* `sum_sq_rmsNorm_le`: a normalized vector on `2n` channels has squared length at most `2n`.
* `sum_sq_quarterTurn`: the quarter turn `J` keeps the squared length.
* `abs_score_le`: every score is at most `(2 + 1/√2) · 2n` in size: `x = r_a + J r_b + g · r`
  with `g = 1/√2`, and each of the three overlaps with `r_q` is at most `2n` by Cauchy–Schwarz.
* `log_le_crossEntropy`: scores at most `M` in size over `m` classes leave a cross-entropy of at
  least `log (1 + (m − 1) e^{−2M})`; `Grokking.Protocol.log_le_crossEntropy_of_abs_le` counts one
  rival only, `log (1 + e^{−2M})`, which at width 128 is about `10⁻³⁰¹`.
* `crossEntropy_score_gt`: at width 128 the loss of every cell, at every label, is above `10⁻²⁹⁹`.
-/

@[expose] public section

namespace Transformer.DirichletClocks

open Real Finset
open Transformer.Landscape.Neural (silu)

variable {n : ℕ}

lemma card_chan : (Fintype.card (Chan n) : ℝ) = 2 * n := by
  simp only [Chan, Fintype.card_prod, Fintype.card_fin, Nat.cast_mul, Nat.cast_ofNat, mul_comm]

/-- **A normalized vector has squared length at most `2n`**, exactly `2n` unless it is 0. -/
theorem sum_sq_rmsNorm_le (v : Chan n → ℝ) : ∑ i, rmsNorm v i ^ 2 ≤ 2 * n := by
  have hS : 0 ≤ ∑ j, v j ^ 2 := sum_nonneg fun j _ => sq_nonneg (v j)
  have hN : (0 : ℝ) ≤ Fintype.card (Chan n) := Nat.cast_nonneg _
  have key : ∑ i, rmsNorm v i ^ 2 =
      (∑ j, v j ^ 2) / ((∑ j, v j ^ 2) / Fintype.card (Chan n)) := by
    simp only [rmsNorm, div_pow, ← sum_div]
    rw [sq_sqrt (div_nonneg hS hN)]
  rw [key, ← card_chan]
  rcases hS.eq_or_lt with h0 | hpos
  · rw [← h0, zero_div]
    exact hN
  · rw [div_div_cancel₀ hpos.ne']

/-- **The quarter turn keeps the length**: `Σ (J v)ᵢ² = Σ vᵢ²`. -/
theorem sum_sq_quarterTurn (v : Chan n → ℝ) : ∑ i, quarterTurn v i ^ 2 = ∑ i, v i ^ 2 := by
  simp only [Fintype.sum_prod_type, Fin.sum_univ_two]
  refine sum_congr rfl fun k _ => ?_
  simp [quarterTurn]
  ring

/-- Cauchy–Schwarz with a common bound `N` on both squared lengths. -/
lemma abs_sum_mul_le {u r : Chan n → ℝ} {N : ℝ} (hu : ∑ i, u i ^ 2 ≤ N)
    (hr : ∑ i, r i ^ 2 ≤ N) : |∑ i, u i * r i| ≤ N := by
  have hN : 0 ≤ N := (sum_nonneg fun i _ => sq_nonneg (u i)).trans hu
  refine abs_le_of_sq_le_sq ?_ hN
  calc (∑ i, u i * r i) ^ 2 ≤ (∑ i, u i ^ 2) * ∑ i, r i ^ 2 := sum_mul_sq_le_sq_mul_sq _ _ _
    _ ≤ N * N := mul_le_mul hu hr (sum_nonneg fun i _ => sq_nonneg (r i)) hN
    _ = N ^ 2 := (sq N).symm

example : |∑ i : Chan 1, (fun _ => (1 : ℝ)) i * (fun _ => (1 : ℝ)) i| ≤ 2 :=
  abs_sum_mul_le (by simp) (by simp)

/-- **No score exceeds `(2 + 1/√2) · 2n` in size**, `≈ 346` at width 128, whatever the weights. -/
theorem abs_score_le (θ : ParamIndex n → ℝ) (a b q : Fin 97) :
    |score θ a b q| ≤ (2 + 1 / √2) * (2 * n) := by
  set m := (down θ).mulVec fun k => silu (hidden θ a b k)
  have hq := sum_sq_rmsNorm_le (embed θ q)
  have h1 := abs_sum_mul_le (sum_sq_rmsNorm_le (embed θ a)) hq
  have h2 := abs_sum_mul_le ((sum_sq_quarterTurn _).le.trans (sum_sq_rmsNorm_le (embed θ b))) hq
  have h3 := abs_sum_mul_le (sum_sq_rmsNorm_le m) hq
  have hsplit : score θ a b q = ∑ i, rmsNorm (embed θ a) i * rmsNorm (embed θ q) i +
      ∑ i, quarterTurn (rmsNorm (embed θ b)) i * rmsNorm (embed θ q) i +
      1 / √2 * ∑ i, rmsNorm m i * rmsNorm (embed θ q) i := by
    simp only [score, state, start, Pi.add_apply, Pi.smul_apply, smul_eq_mul, add_mul,
      sum_add_distrib, mul_sum, mul_assoc, m]
  have hg : 0 ≤ 1 / √2 := by positivity
  rw [hsplit]
  refine (abs_add_three _ _ _).trans ?_
  rw [abs_mul, abs_of_nonneg hg]
  nlinarith [mul_le_mul_of_nonneg_left h3 hg]

/-- **A floor under the loss**: if every score is at most `M` in size, the cross-entropy at any
label is at least `log (1 + (m − 1) e^{−2M})`, `m` the number of classes. -/
theorem log_le_crossEntropy {ι : Type*} [Fintype ι] [DecidableEq ι] {z : ι → ℝ} {M : ℝ}
    (hz : ∀ q, |z q| ≤ M) (y : ι) :
    log (1 + (Fintype.card ι - 1) * exp (-(2 * M))) ≤ crossEntropy z y := by
  have : Nonempty ι := ⟨y⟩
  have hy := exp_pos (z y)
  have hone : (1 : ℝ) ≤ Fintype.card ι := by exact_mod_cast Fintype.card_pos_iff.mpr ⟨y⟩
  have ht : 0 < 1 + (Fintype.card ι - 1 : ℝ) * exp (-(2 * M)) := by
    nlinarith [exp_pos (-(2 * M))]
  have hrest : ∀ q ∈ univ.erase y, exp (z y) * exp (-(2 * M)) ≤ exp (z q) := by
    intro q _
    rw [← exp_add, exp_le_exp]
    linarith [(abs_le.mp (hz q)).1, (abs_le.mp (hz y)).2]
  have hcard : ((univ.erase y).card : ℝ) = Fintype.card ι - 1 := by
    rw [card_erase_of_mem (mem_univ y), card_univ, Nat.cast_pred Fintype.card_pos]
  have hsum := card_nsmul_le_sum (univ.erase y) (fun q => exp (z q)) _ hrest
  rw [nsmul_eq_mul, hcard] at hsum
  rw [crossEntropy, le_sub_iff_add_le, ← add_sum_erase univ (fun q => exp (z q)) (mem_univ y)]
  calc log (1 + (Fintype.card ι - 1) * exp (-(2 * M))) + z y
      = log ((1 + (Fintype.card ι - 1) * exp (-(2 * M))) * exp (z y)) := by
        rw [log_mul ht.ne' hy.ne', log_exp]
    _ ≤ log (exp (z y) + ∑ q ∈ univ.erase y, exp (z q)) :=
        log_le_log (by positivity) (by linarith)

example : log (1 + (Fintype.card (Fin 2) - 1) * exp (-(2 * 0))) ≤ crossEntropy ![(0 : ℝ), 0] 0 :=
  log_le_crossEntropy (fun q => by fin_cases q <;> simp) 0

/-- `2 · (2 + 1/√2) · 128 < 693.025`, from `√2 > 1.4142`. -/
lemma two_mul_score_bound_lt : 2 * ((2 + 1 / √2) * (2 * (64 : ℕ))) < (693.025 : ℝ) := by
  have hs : (1.4142 : ℝ) < √2 := (lt_sqrt (by norm_num)).mpr (by norm_num)
  have hinv : 1 / √2 < 1 / (1.4142 : ℝ) := one_div_lt_one_div_of_lt (by norm_num) hs
  push_cast
  nlinarith

/-- `e^{693.025} < 2.7182818286⁶⁹³ · 1.0255`, from `e < 2.7182818286` and `e^{0.025} < 1.0255`. -/
lemma exp_693_lt : exp 693.025 < (2.7182818286 : ℝ) ^ 693 * 1.0255 := by
  have hsplit : exp 693.025 = exp 1 ^ 693 * exp 0.025 := by
    rw [exp_one_pow, ← exp_add]
    norm_num
  have hsmall : exp 0.025 < 1.0255 := by
    have hb := Real.exp_bound (x := 0.025) (by norm_num [abs_of_pos]) (n := 2) (by norm_num)
    norm_num [Finset.sum_range_succ, Nat.factorial, abs_of_pos] at hb
    linarith [(abs_le.mp hb).2]
  rw [hsplit]
  have he : exp 1 ^ 693 < (2.7182818286 : ℝ) ^ 693 := by
    gcongr
    exact exp_one_lt_d9
  calc exp 1 ^ 693 * exp 0.025 < 2.7182818286 ^ 693 * exp 0.025 :=
        mul_lt_mul_of_pos_right he (exp_pos _)
    _ < 2.7182818286 ^ 693 * 1.0255 := mul_lt_mul_of_pos_left hsmall (by positivity)

set_option exponentiation.threshold 700 in
/-- The arithmetic: `1.001 · 10⁻²⁹⁹ < 96 / (2.7182818286⁶⁹³ · 1.0255)` and `10⁻²⁹⁹ < 1/2000`. -/
lemma numeric_floor :
    1.001 * (1 / 10 ^ 299) < 96 * (1 / ((2.7182818286 : ℝ) ^ 693 * 1.0255)) ∧
      1 / (10 : ℝ) ^ 299 < 1 / 2000 := by
  norm_num

/-- **The loss of every cell stays above `10⁻²⁹⁹`** at width 128: whatever the weights, the cell
and the label, the cross-entropy of the scores is above `10⁻²⁹⁹`. So the held-out loss, a mean of
such terms, never reaches 0. -/
theorem crossEntropy_score_gt (θ : ParamIndex 64 → ℝ) (a b y : Fin 97) :
    (10 : ℝ) ^ (-299 : ℤ) < crossEntropy (score θ a b) y := by
  refine lt_of_lt_of_le ?_ (log_le_crossEntropy (abs_score_le θ a b) y)
  have h2M := two_mul_score_bound_lt
  set M := (2 + 1 / √2) * (2 * ((64 : ℕ) : ℝ))
  set t := (Fintype.card (Fin 97) - 1 : ℝ) * exp (-(2 * M))
  set ε := (10 : ℝ) ^ (-299 : ℤ)
  have hε : ε = 1 / 10 ^ 299 := by simp [ε, zpow_neg, one_div]
  have hexp : exp (-693.025) ≤ exp (-(2 * M)) := exp_le_exp.mpr (by linarith)
  have hlow : 1 / ((2.7182818286 : ℝ) ^ 693 * 1.0255) < exp (-693.025) := by
    rw [exp_neg, ← one_div]
    exact one_div_lt_one_div_of_lt (exp_pos _) exp_693_lt
  have ht : 1.001 * ε < t := by
    have h96 : (Fintype.card (Fin 97) - 1 : ℝ) = 96 := by norm_num
    rw [hε]
    calc 1.001 * (1 / 10 ^ 299) < 96 * (1 / ((2.7182818286 : ℝ) ^ 693 * 1.0255)) :=
          numeric_floor.1
      _ < 96 * exp (-693.025) := mul_lt_mul_of_pos_left hlow (by norm_num)
      _ ≤ 96 * exp (-(2 * M)) := mul_le_mul_of_nonneg_left hexp (by norm_num)
      _ = t := by simp only [t, h96]
  have hεpos : 0 < ε := by rw [hε]; positivity
  have hε1 : ε < 1 / 2000 := by rw [hε]; exact numeric_floor.2
  have htpos : 0 < t := by linarith
  have hkey : ε * (1 + t) < t := by
    nlinarith [mul_lt_mul_of_pos_right ht (by linarith : (0 : ℝ) < 1 - ε),
      mul_lt_mul_of_pos_left hε1 hεpos]
  calc ε < t / (1 + t) := (lt_div_iff₀ (by linarith)).mpr hkey
    _ = 1 - (1 + t)⁻¹ := by field_simp; ring
    _ ≤ log (1 + t) := one_sub_inv_le_log_of_pos (by linarith)

end Transformer.DirichletClocks
