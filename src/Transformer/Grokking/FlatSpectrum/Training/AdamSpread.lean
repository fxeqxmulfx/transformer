module

public import Transformer.Grokking.FlatSpectrum.Training.AdamPenalty

/-!
# Spreading a factorization thin

Source: `review/flat_spectrum.md`, item WD17, statement 3. The penalty `h` of AdamW
(`adamPenalty`) exceeds the weight decay `λ t²/2` by a cubic, so it can be brought down to the
weight decay by spreading a factor thin. `spread j U` has `j²` copies of every column of `U`,
each scaled by `1/j`:

* it keeps the product: `spread j U (spread j V)ᴴ = U Vᴴ` for `j ≠ 0` (`spread_mul_spread`);
* it lies in the box `λ|·| < 1` for all large `j` (`eventually_inBox_spread`);
* its penalty tends to the weight decay `λ ½ ‖U‖²` (`tendsto_matrixPenalty_spread`), since
  `j² h(s/j) → λ s²/2` for every coordinate `s` (`tendsto_sq_mul_adamPenalty`).
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.Training

open Matrix Filter Topology

variable {m n : Type*} [Fintype m] [Fintype n] {lam : ℝ} {r : ℕ}

/-- `j²` copies of every column of `U`, each scaled by `1/j`. -/
noncomputable def spread (j : ℕ) (U : Matrix m (Fin r) ℂ) : Matrix m (Fin (j ^ 2 * r)) ℂ :=
  Matrix.of fun i c => Complex.ofReal ((j : ℝ)⁻¹) * U i (finProdFinEquiv.symm c).2

/-- A sum over the columns of a spread factor counts each column of the factor `j²` times. -/
lemma sum_spreadIndex {M : Type*} [AddCommMonoid M] (j : ℕ) (G : Fin r → M) :
    ∑ c : Fin (j ^ 2 * r), G (finProdFinEquiv.symm c).2 = (j ^ 2) • ∑ x, G x := by
  rw [finProdFinEquiv.symm.sum_comp (fun p => G p.2), Fintype.sum_prod_type]
  simp

omit [Fintype m] [Fintype n] in
/-- **Spreading keeps the product**: `spread j U (spread j V)ᴴ = U Vᴴ` for `j ≠ 0`. -/
theorem spread_mul_spread {j : ℕ} (hj : j ≠ 0) (U : Matrix m (Fin r) ℂ)
    (V : Matrix n (Fin r) ℂ) : spread j U * (spread j V)ᴴ = U * Vᴴ := by
  ext i i'
  have h (c : Fin (j ^ 2 * r)) : spread j U i c * (spread j V)ᴴ c i' =
      Complex.ofReal (((j : ℝ) ^ 2)⁻¹) * (U i (finProdFinEquiv.symm c).2 *
        star (V i' (finProdFinEquiv.symm c).2)) := by
    simp only [spread, of_apply, conjTranspose_apply, star_mul', Complex.star_def,
      Complex.conj_ofReal]
    push_cast; ring
  simp only [Matrix.mul_apply]
  rw [Finset.sum_congr rfl fun c _ => h c, sum_spreadIndex j (fun x =>
    Complex.ofReal (((j : ℝ) ^ 2)⁻¹) * (U i x * star (V i' x))), nsmul_eq_mul, ← Finset.mul_sum]
  have hj' : ((j : ℂ)) ≠ 0 := Nat.cast_ne_zero.mpr hj
  simp only [conjTranspose_apply]
  push_cast
  field_simp

example := spread_mul_spread (j := 2) two_ne_zero (1 : Matrix (Fin 2) (Fin 2) ℂ)
  (1 : Matrix (Fin 2) (Fin 2) ℂ)

/-- The penalty of a spread factor, coordinate by coordinate. -/
lemma matrixPenalty_spread (j : ℕ) (U : Matrix m (Fin r) ℂ) :
    matrixPenalty lam (spread j U) = ∑ i, ∑ x, ((j : ℝ) ^ 2 * adamPenalty lam ((U i x).re / j) +
      (j : ℝ) ^ 2 * adamPenalty lam ((U i x).im / j)) := by
  simp only [matrixPenalty, spread, of_apply, Complex.re_ofReal_mul, Complex.im_ofReal_mul]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [sum_spreadIndex j (fun x => adamPenalty lam ((j : ℝ)⁻¹ * (U i x).re) +
    adamPenalty lam ((j : ℝ)⁻¹ * (U i x).im)), nsmul_eq_mul, Finset.mul_sum]
  push_cast
  refine Finset.sum_congr rfl fun x _ => ?_
  rw [inv_mul_eq_div, inv_mul_eq_div]
  ring

/-- **A spread factor lies in the box for all large `j`.** -/
theorem eventually_inBox_spread (lam : ℝ) (U : Matrix m (Fin r) ℂ) :
    ∀ᶠ j : ℕ in atTop, InBox lam (spread j U) := by
  have small (s : ℝ) : ∀ᶠ j : ℕ in atTop, lam * |(j : ℝ)⁻¹ * s| < 1 := by
    filter_upwards [(tendsto_const_div_atTop_nhds_zero_nat (lam * |s|)).eventually
      (gt_mem_nhds one_pos)] with j hj
    have e : lam * |(j : ℝ)⁻¹ * s| = lam * |s| / j := by
      rw [abs_mul, abs_inv, Nat.abs_cast]; ring
    rwa [e]
  have hall : ∀ᶠ j : ℕ in atTop, ∀ i x, lam * |(j : ℝ)⁻¹ * (U i x).re| < 1 ∧
      lam * |(j : ℝ)⁻¹ * (U i x).im| < 1 := by
    simp only [eventually_all, eventually_and]
    exact fun i x => ⟨small _, small _⟩
  filter_upwards [hall] with j hj i c
  simpa [spread, Complex.re_ofReal_mul, Complex.im_ofReal_mul] using
    hj i (finProdFinEquiv.symm c).2

/-- **The penalty of one coordinate, spread**: `j² h(s/j) → λ s²/2` as `j → ∞`. -/
theorem tendsto_sq_mul_adamPenalty (hlam : 0 < lam) (s : ℝ) :
    Tendsto (fun j : ℕ => (j : ℝ) ^ 2 * adamPenalty lam (s / j)) atTop
      (𝓝 (lam * s ^ 2 / 2)) := by
  have hup : Tendsto (fun j : ℕ => lam * s ^ 2 / 2 + lam ^ 2 * |s| ^ 3 / ((j : ℝ) - lam * |s|))
      atTop (𝓝 (lam * s ^ 2 / 2)) := by
    have := (tendsto_const_nhds (x := lam ^ 2 * |s| ^ 3)).div_atTop
      (tendsto_atTop_add_const_right _ (-(lam * |s|)) tendsto_natCast_atTop_atTop)
    simpa [sub_eq_add_neg] using (tendsto_const_nhds (x := lam * s ^ 2 / 2)).add this
  have hev := tendsto_natCast_atTop_atTop.eventually_gt_atTop (lam * |s|)
  have hc : 0 ≤ lam * |s| := mul_nonneg hlam.le (abs_nonneg s)
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hup ?_ ?_
  all_goals
    filter_upwards [hev] with j hj
    have hj0 : (0 : ℝ) < j := hc.trans_lt hj
    have ht : lam * |s / j| < 1 := by
      rw [abs_div, Nat.abs_cast, mul_div_assoc', div_lt_one hj0]; exact hj
  · have h1 := adamPenalty_lower hlam ht
    have h2 : 0 ≤ lam ^ 2 * |s / j| ^ 3 / 3 := by positivity
    calc lam * s ^ 2 / 2 = (j : ℝ) ^ 2 * (lam * (s / j) ^ 2 / 2) := by field_simp
      _ ≤ (j : ℝ) ^ 2 * adamPenalty lam (s / j) := by gcongr; linarith
  · have h1 := adamPenalty_le hlam ht
    have hd : (0 : ℝ) < j - lam * |s| := by linarith
    calc (j : ℝ) ^ 2 * adamPenalty lam (s / j)
        ≤ (j : ℝ) ^ 2 * (lam * (s / j) ^ 2 / 2 + lam ^ 2 * |s / j| ^ 3 / (1 - lam * |s / j|)) := by
          gcongr
      _ = lam * s ^ 2 / 2 + lam ^ 2 * |s| ^ 3 / ((j : ℝ) - lam * |s|) := by
          rw [abs_div, Nat.abs_cast]
          field_simp

example := tendsto_sq_mul_adamPenalty (lam := 1) one_pos 3

/-- **The penalty of a spread factor tends to its weight decay** `λ ½ ‖U‖²`. -/
theorem tendsto_matrixPenalty_spread (hlam : 0 < lam) (U : Matrix m (Fin r) ℂ) :
    Tendsto (fun j => matrixPenalty lam (spread j U)) atTop (𝓝 (lam * frobeniusSq U / 2)) := by
  have e : lam * frobeniusSq U / 2 =
      ∑ i, ∑ x, (lam * (U i x).re ^ 2 / 2 + lam * (U i x).im ^ 2 / 2) := by
    rw [frobeniusSq, Finset.mul_sum, Finset.sum_div]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Finset.mul_sum, Finset.sum_div]
    refine Finset.sum_congr rfl fun x _ => ?_
    rw [Complex.sq_norm, Complex.normSq_apply]
    ring
  rw [e]
  simp only [matrixPenalty_spread]
  exact tendsto_finsetSum _ fun i _ => tendsto_finsetSum _ fun x _ =>
    (tendsto_sq_mul_adamPenalty hlam _).add (tendsto_sq_mul_adamPenalty hlam _)

example := tendsto_matrixPenalty_spread (lam := 1) one_pos (1 : Matrix (Fin 2) (Fin 2) ℂ)

end Transformer.Grokking.FlatSpectrum.Training
