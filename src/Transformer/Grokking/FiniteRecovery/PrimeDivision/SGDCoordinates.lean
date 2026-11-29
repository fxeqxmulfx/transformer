module

public import Transformer.Grokking.FiniteRecovery.PrimeDivision.BatchReadout
public import Transformer.Grokking.FiniteRecovery.PrimeDivision.BatchMoments
import Transformer.GRH
import Mathlib.LinearAlgebra.FiniteDimensional.Lemmas

/-!
# Common quotient coordinates for unit-step gradient descent

The character table diagonalizes the error step simultaneously for every
batch. The coordinate multiplier is one minus 96 times the empirical mass.
-/

public section

open Filter Finset Matrix
open scoped InnerProductSpace Topology

namespace Transformer.Grokking.FiniteRecovery

local notation "Units97" => (ZMod 97)ˣ
local notation "Characters97" => MulChar (ZMod 97) ℂ
local notation "Weights97" => EuclideanSpace ℂ Characters97
local notation "Values97" => EuclideanSpace ℂ Units97

local instance : Fact (Nat.Prime 97) := ⟨by decide⟩

private theorem bijective_characterTable97_toEuclideanLin :
    Function.Bijective (Matrix.toEuclideanLin characterTable97) := by
  let T := Matrix.toEuclideanLin characterTable97
  have hs : Function.Surjective T := by
    intro v
    obtain ⟨w, hw⟩ := exists_unitCharacterCoefficients97 (fun q => v q)
    refine ⟨WithLp.toLp 2 w, ?_⟩
    ext q
    simpa only [T, Matrix.toLpLin_apply, WithLp.ofLp_toLp, Matrix.mulVec, dotProduct,
      characterTable97] using hw q
  have hd : Module.finrank ℂ Weights97 = Module.finrank ℂ Values97 := by
    rw [finrank_euclideanSpace, finrank_euclideanSpace, FlatSpectrum.card_mulChar, ZMod.card_units]
  exact ⟨(LinearMap.injective_iff_surjective_of_finrank_eq_finrank (f := T) hd).mpr hs, hs⟩

/-- The invertible map from character coefficients to their values on the unit quotients. -/
noncomputable def primeDivisionValueEquiv97 : Weights97 ≃L[ℂ] Values97 :=
  (LinearEquiv.ofBijective (Matrix.toEuclideanLin characterTable97)
    bijective_characterTable97_toEuclideanLin).toContinuousLinearEquiv

/-- The quotient transform scales squared Euclidean norms by exactly 96. -/
theorem norm_sq_primeDivisionValueEquiv97 (w : Weights97) :
    ‖primeDivisionValueEquiv97 w‖ ^ 2 = 96 * ‖w‖ ^ 2 := by
  let T := Matrix.toEuclideanLin characterTable97
  have hI : (Matrix.diagonal fun _ : Units97 => (96 : ℂ)) =
      (96 : ℂ) • (1 : Matrix Units97 Units97 ℂ) := by
    ext q r
    by_cases h : q = r <;> simp [h]
  have hright (v : Values97) : T (LinearMap.adjoint T v) = (96 : ℂ) • v := by
    have h := congrArg (fun M : Matrix Units97 Units97 ℂ => Matrix.toEuclideanLin M v)
      characterTable97_mul_conjTranspose
    change Matrix.toEuclideanLin (characterTable97 * characterTable97ᴴ) v =
      Matrix.toEuclideanLin (Matrix.diagonal fun _ : Units97 => (96 : ℂ)) v at h
    rw [Matrix.toLpLin_mul 2 2 2, LinearMap.comp_apply,
      Matrix.toEuclideanLin_conjTranspose_eq_adjoint, hI, map_smul, LinearMap.smul_apply,
      Matrix.toLpLin_one, LinearMap.id_apply] at h
    exact h
  have hleft : LinearMap.adjoint T (T w) = (96 : ℂ) • w := by
    apply bijective_characterTable97_toEuclideanLin.injective
    change T (LinearMap.adjoint T (T w)) = T ((96 : ℂ) • w)
    rw [hright, map_smul]
  change ‖T w‖ ^ 2 = _
  have h := LinearMap.adjoint_inner_left T w (T w)
  rw [hleft, inner_smul_left] at h
  simp [Complex.conj_ofNat] at h
  have hc : Complex.ofReal (96 * ‖w‖ ^ 2) = Complex.ofReal (‖T w‖ ^ 2) := by
    simpa only [Complex.ofReal_mul, Complex.ofReal_ofNat, Complex.ofReal_pow] using h
  exact (Complex.ofReal_inj.mp hc).symm

private theorem characterTable97_mul_gram {m : ℕ} (batch : Fin m → Units97) :
    characterTable97 * primeDivisionBatchGram97 batch =
      Matrix.diagonal (fun q => (↑(96 * primeDivisionBatchFrequency97 batch q) : ℂ)) *
        characterTable97 := by
  rw [primeDivisionBatchGram97, characterFrequencyGram97, ← Matrix.mul_assoc,
    ← Matrix.mul_assoc, characterTable97_mul_conjTranspose, Matrix.diagonal_mul_diagonal]
  simp only [Complex.ofReal_mul, Complex.ofReal_ofNat]

/-- Every batch multiplies each value error by its own real scalar. -/
theorem primeDivisionValueEquiv97_batchStep {m : ℕ} (batch : Fin m → Units97)
    (wStar w : Weights97) (q : Units97) :
    primeDivisionValueEquiv97 (primeDivisionBatchStep97 batch wStar w - wStar) q =
      ((1 - 96 * primeDivisionBatchFrequency97 batch q : ℝ) : ℂ) *
        primeDivisionValueEquiv97 (w - wStar) q := by
  let T := Matrix.toEuclideanLin characterTable97
  let G := Matrix.toEuclideanLin (primeDivisionBatchGram97 batch)
  let D := Matrix.diagonal (fun q => (↑(96 * primeDivisionBatchFrequency97 batch q) : ℂ))
  change T (primeDivisionBatchStep97 batch wStar w - wStar) q =
    _ * T (w - wStar) q
  have he : primeDivisionBatchStep97 batch wStar w - wStar = (w - wStar) - G (w - wStar) := by
    rw [primeDivisionBatchStep97]
    dsimp [G]
    abel
  have hmul (u : Weights97) : T (G u) q = D q q * T u q := by
    have h := congrArg (fun M : Matrix Units97 Characters97 ℂ => Matrix.toEuclideanLin M u)
      (characterTable97_mul_gram batch)
    change Matrix.toEuclideanLin (characterTable97 * primeDivisionBatchGram97 batch) u =
      Matrix.toEuclideanLin (D * characterTable97) u at h
    rw [Matrix.toLpLin_mul 2 2 2, Matrix.toLpLin_mul 2 2 2] at h
    simpa only [LinearMap.comp_apply, T, G, D, Matrix.toLpLin_apply, WithLp.ofLp_toLp,
      Matrix.mulVec_diagonal, Matrix.diagonal_apply_eq] using congrArg (fun a : Values97 => a q) h
  rw [he, map_sub]
  change T (w - wStar) q - T (G (w - wStar)) q = _
  rw [hmul, Complex.ofReal_sub, Complex.ofReal_one]
  simp only [D, Matrix.diagonal_apply_eq]
  ring

/-- A fresh batch is used at every iteration, with unit step on the batch loss. -/
noncomputable def primeDivisionSGD97 {m : ℕ} (batches : ℕ → Fin m → Units97)
    (wStar w₀ : Weights97) : ℕ → Weights97
  | 0 => w₀
  | t + 1 => primeDivisionBatchStep97 (batches t) wStar (primeDivisionSGD97 batches wStar w₀ t)

/-- The squared error in each quotient coordinate is a product of squared multipliers. -/
theorem sq_norm_primeDivisionSGD97_value_sub {m : ℕ} (batches : ℕ → Fin m → Units97)
    (wStar w₀ : Weights97) (q : Units97) (t : ℕ) :
    ‖primeDivisionValueEquiv97 (primeDivisionSGD97 batches wStar w₀ t - wStar) q‖ ^ 2 =
      (∏ i ∈ Finset.range t, (1 - 96 * primeDivisionBatchFrequency97 (batches i) q) ^ 2) *
        ‖primeDivisionValueEquiv97 (w₀ - wStar) q‖ ^ 2 := by
  induction t with
  | zero => simp [primeDivisionSGD97]
  | succ t ih =>
    rw [primeDivisionSGD97, primeDivisionValueEquiv97_batchStep, norm_mul, mul_pow, ih,
      Finset.prod_range_succ, Complex.norm_real, Real.norm_eq_abs, sq_abs]
    ring

/-- Under GRH all class probabilities tend to 1/96, so with at least 96 draws
per fresh batch the mean-square multipliers are bounded strictly below one. -/
theorem eventually_primeDivisionBatchSecondMoment97_le_of_grh (grh : DirichletLZerosOnLine)
    {m : ℕ} (hm : 96 ≤ m) :
    ∀ᶠ x : ℝ in atTop, ∀ b q : Units97,
      primeDivisionBatchSecondMoment97 m (primeDivisionFrequency97 b q x) ≤ 999 / 1000 := by
  filter_upwards [eventually_primeDivisionRelativeError97_lt_of_grh grh
    (show (0 : ℝ) < 1 / 1000 by norm_num)] with x hx b q
  let p := primeDivisionFrequency97 b q x
  have h : |96 * p - 1| ≤ 1 / 1000 := (abs_primeDivisionFrequency97_le b q x).trans (hx b).le
  have hp : 0 ≤ p := by dsimp [p, primeDivisionFrequency97]; positivity
  have hm' : (96 : ℝ) ≤ m := by exact_mod_cast hm
  have hsq : (1 - 96 * p) ^ 2 ≤ (1 / 1000 : ℝ) ^ 2 := by
    rw [← sq_abs]
    exact (sq_le_sq₀ (abs_nonneg _) (by norm_num)).mpr (by simpa only [abs_sub_comm] using h)
  have hp' : 96 * p ≤ 1001 / 1000 := by linarith only [(abs_le.mp h).2]
  have h₁ : 96 * (1 - p) ≤ 95001 / 1000 := by linarith only [(abs_le.mp h).1]
  have hv : 96 ^ 2 * p * (1 - p) ≤ (1001 / 1000 : ℝ) * (95001 / 1000) := by
    calc
      _ = (96 * (1 - p)) * (96 * p) := by ring
      _ ≤ _ := mul_le_mul h₁ hp' (by positivity) (by norm_num) |>.trans_eq (mul_comm _ _)
  have hterm : 96 ^ 2 * p * (1 - p) / m ≤
      ((1001 / 1000 : ℝ) * (95001 / 1000)) / 96 :=
    (div_le_div_of_nonneg_right hv (by positivity)).trans
      (div_le_div_of_nonneg_left (by norm_num) (by norm_num) hm')
  dsimp only [primeDivisionBatchSecondMoment97]
  linarith only [hsq, hterm]

/-- A batch of at most 95 draws cannot strictly contract all class coordinates
in mean square, for any probability law on the 96 unit quotients. -/
theorem exists_primeDivisionBatchSecondMoment97_ge_one {m : ℕ} (hm : 0 < m)
    (hm' : m ≤ 95) (p : Units97 → ℝ) (hp : ∑ q, p q = 1) :
    ∃ q : Units97, 1 ≤ primeDivisionBatchSecondMoment97 m (p q) := by
  obtain ⟨q, hq⟩ : ∃ q : Units97, 1 / 96 ≤ p q := by
    by_contra! h
    have ht := Finset.sum_lt_sum_of_nonempty (s := Finset.univ) Finset.univ_nonempty
      (fun q _ => h q)
    simp only [hp, Finset.sum_const, Finset.card_univ, ZMod.card_units, nsmul_eq_mul] at ht
    norm_num at ht
  refine ⟨q, ?_⟩
  have hm₀ : (0 : ℝ) < m := by exact_mod_cast hm
  have hm₉ : (m : ℝ) ≤ 95 := by exact_mod_cast hm'
  have hm₁ : (1 : ℝ) ≤ m := by exact_mod_cast hm
  rw [primeDivisionBatchSecondMoment97, add_comm, ← sub_le_iff_le_add, le_div_iff₀ hm₀]
  have hg : 0 ≤ (96 * p q) * (95 - m + ((m : ℝ) - 1) * (96 * p q - 1)) :=
    mul_nonneg (by linarith) (add_nonneg (by linarith)
      (mul_nonneg (by linarith) (by linarith)))
  nlinarith only [hg]

example := eventually_primeDivisionBatchSecondMoment97_le_of_grh
  Transformer.GRH.LFunction_eq_zero_re (m := 96) (by decide)
example := exists_primeDivisionBatchSecondMoment97_ge_one (m := 95) (by decide) (by decide)
  (fun _ => 1 / 96) (by rw [Finset.sum_const, Finset.card_univ, ZMod.card_units]; norm_num)

end Transformer.Grokking.FiniteRecovery
