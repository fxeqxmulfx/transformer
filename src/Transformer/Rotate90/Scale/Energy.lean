module

public import Transformer.Rotate90.Scale.Trace

/-!
# Transfer the depth-256 residual calibration to arbitrary finite depth

Source: `experiments/rotate90_analytic/README.md`, “Residual multiplier at
fixed stack depth”. The reference multiplier at 256 blocks is `1/sqrt(512)`.

For frozen effective FFN contributions, preserve the mean square of their
combined output. Its unscaled value is the sum of their entire Gram matrix,
including correlations across layers and normalized skip propagation. The
unique nonnegative multiplier is the square root of the reference budget
divided by this measured energy. Constant energy per layer yields the standard law.
For uniformly aligned contributions, energy is instead quadratic in depth.

Calibration uses fixed traces, such as those from a pilot with fixed
parameters and a specified coefficient. A new coefficient changes the true
trace, so this energy rule alone does not imply unchanged loss, gradients or
time to reach a held-out score.
-/

@[expose] public section

open scoped BigOperators

namespace Transformer.Rotate90.Scale

open Landscape.Neural

variable {C I : Type*} [Fintype C] [Fintype I]

/-- Channel-averaged inner product of two transported branch contributions. -/
noncomputable def meanProduct (v w : C → ℝ) : ℝ := (∑ j, v j * w j) / Fintype.card C

/-- All cross-layer terms contribute to the combined residual energy,
including when `I` indexes the transported branches of a depth-sweep trace. -/
theorem meanSquare_sum_eq_gram (v : I → C → ℝ) :
    meanSquare (fun j => ∑ i, v i j) = ∑ i, ∑ k, meanProduct (v i) (v k) := by
  simp only [meanSquare, meanProduct, pow_two, Finset.sum_mul, Finset.mul_sum,
    ← Finset.sum_div]
  congr 1
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro i _
  rw [Finset.sum_comm]
  simp only [mul_comm]

/-- If all transported branch energies are `diag` and all distinct pairs
have mean product `cross`, the energy is linear plus a quadratic term.
The depth-sweep square-root law corresponds to a vanishing quadratic term. -/
theorem meanSquare_sum_of_uniform_gram (v : I → C → ℝ) (diag cross : ℝ)
    (hd : ∀ i, meanProduct (v i) (v i) = diag)
    (hc : ∀ i k, i ≠ k → meanProduct (v i) (v k) = cross) :
    meanSquare (fun j => ∑ i, v i j) =
      (Fintype.card I : ℝ) * (diag + ((Fintype.card I : ℝ) - 1) * cross) := by
  classical
  rw [meanSquare_sum_eq_gram]
  have hrow (i : I) :
      (∑ k, meanProduct (v i) (v k)) =
        (Fintype.card I : ℝ) * cross + (diag - cross) := by
    calc
      _ = ∑ k, (cross + if k = i then diag - cross else 0) := by
        apply Finset.sum_congr rfl
        intro k _
        by_cases hk : k = i
        · subst k
          simp [hd]
        · simp [hk, hc i k (Ne.symm hk)]
      _ = _ := by simp [Finset.sum_add_distrib]
  simp only [hrow, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  ring

/-- Reuse the squared response from depth 256 with its tested multiplier
`1/sqrt(512)`. Both unscaled energies are measured for frozen contributions. -/
noncomputable def depth256Gain (referenceEnergy energy : ℝ) : ℝ :=
  Real.sqrt (referenceEnergy / (512 * energy))

/-- At positive response energy, matching the reference budget determines the
unique nonnegative multiplier at any depth. The depth-256 budget is its energy
times the square of the experiment's multiplier. -/
theorem depth256Gain_eq_iff {referenceEnergy energy gain : ℝ}
    (hr : 0 ≤ referenceEnergy) (he : 0 < energy) (hg : 0 ≤ gain) :
    gain = depth256Gain referenceEnergy energy ↔ gain ^ 2 * energy = referenceEnergy / 512 := by
  have hd : 0 < (512 : ℝ) * energy := by positivity
  rw [depth256Gain, ← sq_eq_sq₀ hg (Real.sqrt_nonneg _),
    Real.sq_sqrt (div_nonneg hr hd.le)]
  rw [eq_div_iff hd.ne']
  constructor <;> intro h
  · apply (eq_div_iff (by norm_num : (512 : ℝ) ≠ 0)).2
    calc
      gain ^ 2 * energy * 512 = gain ^ 2 * (512 * energy) := by ring
      _ = referenceEnergy := h
  · calc
      gain ^ 2 * (512 * energy) = gain ^ 2 * energy * 512 := by ring
      _ = referenceEnergy / 512 * 512 := by rw [h]
      _ = referenceEnergy := by ring

/-- The calibrated multiplier preserves the mean-square size of the depth-256
FFN shift. Each response can include any finite collection of calibration rows
by indexing it over the product of rows and channels. -/
theorem depth256Gain_matches_response (reference target : C → ℝ)
    (ht : 0 < meanSquare target) :
    meanSquare (fun j => depth256Gain (meanSquare reference) (meanSquare target) * target j) =
      meanSquare reference / 512 := by
  rw [Rotate90.meanSquare_mul]
  exact (depth256Gain_eq_iff (meanSquare_nonneg reference) ht (Real.sqrt_nonneg _)).mp rfl

/-- The ordinary coefficient matches the depth-256 budget exactly when
unscaled energy per layer is conserved. The sweep's depth is positive. -/
theorem depth256Gain_eq_standard_iff {depth : ℕ} {referenceEnergy energy : ℝ}
    (hdepth : 0 < depth) (hr : 0 ≤ referenceEnergy) (he : 0 < energy) :
    depth256Gain referenceEnergy energy = 1 / Real.sqrt (2 * (depth : ℝ)) ↔
      energy / (depth : ℝ) = referenceEnergy / 256 := by
  have hl : 0 < (depth : ℝ) := by exact_mod_cast hdepth
  have htwo : 0 < 2 * (depth : ℝ) := by positivity
  have hs : (1 / Real.sqrt (2 * (depth : ℝ))) ^ 2 = 1 / (2 * (depth : ℝ)) := by
    rw [div_pow, Real.sq_sqrt htwo.le]
    norm_num
  rw [eq_comm, depth256Gain_eq_iff hr he (by positivity), hs]
  constructor <;> intro h <;> field_simp [hl.ne'] at h ⊢ <;> nlinarith only [h]

/-- An affine energy model yields a smooth shifted depth law. The offset is
the intercept divided by the slope of the unscaled energy, in units of
layers. Depth 256 retains its original calibration for every positive offset. -/
theorem depth256Gain_of_affine_energy {slope : ℝ} (hslope : 0 < slope)
    (depth : ℕ) (offset : ℝ) :
    depth256Gain (slope * (256 + offset)) (slope * ((depth : ℝ) + offset)) =
      Real.sqrt ((256 + offset) / (512 * ((depth : ℝ) + offset))) := by
  unfold depth256Gain
  congr 1
  rw [show 512 * (slope * ((depth : ℝ) + offset)) =
    slope * (512 * ((depth : ℝ) + offset)) by ring,
    mul_div_mul_left _ _ hslope.ne']

example :
    meanSquare (fun j : Fin 2 => ∑ i : Fin 2, if i = j then (1 : ℝ) else 0) = 1 := by
  simpa using meanSquare_sum_of_uniform_gram
    (fun i j : Fin 2 => if i = j then (1 : ℝ) else 0) (1 / 2) 0
    (by intro i; fin_cases i <;> norm_num [meanProduct, Fin.sum_univ_two])
    (by
      intro i k hik
      fin_cases i <;> fin_cases k <;>
        first
          | exact (hik rfl).elim
          | norm_num [meanProduct, Fin.sum_univ_two])

example : (1 : ℝ) = depth256Gain 512 1 ↔ (1 : ℝ) ^ 2 * 1 = 512 / 512 :=
  depth256Gain_eq_iff (by norm_num) (by norm_num) (by norm_num)

example :
    meanSquare (fun _ : Fin 2 => depth256Gain 1 1 * 1) = 1 / 512 := by
  have h : meanSquare (fun _ : Fin 2 => (1 : ℝ)) = 1 := by
    norm_num [meanSquare, Fin.sum_univ_two]
  simpa [h] using depth256Gain_matches_response
    (fun _ : Fin 2 => 1) (fun _ : Fin 2 => 1) (by rw [h]; norm_num)

example : depth256Gain 128 32 = 1 / Real.sqrt (2 * (64 : ℝ)) := by
  apply (depth256Gain_eq_standard_iff (depth := 64) (by decide)
    (by norm_num) (by norm_num)).mpr
  norm_num

example : depth256Gain (2 * (256 + 64)) (2 * (16 + 64)) =
    Real.sqrt ((256 + 64) / (512 * (16 + 64))) := by
  simpa using depth256Gain_of_affine_energy (slope := 2) (by norm_num) 16 64

end Transformer.Rotate90.Scale
