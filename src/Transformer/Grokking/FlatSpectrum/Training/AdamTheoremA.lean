module

public import Transformer.Grokking.FlatSpectrum.Training.AdamNearMin
public import Transformer.Grokking.FlatSpectrum.Training.SeenCells

/-!
# Theorem A for the near-minimizers of the penalized loss of AdamW

Source: `review/flat_spectrum.md`, Theorem A and item WD18 (added). A near-minimizer of the
penalized loss `L(U Vᴴ) + ε Σ h` (`IsAdamNearMin`) satisfies the inequality of WD2 up to `η`, with
the weight decay `ε λ` (`IsAdamNearMin.add_nuclearNorm_le`). So the theorems of WD7 and XE7 hold
for it, with an error `η/(ε λ)`:

* For the squared loss on `Ω`, `‖U Vᴴ‖_S1 ≤ ‖X'‖_S1 + η/(ε λ)` for every `X'` equal to `K` on
  `Ω` (`IsAdamNearMin.nuclearNorm_le`).
* **Theorem A**: if `K` is not a minimum of M from `Ω`, some `δ > 0` has
  `‖U Vᴴ‖_S1 + δ ≤ ‖K‖_S1` for every near-minimizer within `ε λ δ`, for every `ε, λ > 0` and
  every width (`exists_isAdamNearMin_nuclearNorm_add_le`). This holds for a square kernel with
  equal singular values and no zero entry on a proper `Ω`
  (`exists_isAdamNearMin_nuclearNorm_add_le_of_singularValues_eq`), and for a flat kernel of any
  shape with a nonzero unseen cell (`IsFlat.exists_isAdamNearMin_nuclearNorm_add_le`).
* For a loss that reads only the cells of `Ω`, the cross-entropy with probes that vanish off `Ω`
  among them, the product is a minimum of M from its own values up to `η/(ε λ)`
  (`IsAdamNearMin.nuclearNorm_le_of_seen`), and a product `t K` has `|t| δ ≤ η/(ε λ)`
  (`exists_abs_mul_le_of_isAdamNearMin`).
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.Training

open Matrix

variable {m n k : Type*} [Fintype m] [Fintype n] [Fintype k] [DecidableEq n]
  {Ω : Set (m × n)} {K : Matrix m n ℂ} {L : Matrix m n ℂ → ℝ} {eps lam eta : ℝ}
  {U : Matrix m k ℂ} {V : Matrix n k ℂ}

/-- **A near-minimizer has at most the nuclear norm of every exact fit, up to `η/(ε λ)`**
(`review/flat_spectrum.md`, items WD7 and WD18), for the squared loss on `Ω`. -/
theorem IsAdamNearMin.nuclearNorm_le (hlam : 0 < lam) (heps : 0 < eps)
    (h : IsAdamNearMin (fitLoss Ω K) eps lam eta U V) {X' : Matrix m n ℂ}
    (hX' : ∀ ij ∈ Ω, X' ij.1 ij.2 = K ij.1 ij.2) :
    nuclearNorm (U * Vᴴ) ≤ nuclearNorm X' + eta / (eps * lam) := by
  have h1 := h.add_nuclearNorm_le hlam heps X'
  rw [fitLoss_eq_zero_iff.mpr hX', zero_add] at h1
  have h2 := fitLoss_nonneg Ω K (U * Vᴴ)
  have key : nuclearNorm (U * Vᴴ) - nuclearNorm X' ≤ eta / (eps * lam) := by
    rw [le_div_iff₀ (mul_pos heps hlam)]
    linear_combination h1 + h2
  linarith

/-- The zero fit of the kernel `0` against the exact fit `0`. -/
example := (isAdamNearMin_zero (L := fitLoss (Set.univ : Set (Fin 1 × Fin 1)) 0) (k := Fin 1)
  (lam := 1) (eps := 1) (eta := 0) one_pos zero_le_one le_rfl fun X => by
    simpa [fitLoss_eq_zero_iff.mpr (fun _ _ => rfl)] using
      add_nonneg (fitLoss_nonneg _ _ X) (nuclearNorm_nonneg X)).nuclearNorm_le
  one_pos one_pos (X' := 0) fun _ _ => rfl

/-- **Theorem A for the near-minimizers of the penalized loss** (`review/flat_spectrum.md`,
Theorem A and item WD18): if `K` is not a minimum of M from `Ω`, some `δ > 0` has
`‖U Vᴴ‖_S1 + δ ≤ ‖K‖_S1` for every near-minimizer within `ε λ δ` of the squared loss on `Ω`,
for every `ε, λ > 0` and every width. -/
theorem exists_isAdamNearMin_nuclearNorm_add_le
    (h : ¬ IsMinOn nuclearNorm {X | ∀ ij ∈ Ω, X ij.1 ij.2 = K ij.1 ij.2} K) :
    ∃ δ : ℝ, 0 < δ ∧ ∀ (eps lam : ℝ), 0 < eps → 0 < lam → ∀ (r : ℕ) (U : Matrix m (Fin r) ℂ)
      (V : Matrix n (Fin r) ℂ), IsAdamNearMin (fitLoss Ω K) eps lam (eps * lam * δ) U V →
        nuclearNorm (U * Vᴴ) + δ ≤ nuclearNorm K := by
  rw [isMinOn_iff] at h
  push Not at h
  obtain ⟨X', hX', hlt⟩ := h
  refine ⟨(nuclearNorm K - nuclearNorm X') / 2, by linarith, fun eps lam heps hlam r U V hmin => ?_⟩
  have h1 := hmin.nuclearNorm_le hlam heps hX'
  rw [mul_comm, mul_div_assoc, div_self (mul_pos heps hlam).ne', mul_one] at h1
  linarith

/-- With no cell seen, near-minimizers stay below the `a³ + a b` kernel for `p = 3`. -/
example := exists_isAdamNearMin_nuclearNorm_add_le
  (not_isMinOn_of_singularValues_eq (singularValues_cubicKernel 3)
    (fun a b => norm_ne_zero_iff.mp (by simp [cubicKernel, taskKernel]))
    (Set.empty_ne_univ (α := ZMod 3 × ZMod 3)))

omit [Fintype m] in
/-- **Theorem A for the near-minimizers, a square flat kernel** (`review/flat_spectrum.md`,
Theorem A and item WD18): if the singular values of a square `K` are all equal, no entry
vanishes and `Ω` is proper, some `δ > 0` has `‖U Vᴴ‖_S1 + δ ≤ ‖K‖_S1` for every near-minimizer
within `ε λ δ`, for every `ε, λ > 0` and every width. -/
theorem exists_isAdamNearMin_nuclearNorm_add_le_of_singularValues_eq
    {K : Matrix n n ℂ} {c : ℝ} (h : ∀ i, singularValues K i = c) (hK : ∀ i j, K i j ≠ 0)
    {Ω : Set (n × n)} (hΩ : Ω ≠ Set.univ) :
    ∃ δ : ℝ, 0 < δ ∧ ∀ (eps lam : ℝ), 0 < eps → 0 < lam → ∀ (r : ℕ) (U V : Matrix n (Fin r) ℂ),
      IsAdamNearMin (fitLoss Ω K) eps lam (eps * lam * δ) U V →
        nuclearNorm (U * Vᴴ) + δ ≤ nuclearNorm K :=
  exists_isAdamNearMin_nuclearNorm_add_le (not_isMinOn_of_singularValues_eq h hK hΩ)

example := exists_isAdamNearMin_nuclearNorm_add_le_of_singularValues_eq
  (singularValues_cubicKernel 3)
  (fun a b => norm_ne_zero_iff.mp (by simp [cubicKernel, taskKernel]))
  (Set.empty_ne_univ (α := ZMod 3 × ZMod 3))

/-- **A near-minimizer is a minimum of M from its own values up to `η/(ε λ)`**
(`review/flat_spectrum.md`, items XE7 and WD18), for a loss that reads only the cells of `Ω`. -/
theorem IsAdamNearMin.nuclearNorm_le_of_seen
    (hL : ∀ X Y : Matrix m n ℂ, (∀ ij ∈ Ω, X ij.1 ij.2 = Y ij.1 ij.2) → L X = L Y)
    (hlam : 0 < lam) (heps : 0 < eps) (h : IsAdamNearMin L eps lam eta U V) {Y : Matrix m n ℂ}
    (hY : ∀ ij ∈ Ω, Y ij.1 ij.2 = (U * Vᴴ) ij.1 ij.2) :
    nuclearNorm (U * Vᴴ) ≤ nuclearNorm Y + eta / (eps * lam) := by
  have h1 := h.add_nuclearNorm_le hlam heps Y
  rw [hL Y (U * Vᴴ) hY] at h1
  have key : nuclearNorm (U * Vᴴ) - nuclearNorm Y ≤ eta / (eps * lam) := by
    rw [le_div_iff₀ (mul_pos heps hlam)]
    linear_combination h1
  linarith

example := (isAdamNearMin_zero (L := fitLoss (Set.univ : Set (Fin 1 × Fin 1)) 0) (k := Fin 1)
  (lam := 1) (eps := 1) (eta := 0) one_pos zero_le_one le_rfl fun X => by
    simpa [fitLoss_eq_zero_iff.mpr (fun _ _ => rfl)] using
      add_nonneg (fitLoss_nonneg _ _ X) (nuclearNorm_nonneg X)).nuclearNorm_le_of_seen
  (fun _ _ h => fitLoss_eq_of_seen 0 h) one_pos one_pos (Y := 0) fun _ _ => by simp

/-- **No near-minimizer is a large multiple of a kernel that M does not return**
(`review/flat_spectrum.md`, items XE7 and WD18): if `K` is not a minimum of M from `Ω`, some
`δ > 0` has `|t| δ ≤ η/(ε λ)` whenever a near-minimizer of a loss that reads only the cells of
`Ω` has the product `t K`. -/
theorem exists_abs_mul_le_of_isAdamNearMin
    (hK : ¬ IsMinOn nuclearNorm {X | ∀ ij ∈ Ω, X ij.1 ij.2 = K ij.1 ij.2} K) :
    ∃ δ : ℝ, 0 < δ ∧ ∀ (L : Matrix m n ℂ → ℝ),
      (∀ X Y : Matrix m n ℂ, (∀ ij ∈ Ω, X ij.1 ij.2 = Y ij.1 ij.2) → L X = L Y) →
      ∀ (eps lam eta : ℝ), 0 < eps → 0 < lam → ∀ (r : ℕ) (U : Matrix m (Fin r) ℂ)
        (V : Matrix n (Fin r) ℂ), IsAdamNearMin L eps lam eta U V → ∀ t : ℝ, U * Vᴴ = t • K →
          |t| * δ ≤ eta / (eps * lam) := by
  rw [isMinOn_iff] at hK
  push Not at hK
  obtain ⟨Y, hY, hlt⟩ := hK
  refine ⟨nuclearNorm K - nuclearNorm Y, sub_pos.mpr hlt,
    fun L hL eps lam eta heps hlam r U V hmin t ht => ?_⟩
  have h1 := hmin.nuclearNorm_le_of_seen hL hlam heps (Y := t • Y) fun ij hij => by
    rw [ht, Matrix.smul_apply, Matrix.smul_apply, hY ij hij]
  rw [ht, nuclearNorm_real_smul_eq_abs, nuclearNorm_real_smul_eq_abs] at h1
  linarith

/-- With no cell seen, for the flat row `(1, 1)`. -/
example := exists_abs_mul_le_of_isAdamNearMin
  (isFlat_row_ones.not_isMinOn_of_ne_zero two_pos (Ω := ∅) (i := 0) (j := 0) (by simp) (by simp))

end Transformer.Grokking.FlatSpectrum.Training

namespace Transformer.Grokking.FlatSpectrum

open Matrix Training

variable {m n : Type*} [Fintype m] [Fintype n] [DecidableEq m] [DecidableEq n]

/-- **Theorem A for the near-minimizers, a flat kernel of any shape** (`review/flat_spectrum.md`,
item R2 with WD18), when a nonzero cell is unseen. -/
theorem IsFlat.exists_isAdamNearMin_nuclearNorm_add_le {K : Matrix m n ℂ} {c : ℝ} (hc : 0 < c)
    (hflat : IsFlat K c) {Ω : Set (m × n)} {i : m} {j : n} (hij : (i, j) ∉ Ω) (hK : K i j ≠ 0) :
    ∃ δ : ℝ, 0 < δ ∧ ∀ (eps lam : ℝ), 0 < eps → 0 < lam → ∀ (r : ℕ) (U : Matrix m (Fin r) ℂ)
      (V : Matrix n (Fin r) ℂ), IsAdamNearMin (fitLoss Ω K) eps lam (eps * lam * δ) U V →
        nuclearNorm (U * Vᴴ) + δ ≤ nuclearNorm K :=
  Training.exists_isAdamNearMin_nuclearNorm_add_le (hflat.not_isMinOn_of_ne_zero hc hij hK)

example := isFlat_row_ones.exists_isAdamNearMin_nuclearNorm_add_le two_pos (Ω := ∅) (i := 0)
  (j := 0) (by simp) (by simp)

end Transformer.Grokking.FlatSpectrum
