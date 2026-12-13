module

public import Transformer.Grokking.FlatSpectrum.Training.AdamPad
public import Transformer.Grokking.FlatSpectrum.Training.AdamTheoremA

/-!
# Theorem A at a fixed width, uniformly in ε

Source: `review/flat_spectrum.md`, item WD19 (added). A run of AdamW keeps its width `k`, so its
limit can be compared only with the factorizations of width `k`: an `η`-near-minimizer at the
width `k` (`IsAdamNearMinAt`). A near-minimizer over all widths is one
(`IsAdamNearMin.isAdamNearMinAt`).

At a fixed width the least penalty of a factorization of `X` exceeds `λ ‖X‖_S1` by some
`c > 0`, and the inequality of WD2 holds up to `ε c + η` (`IsAdamNearMinAt.add_nuclearNorm_le`).
The excess `ε c` and the tolerance `ε λ δ` both carry the factor `ε`, so `ε` drops out: if `K` is
not a minimum of M from `Ω`, some `δ > 0` and, for each `λ > 0`, some width `r₀` have
`‖U Vᴴ‖_S1 + δ ≤ ‖K‖_S1` for every near-minimizer of the squared loss within `ε λ δ` at every
width of at least `r₀` columns, for every `ε > 0`
(`exists_isAdamNearMinAt_nuclearNorm_add_le`). The width `r₀` does not depend on `ε`.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.Training

open Matrix

universe u

variable {m n k : Type*} [Fintype m] [Fintype n] [Fintype k] [DecidableEq n]
  {L : Matrix m n ℂ → ℝ} {eps lam eta : ℝ} {U : Matrix m k ℂ} {V : Matrix n k ℂ}

/-- An `η`-near-minimizer of the penalized loss at the width `k`: a factorization inside the box
whose penalized loss exceeds that of every factorization of width `k` inside the box by at most
`η`, `review/flat_spectrum.md`, item WD19. -/
def IsAdamNearMinAt (L : Matrix m n ℂ → ℝ) (eps lam eta : ℝ) (U : Matrix m k ℂ)
    (V : Matrix n k ℂ) : Prop :=
  InBox lam U ∧ InBox lam V ∧ ∀ (U' : Matrix m k ℂ) (V' : Matrix n k ℂ),
    InBox lam U' → InBox lam V' → adamLoss L eps lam U V ≤ adamLoss L eps lam U' V' + eta

omit [DecidableEq n] in
/-- Zero columns keep the penalized loss. -/
theorem adamLoss_padCols {r : Type*} [Fintype r] {e : r → k} (he : Function.Injective e)
    (U : Matrix m r ℂ) (V : Matrix n r ℂ) :
    adamLoss L eps lam (padCols e U) (padCols e V) = adamLoss L eps lam U V := by
  unfold adamLoss
  rw [padCols_mul_conjTranspose he, matrixPenalty_padCols he, matrixPenalty_padCols he]

omit [DecidableEq n] in
/-- **A near-minimizer over all widths is a near-minimizer at its own width.** -/
theorem IsAdamNearMin.isAdamNearMinAt (h : IsAdamNearMin L eps lam eta U V) :
    IsAdamNearMinAt L eps lam eta U V := by
  refine ⟨h.1, h.2.1, fun U' V' hU' hV' => ?_⟩
  have he := (Fintype.equivFin k).injective
  rw [← adamLoss_padCols he U' V']
  exact h.2.2 _ _ _ (inBox_padCols he hU') (inBox_padCols he hV')

/-- **The inequality of WD2 at a fixed width**: against a factorization `(U', V')` of width `k`
inside the box whose penalty exceeds `λ ‖U' V'ᴴ‖_S1` by at most `c`, a near-minimizer at the
width `k` has `L(U Vᴴ) + ε λ ‖U Vᴴ‖_S1 ≤ L(U' V'ᴴ) + ε λ ‖U' V'ᴴ‖_S1 + ε c + η`. -/
theorem IsAdamNearMinAt.add_nuclearNorm_le (hlam : 0 < lam) (heps : 0 < eps)
    (h : IsAdamNearMinAt L eps lam eta U V) {U' : Matrix m k ℂ} {V' : Matrix n k ℂ}
    (hU' : InBox lam U') (hV' : InBox lam V') {c : ℝ}
    (hc : matrixPenalty lam U' + matrixPenalty lam V' ≤ lam * nuclearNorm (U' * V'ᴴ) + c) :
    L (U * Vᴴ) + eps * lam * nuclearNorm (U * Vᴴ) ≤
      L (U' * V'ᴴ) + eps * lam * nuclearNorm (U' * V'ᴴ) + eps * c + eta := by
  have h1 := add_nuclearNorm_le_adamLoss (L := L) hlam heps.le h.1 h.2.1
  have h2 := h.2.2 U' V' hU' hV'
  have h3 := mul_le_mul_of_nonneg_left hc heps.le
  have e : adamLoss L eps lam U' V' =
      L (U' * V'ᴴ) + eps * (matrixPenalty lam U' + matrixPenalty lam V') := rfl
  linarith

/-- **Theorem A at a fixed width, uniformly in `ε`** (`review/flat_spectrum.md`, Theorem A and
item WD19): if `K` is not a minimum of M from `Ω`, some `δ > 0` and, for each `λ > 0`, some
`r₀` have `‖U Vᴴ‖_S1 + δ ≤ ‖K‖_S1` for every near-minimizer of the squared loss within `ε λ δ`
at every width of at least `r₀` columns, for every `ε > 0`. -/
theorem exists_isAdamNearMinAt_nuclearNorm_add_le {Ω : Set (m × n)} {K : Matrix m n ℂ}
    (hK : ¬ IsMinOn nuclearNorm {X | ∀ ij ∈ Ω, X ij.1 ij.2 = K ij.1 ij.2} K) :
    ∃ δ : ℝ, 0 < δ ∧ ∀ lam : ℝ, 0 < lam → ∃ r₀ : ℕ, ∀ (w : Type u) [Fintype w],
      r₀ ≤ Fintype.card w → ∀ eps : ℝ, 0 < eps → ∀ (U : Matrix m w ℂ) (V : Matrix n w ℂ),
        IsAdamNearMinAt (fitLoss Ω K) eps lam (eps * lam * δ) U V →
          nuclearNorm (U * Vᴴ) + δ ≤ nuclearNorm K := by
  rw [isMinOn_iff] at hK
  push Not at hK
  obtain ⟨X', hX', hlt⟩ := hK
  refine ⟨(nuclearNorm K - nuclearNorm X') / 3, by linarith, fun lam hlam => ?_⟩
  obtain ⟨r₀, hr₀⟩ := exists_matrixPenalty_lt_of_card_le hlam X'
    (c := lam * ((nuclearNorm K - nuclearNorm X') / 3)) (mul_pos hlam (by linarith))
  refine ⟨r₀, fun w _ hw eps heps U V h => ?_⟩
  obtain ⟨U', V', hX, hU', hV', hpen⟩ := hr₀ w hw
  have h1 := h.add_nuclearNorm_le hlam heps hU' hV' (by rw [hX]; exact hpen.le)
  rw [hX, fitLoss_eq_zero_iff.mpr hX'] at h1
  have h2 := fitLoss_nonneg Ω K (U * Vᴴ)
  have h3 : eps * lam * (nuclearNorm (U * Vᴴ) + (nuclearNorm K - nuclearNorm X') / 3) ≤
      eps * lam * nuclearNorm K := by linarith
  exact le_of_mul_le_mul_left h3 (mul_pos heps hlam)

/-- With no cell seen, for the cubic kernel at `p = 3`. -/
example := exists_isAdamNearMinAt_nuclearNorm_add_le
  (not_isMinOn_of_singularValues_eq (singularValues_cubicKernel 3)
    (fun a b => norm_ne_zero_iff.mp (by simp [cubicKernel, taskKernel]))
    (Set.empty_ne_univ (α := ZMod 3 × ZMod 3)))

example := (isAdamNearMin_zero (L := fitLoss (Set.univ : Set (Fin 1 × Fin 1)) 0) (k := Fin 1)
  (lam := 1) (eps := 1) (eta := 0) one_pos zero_le_one le_rfl fun X => by
    simpa [fitLoss_eq_zero_iff.mpr (fun _ _ => rfl)] using
      add_nonneg (fitLoss_nonneg _ _ X) (nuclearNorm_nonneg X)).isAdamNearMinAt

example := (isAdamNearMin_zero (L := fitLoss (Set.univ : Set (Fin 1 × Fin 1)) 0) (k := Fin 1)
  (lam := 1) (eps := 1) (eta := 0) one_pos zero_le_one le_rfl fun X => by
    simpa [fitLoss_eq_zero_iff.mpr (fun _ _ => rfl)] using
      add_nonneg (fitLoss_nonneg _ _ X) (nuclearNorm_nonneg X)).isAdamNearMinAt.add_nuclearNorm_le
  one_pos one_pos (U' := 0) (V' := 0) (fun _ _ => by simp) (fun _ _ => by simp) (c := 0)
  (by simp [matrixPenalty, adamPenalty, nuclearNorm_nonneg])

example := adamLoss_padCols (L := fitLoss (Set.univ : Set (Fin 1 × Fin 1)) 0) (eps := 1)
  (lam := 1) (e := (Fin.castSucc : Fin 1 → Fin 2)) (Fin.castSucc_injective 1) 1 1

end Transformer.Grokking.FlatSpectrum.Training

namespace Transformer.Grokking.FlatSpectrum

open Matrix Training

universe u

variable {m n : Type*} [Fintype m] [Fintype n] [DecidableEq m] [DecidableEq n]

/-- **Theorem A at a fixed width, a flat kernel of any shape** (`review/flat_spectrum.md`, item
R2 with WD19), when a nonzero cell is unseen. -/
theorem IsFlat.exists_isAdamNearMinAt_nuclearNorm_add_le {K : Matrix m n ℂ} {c : ℝ}
    (hc : 0 < c) (hflat : IsFlat K c) {Ω : Set (m × n)} {i : m} {j : n} (hij : (i, j) ∉ Ω)
    (hK : K i j ≠ 0) :
    ∃ δ : ℝ, 0 < δ ∧ ∀ lam : ℝ, 0 < lam → ∃ r₀ : ℕ, ∀ (w : Type u) [Fintype w],
      r₀ ≤ Fintype.card w → ∀ eps : ℝ, 0 < eps → ∀ (U : Matrix m w ℂ) (V : Matrix n w ℂ),
        IsAdamNearMinAt (fitLoss Ω K) eps lam (eps * lam * δ) U V →
          nuclearNorm (U * Vᴴ) + δ ≤ nuclearNorm K :=
  Training.exists_isAdamNearMinAt_nuclearNorm_add_le (hflat.not_isMinOn_of_ne_zero hc hij hK)

example := isFlat_row_ones.exists_isAdamNearMinAt_nuclearNorm_add_le two_pos (Ω := ∅)
  (i := 0) (j := 0) (by simp) (by simp)

end Transformer.Grokking.FlatSpectrum
