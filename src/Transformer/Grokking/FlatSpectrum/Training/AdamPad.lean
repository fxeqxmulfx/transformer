module

public import Transformer.Grokking.FlatSpectrum.Training.AdamNearMin

/-!
# Zero columns: a factorization at every larger width

Source: `review/flat_spectrum.md`, item WD19 (added). A run of AdamW has a fixed width, while
the spread factorizations of WD17 have the widths `j² r`. Zero columns close the gap: placing
the columns of `U` and `V` at the positions `e a` of an injection `e : r → k` and filling the
rest with zeros (`padCols`) keeps the product (`padCols_mul_conjTranspose`), the box
(`inBox_padCols`) and the penalty (`matrixPenalty_padCols`), because `h(0) = 0`.

* So at every width with at least `r₀` columns, for an `r₀` depending on `X`, `λ` and `c`, some
  factorization of `X` inside the box has penalty below `λ ‖X‖_S1 + c`
  (`exists_matrixPenalty_lt_of_card_le`).
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.Training

open Matrix

universe u

variable {m n r k : Type*} [Fintype m] [Fintype n] [Fintype r] [Fintype k] {e : r → k}
  {lam : ℝ}

/-- The factor of width `k` whose column `e a` is the column `a` of `U` and whose other columns
vanish. -/
noncomputable def padCols (e : r → k) (U : Matrix m r ℂ) : Matrix m k ℂ :=
  Matrix.of fun i => Function.extend e (U i) 0

omit [Fintype m] [Fintype r] [Fintype k] in
lemma padCols_apply (he : Function.Injective e) (U : Matrix m r ℂ) (i : m) (a : r) :
    padCols e U i (e a) = U i a := by
  simp [padCols, he.extend_apply]

omit [Fintype m] [Fintype r] [Fintype k] in
lemma padCols_apply_of_notMem (U : Matrix m r ℂ) (i : m) {c : k} (hc : c ∉ Set.range e) :
    padCols e U i c = 0 := by
  simp only [padCols, Matrix.of_apply]
  rw [Function.extend_apply' _ _ _ hc, Pi.zero_apply]

omit [Fintype m] [Fintype n] in
/-- **Zero columns keep the product.** -/
theorem padCols_mul_conjTranspose (he : Function.Injective e) (U : Matrix m r ℂ)
    (V : Matrix n r ℂ) : padCols e U * (padCols e V)ᴴ = U * Vᴴ := by
  ext i j
  simp only [Matrix.mul_apply, Matrix.conjTranspose_apply]
  symm
  refine Fintype.sum_of_injective e he _ _ (fun c hc => ?_) (fun a => ?_)
  · simp [padCols_apply_of_notMem U i hc]
  · simp only [padCols_apply he]

omit [Fintype m] [Fintype k] in
/-- **Zero columns keep the box.** -/
theorem inBox_padCols (he : Function.Injective e) {U : Matrix m r ℂ} (hU : InBox lam U) :
    InBox lam (padCols e U) := by
  intro i c
  by_cases hc : c ∈ Set.range e
  · obtain ⟨a, rfl⟩ := hc
    rw [padCols_apply he]
    exact hU i a
  · simp [padCols_apply_of_notMem U i hc]

/-- **Zero columns keep the penalty**, since `h(0) = 0`. -/
theorem matrixPenalty_padCols (he : Function.Injective e) (U : Matrix m r ℂ) :
    matrixPenalty lam (padCols e U) = matrixPenalty lam U := by
  unfold matrixPenalty
  refine Finset.sum_congr rfl fun i _ => ?_
  symm
  refine Fintype.sum_of_injective e he _ _ (fun c hc => ?_) (fun a => ?_)
  · simp [padCols_apply_of_notMem U i hc, adamPenalty]
  · simp only [padCols_apply he]

/-- **Every matrix is approached at every large width**: for `c > 0` some `r₀` has, at every
width with at least `r₀` columns, a factorization of `X` inside the box with penalty below
`λ ‖X‖_S1 + c`. -/
theorem exists_matrixPenalty_lt_of_card_le [DecidableEq n] (hlam : 0 < lam)
    (X : Matrix m n ℂ) {c : ℝ} (hc : 0 < c) :
    ∃ r₀ : ℕ, ∀ (w : Type u) [Fintype w], r₀ ≤ Fintype.card w →
      ∃ (U : Matrix m w ℂ) (V : Matrix n w ℂ), U * Vᴴ = X ∧ InBox lam U ∧ InBox lam V ∧
        matrixPenalty lam U + matrixPenalty lam V < lam * nuclearNorm X + c := by
  obtain ⟨p, ⟨r, U, V, hX, hU, hV, rfl⟩, -, hlt⟩ :=
    (mul_nuclearNorm_isGLB hlam X).exists_between (lt_add_of_pos_right _ hc)
  refine ⟨r, fun w _ hw => ?_⟩
  obtain ⟨e⟩ := Function.Embedding.nonempty_of_card_le
    (show Fintype.card (Fin r) ≤ Fintype.card w by simpa using hw)
  refine ⟨padCols e U, padCols e V, by rw [padCols_mul_conjTranspose e.injective, hX],
    inBox_padCols e.injective hU, inBox_padCols e.injective hV, ?_⟩
  rwa [matrixPenalty_padCols e.injective, matrixPenalty_padCols e.injective]

example := padCols_apply (e := (Fin.castSucc : Fin 1 → Fin 2)) (Fin.castSucc_injective 1)
  (1 : Matrix (Fin 1) (Fin 1) ℂ) 0 0

example := padCols_apply_of_notMem (e := (Fin.castSucc : Fin 1 → Fin 2))
  (1 : Matrix (Fin 1) (Fin 1) ℂ) 0 (c := Fin.last 1) (by simp)

example := padCols_mul_conjTranspose (e := (Fin.castSucc : Fin 1 → Fin 2))
  (Fin.castSucc_injective 1) (1 : Matrix (Fin 1) (Fin 1) ℂ) (1 : Matrix (Fin 1) (Fin 1) ℂ)

example := inBox_padCols (e := (Fin.castSucc : Fin 1 → Fin 2)) (lam := 1)
  (Fin.castSucc_injective 1) (U := (0 : Matrix (Fin 1) (Fin 1) ℂ)) fun _ _ => by simp

example := matrixPenalty_padCols (e := (Fin.castSucc : Fin 1 → Fin 2)) (lam := 1)
  (Fin.castSucc_injective 1) (1 : Matrix (Fin 1) (Fin 1) ℂ)

example := exists_matrixPenalty_lt_of_card_le (lam := 1) one_pos
  (1 : Matrix (Fin 1) (Fin 1) ℂ) one_pos

end Transformer.Grokking.FlatSpectrum.Training
