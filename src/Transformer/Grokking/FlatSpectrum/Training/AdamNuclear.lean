module

public import Transformer.Grokking.FlatSpectrum.Training.AdamSpread

/-!
# Lemma 1 for the penalty of AdamW with `ε > 0`

Source: `review/flat_spectrum.md`, Lemma 1, `‖K‖_S1 = min{ ½(‖U‖² + ‖V‖²) : K = UV* }`, and
item WD17. A limit of AdamW with weight decay `λ` and `ε > 0` is a critical point of
`L + ε Σ h` (`hasFDerivAt_add_adamPenalty_eq_zero`), so the counterpart of Lemma 1 is the
least penalty `Σ h(U) + Σ h(V)` of a factorization `X = U Vᴴ` inside the box `λ|·| < 1`
(`InBox`, `matrixPenalty`).

* **Lemma 1 for `h`** (`mul_nuclearNorm_isGLB`): over the factorizations of every width,

      λ ‖X‖_S1 = inf { Σ h(U) + Σ h(V) : X = U Vᴴ inside the box }.

  The penalty is at least the weight decay `λ ½ (‖U‖² + ‖V‖²)`, hence at least `λ ‖X‖_S1`
  (`mul_nuclearNorm_le_matrixPenalty`). Conversely, the balanced factorization of Lemma 1,
  spread over `j²` copies of its columns scaled by `1/j` (`spread`), keeps the product and its
  penalty tends to `λ ‖X‖_S1`.
* **The infimum is a minimum only for `X = 0`** (`mul_nuclearNorm_mem_iff`): the penalty exceeds
  the weight decay strictly unless the factor vanishes.
* So **no fit of a nonzero matrix has the least penalty**: another fit of the same product has
  a smaller one (`exists_matrixPenalty_lt`). Weight decay has optimal fits, and their products
  are the matrices M returns (`setOf_isOptimalFit_eq`). The penalty of AdamW has none, and it
  reaches `λ ‖X‖_S1` only in the limit of growing width.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.Training

open Matrix Filter Topology

variable {m n : Type*} [Fintype m] [Fintype n] [DecidableEq n] {lam : ℝ}

/-- **Every factorization inside the box has penalty at least `λ ‖X‖_S1`**, by Lemma 1. -/
theorem mul_nuclearNorm_le_matrixPenalty (hlam : 0 < lam) {k : Type*} [Fintype k]
    {U : Matrix m k ℂ} {V : Matrix n k ℂ} (hU : InBox lam U) (hV : InBox lam V) :
    lam * nuclearNorm (U * Vᴴ) ≤ matrixPenalty lam U + matrixPenalty lam V := by
  have h1 := mul_le_mul_of_nonneg_left (nuclearNorm_le_of_eq_mul U V rfl) hlam.le
  have h2 := mul_frobeniusSq_div_two_le hlam hU
  have h3 := mul_frobeniusSq_div_two_le hlam hV
  linarith

example := mul_nuclearNorm_le_matrixPenalty (lam := 1) one_pos
  (U := Matrix.of fun (_ : Fin 1) (_ : Fin 1) => (1 / 2 : ℂ))
  (V := Matrix.of fun (_ : Fin 1) (_ : Fin 1) => (1 / 2 : ℂ)) (fun _ _ => by norm_num)
  (fun _ _ => by norm_num)

/-- **Lemma 1 for the penalty of AdamW** (`review/flat_spectrum.md`, Lemma 1, and item
WD17): `λ ‖X‖_S1` is the infimum of the penalties `Σ h(U) + Σ h(V)` of the
factorizations `X = U Vᴴ` of every width inside the box `λ|·| < 1`. -/
theorem mul_nuclearNorm_isGLB (hlam : 0 < lam) (X : Matrix m n ℂ) :
    IsGLB {c | ∃ (r : ℕ) (U : Matrix m (Fin r) ℂ) (V : Matrix n (Fin r) ℂ),
      X = U * Vᴴ ∧ InBox lam U ∧ InBox lam V ∧ c = matrixPenalty lam U + matrixPenalty lam V}
      (lam * nuclearNorm X) := by
  refine ⟨?_, fun b hb => ?_⟩
  · rintro c ⟨r, U, V, rfl, hU, hV, rfl⟩
    exact mul_nuclearNorm_le_matrixPenalty hlam hU hV
  · obtain ⟨⟨r, U, V, hX, hc⟩, -⟩ := nuclearNorm_isLeast X
    have e : lam * nuclearNorm X = lam * frobeniusSq U / 2 + lam * frobeniusSq V / 2 := by
      rw [hc]; ring
    rw [e]
    refine ge_of_tendsto ((tendsto_matrixPenalty_spread hlam U).add
      (tendsto_matrixPenalty_spread hlam V)) ?_
    filter_upwards [eventually_inBox_spread lam U, eventually_inBox_spread lam V,
      eventually_ne_atTop 0] with j hU hV hj
    exact hb ⟨j ^ 2 * r, spread j U, spread j V, by rw [spread_mul_spread hj, hX], hU, hV, rfl⟩

example := mul_nuclearNorm_isGLB (lam := 1) one_pos (1 : Matrix (Fin 2) (Fin 2) ℂ)

/-- **The infimum of Lemma 1 for `h` is attained only at `X = 0`**: some factorization inside
the box has penalty exactly `λ ‖X‖_S1` if and only if `X = 0`. -/
theorem mul_nuclearNorm_mem_iff (hlam : 0 < lam) (X : Matrix m n ℂ) :
    lam * nuclearNorm X ∈ {c | ∃ (r : ℕ) (U : Matrix m (Fin r) ℂ) (V : Matrix n (Fin r) ℂ),
      X = U * Vᴴ ∧ InBox lam U ∧ InBox lam V ∧ c = matrixPenalty lam U + matrixPenalty lam V} ↔
      X = 0 := by
  constructor
  · rintro ⟨r, U, V, rfl, hU, hV, hc⟩
    by_contra h0
    have hU0 : U ≠ 0 := by
      rintro rfl
      exact h0 (Matrix.zero_mul _)
    have h1 := mul_le_mul_of_nonneg_left (nuclearNorm_le_of_eq_mul U V rfl) hlam.le
    have h2 := mul_frobeniusSq_div_two_lt hlam hU hU0
    have h3 := mul_frobeniusSq_div_two_le hlam hV
    linarith
  · rintro rfl
    refine ⟨0, 0, 0, (Matrix.zero_mul _).symm, fun _ j => j.elim0, fun _ j => j.elim0, ?_⟩
    simp [nuclearNorm_zero, matrixPenalty]

example := (mul_nuclearNorm_mem_iff (lam := 1) one_pos (0 : Matrix (Fin 1) (Fin 1) ℂ)).mpr rfl

/-- **No fit of a nonzero matrix has the least penalty**: for every factorization `U Vᴴ ≠ 0`
inside the box, another factorization of the same product inside the box has a strictly smaller
penalty. -/
theorem exists_matrixPenalty_lt (hlam : 0 < lam) {r : ℕ} {U : Matrix m (Fin r) ℂ}
    {V : Matrix n (Fin r) ℂ} (hU : InBox lam U) (hV : InBox lam V) (h0 : U * Vᴴ ≠ 0) :
    ∃ (r' : ℕ) (U' : Matrix m (Fin r') ℂ) (V' : Matrix n (Fin r') ℂ), U' * V'ᴴ = U * Vᴴ ∧
      InBox lam U' ∧ InBox lam V' ∧
        matrixPenalty lam U' + matrixPenalty lam V' <
          matrixPenalty lam U + matrixPenalty lam V := by
  have hglb := mul_nuclearNorm_isGLB hlam (U * Vᴴ)
  have hmem : matrixPenalty lam U + matrixPenalty lam V ∈ {c | ∃ (r : ℕ)
      (U' : Matrix m (Fin r) ℂ) (V' : Matrix n (Fin r) ℂ), U * Vᴴ = U' * V'ᴴ ∧ InBox lam U' ∧
        InBox lam V' ∧ c = matrixPenalty lam U' + matrixPenalty lam V'} :=
    ⟨r, U, V, rfl, hU, hV, rfl⟩
  have hlt : lam * nuclearNorm (U * Vᴴ) < matrixPenalty lam U + matrixPenalty lam V :=
    lt_of_le_of_ne (hglb.1 hmem) fun h =>
      h0 ((mul_nuclearNorm_mem_iff hlam (U * Vᴴ)).mp (h ▸ hmem))
  obtain ⟨c, ⟨r', U', V', hX, hU', hV', rfl⟩, -, hc⟩ := hglb.exists_between hlt
  exact ⟨r', U', V', hX.symm, hU', hV', hc⟩

/-- The `1 × 1` factorization `½ · ½` at `λ = 1` is beaten by a wider one. -/
example := exists_matrixPenalty_lt (lam := 1) one_pos
  (U := Matrix.of fun (_ : Fin 1) (_ : Fin 1) => (1 / 2 : ℂ))
  (V := Matrix.of fun (_ : Fin 1) (_ : Fin 1) => (1 / 2 : ℂ)) (fun _ _ => by norm_num)
  (fun _ _ => by norm_num) fun h => by
    have := congrFun (congrFun h 0) 0
    simp [Matrix.mul_apply] at this

end Transformer.Grokking.FlatSpectrum.Training
