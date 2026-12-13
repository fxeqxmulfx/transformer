module

public import Transformer.Grokking.FlatSpectrum.Training.AdamNuclear
public import Transformer.Grokking.FlatSpectrum.Training.SquaredLoss

/-!
# Near-minimizers of the penalized loss of AdamW

Source: `review/flat_spectrum.md`, item WD18 (added). A limit of AdamW with weight decay `λ`
and `ε > 0` is a critical point of the penalized loss
`L(U Vᴴ) + ε (Σ h(U) + Σ h(V))` (`adamLoss`, `hasFDerivAt_add_adamPenalty_eq_zero`). For
weight decay the counterpart has minimizers over all widths (`IsDecayedMin`); here it does not,
since Lemma 1 for `h` is an infimum that is never attained. So the object is a near-minimizer:
a factorization inside the box whose penalized loss is within `η` of that of every
factorization inside the box, of every width (`IsAdamNearMin`).

* The penalized loss is at least `L X + ε λ ‖X‖_S1` at its product `X`
  (`add_nuclearNorm_le_adamLoss`), and every matrix `X` is approached from above by
  factorizations of `X` (`exists_adamLoss_lt`), by Lemma 1 for `h`.
* So a near-minimizer satisfies `L(U Vᴴ) + ε λ ‖U Vᴴ‖_S1 ≤ L X + ε λ ‖X‖_S1 + η` for every `X`
  (`IsAdamNearMin.add_nuclearNorm_le`), the inequality of WD2 up to `η`.
* For a loss bounded below, near-minimizers exist for every `η > 0` (`exists_isAdamNearMin`);
  with `η = 0` both factors vanish (`IsAdamNearMin.eq_zero`), and the zero pair is an exact
  minimizer when `0` minimizes `L + ε λ ‖·‖_S1` (`isAdamNearMin_zero`).
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.Training

open Matrix

variable {m n k : Type*} [Fintype m] [Fintype n] [Fintype k] [DecidableEq n]
  {L : Matrix m n ℂ → ℝ} {eps lam eta : ℝ} {U : Matrix m k ℂ} {V : Matrix n k ℂ}

/-- The penalized loss `L (U Vᴴ) + ε (Σ h(U) + Σ h(V))` of AdamW with weight decay `λ`,
`review/flat_spectrum.md`, item WD18. -/
noncomputable def adamLoss (L : Matrix m n ℂ → ℝ) (eps lam : ℝ) (U : Matrix m k ℂ)
    (V : Matrix n k ℂ) : ℝ :=
  L (U * Vᴴ) + eps * (matrixPenalty lam U + matrixPenalty lam V)

/-- An `η`-near-minimizer of the penalized loss: a factorization inside the box whose penalized
loss exceeds that of every factorization inside the box, of every width, by at most `η`. -/
def IsAdamNearMin (L : Matrix m n ℂ → ℝ) (eps lam eta : ℝ) (U : Matrix m k ℂ)
    (V : Matrix n k ℂ) : Prop :=
  InBox lam U ∧ InBox lam V ∧ ∀ (r : ℕ) (U' : Matrix m (Fin r) ℂ) (V' : Matrix n (Fin r) ℂ),
    InBox lam U' → InBox lam V' → adamLoss L eps lam U V ≤ adamLoss L eps lam U' V' + eta

omit [DecidableEq n] in
/-- The penalty is nonnegative inside the box. -/
lemma matrixPenalty_nonneg (hlam : 0 < lam) {A : Matrix m k ℂ} (hA : InBox lam A) :
    0 ≤ matrixPenalty lam A :=
  (div_nonneg (mul_nonneg hlam.le (frobeniusSq_nonneg A)) zero_le_two).trans
    (mul_frobeniusSq_div_two_le hlam hA)

/-- **The penalized loss is at least the nuclear-norm objective** `L X + ε λ ‖X‖_S1`. -/
theorem add_nuclearNorm_le_adamLoss (hlam : 0 < lam) (heps : 0 ≤ eps) (hU : InBox lam U)
    (hV : InBox lam V) :
    L (U * Vᴴ) + eps * lam * nuclearNorm (U * Vᴴ) ≤ adamLoss L eps lam U V := by
  have h := mul_le_mul_of_nonneg_left (mul_nuclearNorm_le_matrixPenalty hlam hU hV) heps
  rw [← mul_assoc] at h
  unfold adamLoss
  linarith

/-- **Every matrix is approached from above**: for `δ > 0` some factorization of `X` inside
the box has penalized loss below `L X + ε λ ‖X‖_S1 + δ`. -/
theorem exists_adamLoss_lt (hlam : 0 < lam) (heps : 0 < eps) (X : Matrix m n ℂ) {δ : ℝ}
    (hδ : 0 < δ) :
    ∃ (r : ℕ) (U : Matrix m (Fin r) ℂ) (V : Matrix n (Fin r) ℂ), U * Vᴴ = X ∧ InBox lam U ∧
      InBox lam V ∧ adamLoss L eps lam U V < L X + eps * lam * nuclearNorm X + δ := by
  obtain ⟨c, ⟨r, U, V, hX, hU, hV, rfl⟩, -, hc⟩ := (mul_nuclearNorm_isGLB hlam X).exists_between
    (lt_add_of_pos_right (lam * nuclearNorm X) (div_pos hδ heps))
  refine ⟨r, U, V, hX.symm, hU, hV, ?_⟩
  have h := mul_lt_mul_of_pos_left hc heps
  have e : eps * (lam * nuclearNorm X + δ / eps) = eps * lam * nuclearNorm X + δ := by
    field_simp
  unfold adamLoss
  rw [← hX]
  linarith

/-- **A near-minimizer against every matrix**: its penalized loss is at most
`L X + ε λ ‖X‖_S1 + η` for every `X`. -/
theorem IsAdamNearMin.adamLoss_le (hlam : 0 < lam) (heps : 0 < eps)
    (h : IsAdamNearMin L eps lam eta U V) (X : Matrix m n ℂ) :
    adamLoss L eps lam U V ≤ L X + eps * lam * nuclearNorm X + eta := by
  refine le_of_forall_pos_lt_add fun δ hδ => ?_
  obtain ⟨r, U', V', -, hU', hV', hlt⟩ := exists_adamLoss_lt (L := L) hlam heps X hδ
  have := h.2.2 r U' V' hU' hV'
  linarith

/-- **The inequality of WD2 up to `η`**: a near-minimizer has
`L(U Vᴴ) + ε λ ‖U Vᴴ‖_S1 ≤ L X + ε λ ‖X‖_S1 + η` for every `X`. -/
theorem IsAdamNearMin.add_nuclearNorm_le (hlam : 0 < lam) (heps : 0 < eps)
    (h : IsAdamNearMin L eps lam eta U V) (X : Matrix m n ℂ) :
    L (U * Vᴴ) + eps * lam * nuclearNorm (U * Vᴴ) ≤ L X + eps * lam * nuclearNorm X + eta :=
  (add_nuclearNorm_le_adamLoss hlam heps.le h.1 h.2.1).trans (h.adamLoss_le hlam heps X)

omit [DecidableEq n] in
/-- **Near-minimizers exist** for every `η > 0` when the loss is bounded below. -/
theorem exists_isAdamNearMin (hlam : 0 < lam) (heps : 0 ≤ eps) {l₀ : ℝ} (hL : ∀ X, l₀ ≤ L X)
    (heta : 0 < eta) :
    ∃ (r : ℕ) (U : Matrix m (Fin r) ℂ) (V : Matrix n (Fin r) ℂ),
      IsAdamNearMin L eps lam eta U V := by
  set s := {c | ∃ (r : ℕ) (U : Matrix m (Fin r) ℂ) (V : Matrix n (Fin r) ℂ), InBox lam U ∧
    InBox lam V ∧ c = adamLoss L eps lam U V}
  have hne : s.Nonempty := ⟨adamLoss L eps lam (0 : Matrix m (Fin 0) ℂ) 0, 0, 0, 0,
    fun _ j => j.elim0, fun _ j => j.elim0, rfl⟩
  have hbdd : BddBelow s := by
    refine ⟨l₀, ?_⟩
    rintro c ⟨r, U, V, hU, hV, rfl⟩
    have := mul_nonneg heps (add_nonneg (matrixPenalty_nonneg hlam hU)
      (matrixPenalty_nonneg hlam hV))
    have := hL (U * Vᴴ)
    unfold adamLoss
    linarith
  obtain ⟨c, ⟨r, U, V, hU, hV, rfl⟩, hc⟩ := Real.lt_sInf_add_pos hne heta
  refine ⟨r, U, V, hU, hV, fun r' U' V' hU' hV' => ?_⟩
  have := csInf_le hbdd ⟨r', U', V', hU', hV', rfl⟩
  linarith

/-- **An exact minimizer is the zero factorization**: if `η = 0`, both factors vanish. -/
theorem IsAdamNearMin.eq_zero (hlam : 0 < lam) (heps : 0 < eps)
    (h : IsAdamNearMin L eps lam 0 U V) : U = 0 ∧ V = 0 := by
  have h1 := h.adamLoss_le hlam heps (U * Vᴴ)
  have h2 := mul_le_mul_of_nonneg_left (nuclearNorm_le_of_eq_mul U V rfl)
    (mul_pos heps hlam).le
  have hU := mul_frobeniusSq_div_two_le hlam h.1
  have hV := mul_frobeniusSq_div_two_le hlam h.2.1
  unfold adamLoss at h1
  have h3 : eps * (matrixPenalty lam U + matrixPenalty lam V) ≤
      eps * (lam * frobeniusSq U / 2 + lam * frobeniusSq V / 2) := by
    have e : eps * lam * ((frobeniusSq U + frobeniusSq V) / 2) =
        eps * (lam * frobeniusSq U / 2 + lam * frobeniusSq V / 2) := by ring
    linarith
  have h4 := le_of_mul_le_mul_left h3 heps
  constructor
  · by_contra hne
    have := mul_frobeniusSq_div_two_lt hlam h.1 hne
    linarith
  · by_contra hne
    have := mul_frobeniusSq_div_two_lt hlam h.2.1 hne
    linarith

/-- **The zero factorization is an exact minimizer when `0` minimizes `L + ε λ ‖·‖_S1`.** -/
theorem isAdamNearMin_zero (hlam : 0 < lam) (heps : 0 ≤ eps) (heta : 0 ≤ eta)
    (hL : ∀ X, L 0 ≤ L X + eps * lam * nuclearNorm X) :
    IsAdamNearMin L eps lam eta (0 : Matrix m k ℂ) (0 : Matrix n k ℂ) := by
  have hU0 : InBox lam (0 : Matrix m k ℂ) := fun _ _ => by simp
  have hV0 : InBox lam (0 : Matrix n k ℂ) := fun _ _ => by simp
  refine ⟨hU0, hV0, fun r U' V' hU' hV' => ?_⟩
  have h1 := add_nuclearNorm_le_adamLoss (L := L) hlam heps hU' hV'
  have h0 : adamLoss L eps lam (0 : Matrix m k ℂ) (0 : Matrix n k ℂ) = L 0 := by
    simp [adamLoss, matrixPenalty, adamPenalty]
  rw [h0]
  linarith [hL (U' * V'ᴴ)]

/-- The zero fit of the squared loss of the kernel `0` is an exact minimizer. -/
example := isAdamNearMin_zero (L := fitLoss (Set.univ : Set (Fin 1 × Fin 1)) 0) (k := Fin 1)
  (lam := 1) (eps := 1) (eta := 0) one_pos zero_le_one le_rfl fun X => by
    simpa [fitLoss_eq_zero_iff.mpr (fun _ _ => rfl)] using
      add_nonneg (fitLoss_nonneg _ _ X) (nuclearNorm_nonneg X)

example := (isAdamNearMin_zero (L := fitLoss (Set.univ : Set (Fin 1 × Fin 1)) 0) (k := Fin 1)
  (lam := 1) (eps := 1) (eta := 0) one_pos zero_le_one le_rfl fun X => by
    simpa [fitLoss_eq_zero_iff.mpr (fun _ _ => rfl)] using
      add_nonneg (fitLoss_nonneg _ _ X) (nuclearNorm_nonneg X)).eq_zero
  one_pos one_pos

example := (isAdamNearMin_zero (L := fitLoss (Set.univ : Set (Fin 1 × Fin 1)) 0) (k := Fin 1)
  (lam := 1) (eps := 1) (eta := 1) one_pos zero_le_one zero_le_one fun X => by
    simpa [fitLoss_eq_zero_iff.mpr (fun _ _ => rfl)] using
      add_nonneg (fitLoss_nonneg _ _ X) (nuclearNorm_nonneg X)).add_nuclearNorm_le
  one_pos one_pos 1

example := (isAdamNearMin_zero (L := fitLoss (Set.univ : Set (Fin 1 × Fin 1)) 0) (k := Fin 1)
  (lam := 1) (eps := 1) (eta := 1) one_pos zero_le_one zero_le_one fun X => by
    simpa [fitLoss_eq_zero_iff.mpr (fun _ _ => rfl)] using
      add_nonneg (fitLoss_nonneg _ _ X) (nuclearNorm_nonneg X)).adamLoss_le
  one_pos one_pos 1

example := matrixPenalty_nonneg (lam := 1) one_pos (A := (0 : Matrix (Fin 1) (Fin 1) ℂ))
  fun _ _ => by simp

example := add_nuclearNorm_le_adamLoss (L := fitLoss (Set.univ : Set (Fin 1 × Fin 1)) 0)
  (U := (0 : Matrix (Fin 1) (Fin 1) ℂ)) (V := 0) (lam := 1) (eps := 1) one_pos zero_le_one
  (fun _ _ => by simp) (fun _ _ => by simp)

example := exists_adamLoss_lt (L := fitLoss (Set.univ : Set (Fin 1 × Fin 1)) 0) (lam := 1)
  (eps := 1) one_pos one_pos 1 one_pos

example := exists_isAdamNearMin (L := fitLoss (Set.univ : Set (Fin 1 × Fin 1)) 1) (lam := 1)
  (eps := 1) (eta := 1) one_pos zero_le_one (l₀ := 0) (fitLoss_nonneg _ _) one_pos

end Transformer.Grokking.FlatSpectrum.Training
