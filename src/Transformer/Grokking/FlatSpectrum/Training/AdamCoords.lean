module

public import Transformer.Grokking.FlatSpectrum.Training.AdamPenalty
public import Transformer.Grokking.FlatSpectrum.Training.Basic
public import Transformer.Grokking.FlatSpectrum.Training.Gradient
public import Transformer.Grokking.FlatSpectrum.Training.SquaredLoss

/-!
# The real coordinates of a pair of factors

Source: `review/flat_spectrum.md`, item WD20 (added). WD13 runs AdamW on a real parameter
vector, while the factors `U` and `V` are complex. A pair `(U, V)` has the real coordinates
`pairCoords U V`, indexed by `(m × k ⊕ n × k) × Bool`: the entry `(i, c)` of `U` on the left,
the entry `(j, c)` of `V` on the right, its real part at `false` and its imaginary part at
`true`. `coordsU` and `coordsV` read the factors back.

* The coordinates are a linear bijection (`coordsU_pairCoords`, `coordsV_pairCoords`,
  `pairCoords_coords`, `coordsU_add`, `coordsU_smul`, …), continuous both ways
  (`continuous_pairCoords`, `continuous_coordsU`, `continuous_coordsV`).
* The dot product of coordinates is the real pairing of the factors,
  `Σ θ_q θ'_q = ⟨U, U'⟩ + ⟨V, V'⟩` (`sum_pairCoords_mul`), and the penalty of WD17 summed over
  the coordinates is `Σ h(U) + Σ h(V)` (`sum_adamPenalty_pairCoords`).
* AdamW on the factors runs on these coordinates with the field `pairField G`, the coordinates
  of `(G(U Vᴴ) V, G(U Vᴴ)ᴴ U)`: the direction of WD1. For a convex loss `L` with the gradient
  `G` in the sense of WD3 it is the gradient of `θ ↦ L(U Vᴴ)` along every line
  (`hasDerivAt_pairField`).
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.Training

open Matrix

variable {m n k : Type*}

/-- The real part of `z` at `false` and its imaginary part at `true`. -/
def reIm (z : ℂ) (b : Bool) : ℝ := cond b z.im z.re

/-- The real coordinates of a pair of factors, `review/flat_spectrum.md`, item WD20. -/
def pairCoords (U : Matrix m k ℂ) (V : Matrix n k ℂ) : (m × k ⊕ n × k) × Bool → ℝ :=
  fun q => reIm (Sum.elim (fun p => U p.1 p.2) (fun p => V p.1 p.2) q.1) q.2

/-- The first factor read from its coordinates. -/
def coordsU (θ : (m × k ⊕ n × k) × Bool → ℝ) : Matrix m k ℂ :=
  Matrix.of fun i c => ⟨θ (Sum.inl (i, c), false), θ (Sum.inl (i, c), true)⟩

/-- The second factor read from its coordinates. -/
def coordsV (θ : (m × k ⊕ n × k) × Bool → ℝ) : Matrix n k ℂ :=
  Matrix.of fun j c => ⟨θ (Sum.inr (j, c), false), θ (Sum.inr (j, c), true)⟩

lemma coordsU_pairCoords (U : Matrix m k ℂ) (V : Matrix n k ℂ) :
    coordsU (pairCoords U V) = U := by
  ext i c
  simp [coordsU, pairCoords, reIm]

lemma coordsV_pairCoords (U : Matrix m k ℂ) (V : Matrix n k ℂ) :
    coordsV (pairCoords U V) = V := by
  ext j c
  simp [coordsV, pairCoords, reIm]

lemma pairCoords_coords (θ : (m × k ⊕ n × k) × Bool → ℝ) :
    pairCoords (coordsU θ) (coordsV θ) = θ := by
  funext ⟨q, b⟩
  rcases q with ⟨i, c⟩ | ⟨j, c⟩ <;> cases b <;> simp [coordsU, coordsV, pairCoords, reIm]

lemma coordsU_add (θ φ : (m × k ⊕ n × k) × Bool → ℝ) :
    coordsU (θ + φ) = coordsU θ + coordsU φ := by
  ext i c
  apply Complex.ext <;> simp [coordsU]

lemma coordsV_add (θ φ : (m × k ⊕ n × k) × Bool → ℝ) :
    coordsV (θ + φ) = coordsV θ + coordsV φ := by
  ext j c
  apply Complex.ext <;> simp [coordsV]

lemma coordsU_smul (t : ℝ) (θ : (m × k ⊕ n × k) × Bool → ℝ) :
    coordsU (t • θ) = t • coordsU θ := by
  ext i c
  apply Complex.ext <;> simp [coordsU]

lemma coordsV_smul (t : ℝ) (θ : (m × k ⊕ n × k) × Bool → ℝ) :
    coordsV (t • θ) = t • coordsV θ := by
  ext j c
  apply Complex.ext <;> simp [coordsV]

lemma continuous_pairCoords :
    Continuous fun p : Matrix m k ℂ × Matrix n k ℂ => pairCoords p.1 p.2 := by
  refine continuous_pi fun ⟨q, b⟩ => ?_
  rcases q with ⟨i, c⟩ | ⟨j, c⟩ <;> cases b <;> simp only [pairCoords, reIm, Sum.elim_inl,
    Sum.elim_inr, Bool.cond_true, Bool.cond_false]
  · exact Complex.continuous_re.comp (continuous_fst.matrix_elem i c)
  · exact Complex.continuous_im.comp (continuous_fst.matrix_elem i c)
  · exact Complex.continuous_re.comp (continuous_snd.matrix_elem j c)
  · exact Complex.continuous_im.comp (continuous_snd.matrix_elem j c)

lemma continuous_coordsU :
    Continuous (coordsU : ((m × k ⊕ n × k) × Bool → ℝ) → Matrix m k ℂ) := by
  refine continuous_pi fun i => continuous_pi fun c => ?_
  simp only [coordsU, Matrix.of_apply, Complex.mk_eq_add_mul_I]
  fun_prop

lemma continuous_coordsV :
    Continuous (coordsV : ((m × k ⊕ n × k) × Bool → ℝ) → Matrix n k ℂ) := by
  refine continuous_pi fun j => continuous_pi fun c => ?_
  simp only [coordsV, Matrix.of_apply, Complex.mk_eq_add_mul_I]
  fun_prop

variable [Fintype m] [Fintype n] [Fintype k]

lemma pairing_eq_sum (A B : Matrix m k ℂ) :
    pairing A B = ∑ i, ∑ c, ((A i c).re * (B i c).re + (A i c).im * (B i c).im) := by
  simp [pairing, trace_conjTranspose_mul, Complex.re_sum, Complex.mul_re]

/-- **The dot product of coordinates is the real pairing of the factors.** -/
theorem sum_pairCoords_mul (U U' : Matrix m k ℂ) (V V' : Matrix n k ℂ) :
    ∑ q, pairCoords U V q * pairCoords U' V' q = pairing U U' + pairing V V' := by
  simp only [Fintype.sum_prod_type, Fintype.sum_sum_type, Fintype.sum_bool, pairCoords, reIm,
    Sum.elim_inl, Sum.elim_inr, Bool.cond_true, Bool.cond_false, pairing_eq_sum]
  congr 1 <;> exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => add_comm _ _

/-- **The penalty summed over the coordinates is `Σ h(U) + Σ h(V)`.** -/
theorem sum_adamPenalty_pairCoords (lam : ℝ) (U : Matrix m k ℂ) (V : Matrix n k ℂ) :
    ∑ q, adamPenalty lam (pairCoords U V q) = matrixPenalty lam U + matrixPenalty lam V := by
  simp only [Fintype.sum_prod_type, Fintype.sum_sum_type, Fintype.sum_bool, pairCoords, reIm,
    Sum.elim_inl, Sum.elim_inr, Bool.cond_true, Bool.cond_false, matrixPenalty]
  congr 1 <;> exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => add_comm _ _

variable {G : Matrix m n ℂ → Matrix m n ℂ}

/-- The field of AdamW on the coordinates of the factors: the coordinates of
`(G(U Vᴴ) V, G(U Vᴴ)ᴴ U)`, the direction of WD1, `review/flat_spectrum.md`, item WD20. -/
noncomputable def pairField (G : Matrix m n ℂ → Matrix m n ℂ)
    (θ : (m × k ⊕ n × k) × Bool → ℝ) : (m × k ⊕ n × k) × Bool → ℝ :=
  pairCoords (G (coordsU θ * (coordsV θ)ᴴ) * coordsV θ)
    ((G (coordsU θ * (coordsV θ)ᴴ))ᴴ * coordsU θ)

lemma pairField_pairCoords (U : Matrix m k ℂ) (V : Matrix n k ℂ) :
    pairField G (pairCoords U V) = pairCoords (G (U * Vᴴ) * V) ((G (U * Vᴴ))ᴴ * U) := by
  rw [pairField, coordsU_pairCoords, coordsV_pairCoords]

lemma continuous_pairField (hG : Continuous G) : Continuous (pairField (k := k) G) := by
  have hU := continuous_coordsU (m := m) (n := n) (k := k)
  have hV := continuous_coordsV (m := m) (n := n) (k := k)
  have hX := hG.comp (hU.matrix_mul hV.matrix_conjTranspose)
  exact continuous_pairCoords.comp ((hX.matrix_mul hV).prodMk
    (hX.matrix_conjTranspose.matrix_mul hU))

/-- **The field is the gradient of `θ ↦ L(U Vᴴ)` along every line** (`review/flat_spectrum.md`,
item WD20), for a convex loss `L` with the gradient `G` in the sense of WD3. -/
theorem hasDerivAt_pairField {L : Matrix m n ℂ → ℝ}
    (hconv : ∀ X Y, L X + pairing (G X) (Y - X) ≤ L Y) (hG : Continuous G)
    (θ d : (m × k ⊕ n × k) × Bool → ℝ) :
    HasDerivAt (fun t : ℝ => L (coordsU (θ + t • d) * (coordsV (θ + t • d))ᴴ))
      (∑ q, pairField G θ q * d q) 0 := by
  obtain ⟨U, V, rfl⟩ : ∃ U V, θ = pairCoords U V := ⟨_, _, (pairCoords_coords θ).symm⟩
  obtain ⟨A, B, rfl⟩ : ∃ A B, d = pairCoords A B := ⟨_, _, (pairCoords_coords d).symm⟩
  have e : (fun t : ℝ => L (coordsU (pairCoords U V + t • pairCoords A B) *
      (coordsV (pairCoords U V + t • pairCoords A B))ᴴ)) =
      fun t => L (U * Vᴴ + t • (A * Vᴴ + U * Bᴴ + t • (A * Bᴴ))) := by
    funext t
    simp only [coordsU_add, coordsV_add, coordsU_smul, coordsV_smul, coordsU_pairCoords,
      coordsV_pairCoords, conjTranspose_add, conjTranspose_smul, star_trivial, Matrix.add_mul,
      Matrix.mul_add, Matrix.smul_mul, Matrix.mul_smul, smul_add]
    congr 1
    abel
  have hp : ∑ q, pairField G (pairCoords U V) q * pairCoords A B q =
      pairing (G (U * Vᴴ)) (A * Vᴴ + U * Bᴴ + (0 : ℝ) • (A * Bᴴ)) := by
    rw [pairField_pairCoords, sum_pairCoords_mul, zero_smul, add_zero, pairing_add_right,
      pairing_mul_right, pairing_mul_left, conjTranspose_conjTranspose, pairing_comm U,
      pairing_mul_right]
  rw [e, hp]
  exact hasDerivAt_comp_add_smul hconv hG _ (by fun_prop)

/-- The squared loss of the `1 × 1` kernel `1`, along the zero direction at zero. -/
example := hasDerivAt_pairField (k := Fin 1)
  (fitLoss_first_order (Set.univ : Set (Fin 1 × Fin 1)) 1)
  (continuous_mask_sub _ _) 0 0

example := continuous_pairField (k := Fin 1)
  (continuous_mask_sub (Set.univ : Set (Fin 1 × Fin 1)) 1)

/-- The coordinates of the pair `(I, 1)` of `1 × 1` factors. -/
example : pairCoords (!![Complex.I] : Matrix (Fin 1) (Fin 1) ℂ) !![1]
    (Sum.inl (0, 0), true) = 1 := by
  simp [pairCoords, reIm]

end Transformer.Grokking.FlatSpectrum.Training
