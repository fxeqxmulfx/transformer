module

public import Transformer.Grokking.FlatSpectrum.Training.AdamRunLimit
public import Transformer.Grokking.FlatSpectrum.Training.AdamCritical
public import Transformer.Grokking.FlatSpectrum.Training.AdamNearMin

/-!
# A limit of AdamW on the factors is a critical point of the penalized loss

Source: `review/flat_spectrum.md`, items WD17 and WD20. WD17 states that a limit of AdamW is a
critical point of `L + ε Σ h` for a loss of the parameter vector. On the factors the parameter
vector is `pairCoords U V`, the penalty summed over it is `Σ h(U) + Σ h(V)`
(`sum_adamPenalty_pairCoords`), and the field `pairField G` is the gradient of `L(U Vᴴ)` along
every line (`hasDerivAt_pairField`). So a limit `(U, V)` of the run on the field `pairField G`
is a critical point of the penalized loss `F(U, V) = L(U Vᴴ) + ε (Σ h(U) + Σ h(V))` of WD18
along every direction `(A, B)` (`hasDerivAt_adamLoss_of_tendsto_adamRun`).
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.Training

open Matrix Filter Topology Protocol

variable {m n k : Type*} [Fintype m] [Fintype n] [Fintype k] {G : Matrix m n ℂ → Matrix m n ℂ}

omit [Fintype m] [Fintype n] [Fintype k] in
lemma pairCoords_add_smul (U A : Matrix m k ℂ) (V B : Matrix n k ℂ) (t : ℝ) :
    pairCoords (U + t • A) (V + t • B) = pairCoords U V + t • pairCoords A B := by
  funext ⟨q, b⟩
  rcases q with ⟨i, c⟩ | ⟨j, c⟩ <;> cases b <;> simp [pairCoords, reIm]

/-- **A limit of AdamW on the factors is a critical point of the penalized loss**
(`review/flat_spectrum.md`, items WD17 and WD20): for a convex loss `L` with the gradient `G`,
weight decay `λ > 0` and `ε > 0`, if every update sees the field `pairField G` and the
coordinates converge to those of `(U, V)`, then `t ↦ F(U + t A, V + t B)` has derivative `0` at
`t = 0` for every direction `(A, B)`. -/
theorem hasDerivAt_adamLoss_of_tendsto_adamRun [DecidableEq n] {L : Matrix m n ℂ → ℝ}
    (hconv : ∀ X Y, L X + pairing (G X) (Y - X) ≤ L Y) (hG : Continuous G) {h : Hyper}
    (hh : h.Regular) (hd : 0 < h.decay) {θ₀ : (m × k ⊕ n × k) × Bool → ℝ} {U : Matrix m k ℂ}
    {V : Matrix n k ℂ} (hlim : Tendsto (fun t => (adamRun h (fun _ => pairField G) θ₀ t).params)
      atTop (𝓝 (pairCoords U V))) (A : Matrix m k ℂ) (B : Matrix n k ℂ) :
    HasDerivAt (fun t : ℝ => adamLoss L h.eps h.decay (U + t • A) (V + t • B)) 0 0 := by
  have key (q : (m × k ⊕ n × k) × Bool) := (decay_mul_eq_iff hd hh.2.2.2.2.2).mp
    (decay_mul_eq_of_tendsto_adamRun hh (continuous_pairField hG) hlim q)
  have hL := hasDerivAt_pairField hconv hG (pairCoords U V) (pairCoords A B)
  have hpen : HasDerivAt (fun t : ℝ => ∑ q, adamPenalty h.decay
      (pairCoords U V q + t * pairCoords A B q))
      (∑ q, h.decay * pairCoords U V q / (1 - h.decay * |pairCoords U V q|) * pairCoords A B q)
      0 := by
    refine HasDerivAt.fun_sum fun q _ => ?_
    have hq := hasDerivAt_adamPenalty hd (key q).1
    have ha : HasDerivAt (fun t : ℝ => pairCoords U V q + t * pairCoords A B q)
        (pairCoords A B q) 0 := by
      simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (pairCoords A B q)).const_add
        (pairCoords U V q)
    exact (by simpa using hq : HasDerivAt (adamPenalty h.decay) _
      (pairCoords U V q + 0 * pairCoords A B q)).comp 0 ha
  have e : (fun t : ℝ => adamLoss L h.eps h.decay (U + t • A) (V + t • B)) =
      fun t => L (coordsU (pairCoords U V + t • pairCoords A B) *
        (coordsV (pairCoords U V + t • pairCoords A B))ᴴ) +
        h.eps * ∑ q, adamPenalty h.decay (pairCoords U V q + t * pairCoords A B q) := by
    funext t
    rw [adamLoss, ← sum_adamPenalty_pairCoords, ← pairCoords_add_smul, coordsU_pairCoords,
      coordsV_pairCoords]
    simp only [pairCoords_add_smul, Pi.add_apply, Pi.smul_apply, smul_eq_mul]
  rw [e]
  convert hL.add (hpen.const_mul h.eps) using 1
  rw [Finset.mul_sum, ← Finset.sum_add_distrib]
  refine (Finset.sum_eq_zero fun q _ => ?_).symm
  linear_combination pairCoords A B q * (key q).2

/-- At the resting pair `u = v = 1/2` of `tendsto_adamRun_half`, along the direction `(1, 0)`. -/
example := hasDerivAt_adamLoss_of_tendsto_adamRun
  (fitLoss_first_order (Set.univ : Set (Fin 1 × Fin 1)) 1) (continuous_mask_sub _ _)
  (by norm_num [Hyper.Regular]) (by norm_num) tendsto_adamRun_half 1 0

end Transformer.Grokking.FlatSpectrum.Training
