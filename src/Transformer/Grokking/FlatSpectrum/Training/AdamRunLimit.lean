module

public import Transformer.Grokking.FlatSpectrum.Training.AdamCoords
public import Transformer.Grokking.Protocol.AdamRest
public import Transformer.Grokking.FlatSpectrum.Training.Margin
public import Transformer.Grokking.FlatSpectrum.OnesCertificate

/-!
# Where a run of AdamW on the factors can end

Source: `review/flat_spectrum.md`, item WD20 (added). AdamW runs on the real coordinates of
`(U, V)` (`pairCoords`) with the field `pairField G`, the coordinates of
`(G(U Vᴴ) V, G(U Vᴴ)ᴴ U)`; for a convex `L` with the gradient `G` it is the gradient of
`θ ↦ L(U Vᴴ)` along every line (`hasDerivAt_pairField`).

* At a limit, WD13 gives `λ θ_q = −g_q/(|g_q| + ε)` in every coordinate, so
  `θ_q g_q ≤ −ε λ θ_q²` (`mul_le_neg_of_decay_mul_eq`). Summed over the coordinates, with
  weight decay `λ > 0` and `ε > 0`,
  `ε λ (‖U‖² + ‖V‖²) ≤ −2 ⟨G(U Vᴴ), U Vᴴ⟩` (`mul_frobeniusSq_le_of_tendsto_adamRun`), and by
  Lemma 1 `ε λ ‖U Vᴴ‖_S1 ≤ −⟨G(U Vᴴ), U Vᴴ⟩` (`mul_nuclearNorm_le_of_tendsto_adamRun`).
* For the squared loss on `Ω`, a limit that fits `K` on `Ω` has `U = V = 0`
  (`eq_zero_of_tendsto_adamRun_of_fit`), and a limit with `U Vᴴ ≠ 0` keeps the loss
  `(ε λ)²/2` (`sq_mul_le_fitLoss_of_tendsto_adamRun`).
* Such limits exist: for the `1 × 1` kernel `1` at `λ = 1` and `ε = 3/8`, the run started at
  `u = v = 1/2` rests there (`tendsto_adamRun_half`).
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.Training

open Matrix Filter Topology Protocol

variable {m n k : Type*} [Fintype m] [Fintype n] [Fintype k] {G : Matrix m n ℂ → Matrix m n ℂ}

/-- **One coordinate of a limit of AdamW**: `λ θ = −g/(|g| + ε)` gives `θ g ≤ −ε λ θ²`. -/
lemma mul_le_neg_of_decay_mul_eq {lam eps θ g : ℝ} (hlam : 0 ≤ lam) (heps : 0 < eps)
    (h : lam * θ = -(g / (|g| + eps))) : θ * g ≤ -(eps * lam * θ ^ 2) := by
  have hpos : 0 < |g| + eps := by positivity
  have h1 : lam * θ * (|g| + eps) = -g := by
    rw [h, neg_mul, div_mul_cancel₀ g hpos.ne']
  have h2 : 0 ≤ lam * θ ^ 2 * |g| := by positivity
  have h3 : θ * g = -(lam * θ ^ 2 * |g|) - eps * lam * θ ^ 2 := by linear_combination θ * h1
  linarith

example := mul_le_neg_of_decay_mul_eq (lam := 1) (eps := 1) (θ := 0) (g := 0) zero_le_one
  one_pos (by simp)

/-- **A limit of AdamW on the factors** (`review/flat_spectrum.md`, item WD20): with weight
decay `λ > 0` and `ε > 0`, if every update sees the field `pairField G` and the coordinates
converge to those of `(U, V)`, then `ε λ (‖U‖² + ‖V‖²) ≤ −2 ⟨G(U Vᴴ), U Vᴴ⟩`. -/
theorem mul_frobeniusSq_le_of_tendsto_adamRun {h : Hyper} (hh : h.Regular) (hd : 0 < h.decay)
    (hG : Continuous G) {θ₀ : (m × k ⊕ n × k) × Bool → ℝ} {U : Matrix m k ℂ}
    {V : Matrix n k ℂ} (hlim : Tendsto (fun t => (adamRun h (fun _ => pairField G) θ₀ t).params)
      atTop (𝓝 (pairCoords U V))) :
    h.eps * h.decay * (frobeniusSq U + frobeniusSq V) ≤
      -(2 * pairing (G (U * Vᴴ)) (U * Vᴴ)) := by
  have key (q : (m × k ⊕ n × k) × Bool) := mul_le_neg_of_decay_mul_eq hd.le hh.2.2.2.2.2
    (decay_mul_eq_of_tendsto_adamRun hh (continuous_pairField hG) hlim q)
  have hsum := Finset.sum_le_sum fun q (_ : q ∈ Finset.univ) => key q
  rw [pairField_pairCoords, sum_pairCoords_mul, Finset.sum_neg_distrib, ← Finset.mul_sum]
    at hsum
  have hsq : ∑ q, pairCoords U V q ^ 2 = frobeniusSq U + frobeniusSq V := by
    simp_rw [sq]
    rw [sum_pairCoords_mul, pairing_self, pairing_self]
  have h1 : pairing U (G (U * Vᴴ) * V) = pairing (G (U * Vᴴ)) (U * Vᴴ) := by
    rw [pairing_comm, pairing_mul_right]
  have h2 : pairing V ((G (U * Vᴴ))ᴴ * U) = pairing (G (U * Vᴴ)) (U * Vᴴ) := by
    rw [pairing_comm, pairing_mul_left, conjTranspose_conjTranspose, h1]
  rw [hsq, h1, h2] at hsum
  linarith

/-- **Lemma 1 at a limit of AdamW** (`review/flat_spectrum.md`, item WD20):
`ε λ ‖U Vᴴ‖_S1 ≤ −⟨G(U Vᴴ), U Vᴴ⟩`. -/
theorem mul_nuclearNorm_le_of_tendsto_adamRun [DecidableEq n] {h : Hyper} (hh : h.Regular)
    (hd : 0 < h.decay) (hG : Continuous G) {θ₀ : (m × k ⊕ n × k) × Bool → ℝ}
    {U : Matrix m k ℂ} {V : Matrix n k ℂ}
    (hlim : Tendsto (fun t => (adamRun h (fun _ => pairField G) θ₀ t).params) atTop
      (𝓝 (pairCoords U V))) :
    h.eps * h.decay * nuclearNorm (U * Vᴴ) ≤ -pairing (G (U * Vᴴ)) (U * Vᴴ) := by
  have h1 := mul_frobeniusSq_le_of_tendsto_adamRun hh hd hG hlim
  have h2 := mul_le_mul_of_nonneg_left (nuclearNorm_le_of_eq_mul U V rfl)
    (mul_pos hh.2.2.2.2.2 hd).le
  linarith

/-- **A limit of AdamW fits the seen cells only at the zero pair** (`review/flat_spectrum.md`,
item WD20): for the squared loss on `Ω`, if `U Vᴴ` equals `K` on `Ω`, then `U = 0` and
`V = 0`. -/
theorem eq_zero_of_tendsto_adamRun_of_fit {Ω : Set (m × n)} {K : Matrix m n ℂ} {h : Hyper}
    (hh : h.Regular) (hd : 0 < h.decay) {θ₀ : (m × k ⊕ n × k) × Bool → ℝ} {U : Matrix m k ℂ}
    {V : Matrix n k ℂ} (hlim : Tendsto (fun t => (adamRun h
      (fun _ => pairField fun X => mask Ω (X - K)) θ₀ t).params) atTop (𝓝 (pairCoords U V)))
    (hfit : ∀ ij ∈ Ω, (U * Vᴴ) ij.1 ij.2 = K ij.1 ij.2) : U = 0 ∧ V = 0 := by
  have h1 := mul_frobeniusSq_le_of_tendsto_adamRun hh hd (continuous_mask_sub Ω K) hlim
  have h0 : mask Ω (U * Vᴴ - K) = 0 := by
    ext i j
    simp only [mask, of_apply, Matrix.zero_apply]
    split_ifs with hij
    · rw [Matrix.sub_apply, hfit (i, j) hij, sub_self]
    · rfl
  rw [h0, pairing_zero_left, mul_zero, neg_zero] at h1
  have hU := frobeniusSq_nonneg U
  have hV := frobeniusSq_nonneg V
  have hs : frobeniusSq U + frobeniusSq V ≤ 0 := by
    by_contra hc
    linarith [mul_pos (mul_pos hh.2.2.2.2.2 hd) (not_le.mp hc)]
  exact ⟨eq_zero_of_frobeniusSq_eq_zero (by linarith),
    eq_zero_of_frobeniusSq_eq_zero (by linarith)⟩

/-- **A nonzero limit of AdamW keeps the squared loss `(ε λ)²/2`** (`review/flat_spectrum.md`,
item WD20): if `U Vᴴ ≠ 0`, then `(ε λ)² ≤ ‖U Vᴴ − K‖²_Ω`. -/
theorem sq_mul_le_fitLoss_of_tendsto_adamRun [DecidableEq n] {Ω : Set (m × n)}
    {K : Matrix m n ℂ} {h : Hyper} (hh : h.Regular) (hd : 0 < h.decay)
    {θ₀ : (m × k ⊕ n × k) × Bool → ℝ} {U : Matrix m k ℂ} {V : Matrix n k ℂ}
    (hlim : Tendsto (fun t => (adamRun h (fun _ => pairField fun X => mask Ω (X - K)) θ₀
      t).params) atTop (𝓝 (pairCoords U V))) (hX : U * Vᴴ ≠ 0) :
    (h.eps * h.decay) ^ 2 ≤ 2 * fitLoss Ω K (U * Vᴴ) := by
  have h1 := mul_nuclearNorm_le_of_tendsto_adamRun hh hd (continuous_mask_sub Ω K) hlim
  have hN : 0 < nuclearNorm (U * Vᴴ) := lt_of_le_of_ne (nuclearNorm_nonneg _)
    fun h0 => hX (eq_zero_of_nuclearNorm_eq_zero h0.symm)
  have hpos := mul_pos hh.2.2.2.2.2 hd
  have hcs := pairing_sq_le (mask Ω (U * Vᴴ - K)) (U * Vᴴ)
  have hfn := frobeniusSq_le_nuclearNorm_sq (U * Vᴴ)
  have hm := frobeniusSq_nonneg (mask Ω (U * Vᴴ - K))
  have hsq : (h.eps * h.decay * nuclearNorm (U * Vᴴ)) ^ 2 ≤
      pairing (mask Ω (U * Vᴴ - K)) (U * Vᴴ) ^ 2 := by
    rw [← neg_sq (pairing _ _)]
    exact pow_le_pow_left₀ (by positivity) h1 2
  have h3 : (h.eps * h.decay) ^ 2 * nuclearNorm (U * Vᴴ) ^ 2 ≤
      frobeniusSq (mask Ω (U * Vᴴ - K)) * nuclearNorm (U * Vᴴ) ^ 2 := by
    nlinarith [mul_le_mul_of_nonneg_left hfn hm]
  have h4 := le_of_mul_le_mul_right h3 (by positivity)
  rw [fitLoss]
  linarith

/-- **A nonzero resting run**: for the squared loss of the `1 × 1` kernel `1` with its cell
seen, at weight decay `1` and `ε = 3/8`, the pair `u = v = 1/2` satisfies the identity of WD13:
`u v − 1 = −3/4`, the gradient of each factor is `−3/8`, and `(3/8)/(3/8 + 3/8) = 1/2`. So the
run started there rests. -/
theorem tendsto_adamRun_half :
    Tendsto (fun t => (adamRun ⟨1, 0, 0, 0, 3 / 8, 1⟩
      (fun _ => pairField (k := Fin 1) fun X => mask (Set.univ : Set (Fin 1 × Fin 1)) (X - 1))
      (pairCoords (of fun _ _ => ((1 / 2 : ℝ) : ℂ)) (of fun _ _ => ((1 / 2 : ℝ) : ℂ))) t).params)
      atTop
      (𝓝 (pairCoords (of fun _ _ => ((1 / 2 : ℝ) : ℂ)) (of fun _ _ => ((1 / 2 : ℝ) : ℂ)))) := by
  refine tendsto_adamRun_of_decay_mul_eq (by norm_num [Hyper.Regular]) fun ⟨q, b⟩ => ?_
  rw [pairField_pairCoords]
  rcases q with ⟨i, c⟩ | ⟨i, c⟩ <;> cases b <;>
    simp [pairCoords, reIm, mask, Matrix.mul_apply, Matrix.one_apply, Subsingleton.elim i 0] <;>
    norm_num [abs_of_neg]

example := mul_frobeniusSq_le_of_tendsto_adamRun (by norm_num [Hyper.Regular]) (by norm_num)
  (continuous_mask_sub _ _) tendsto_adamRun_half

example := mul_nuclearNorm_le_of_tendsto_adamRun (by norm_num [Hyper.Regular]) (by norm_num)
  (continuous_mask_sub _ _) tendsto_adamRun_half

/-- The loss at the resting pair `u = v = 1/2` is `(3/4)²/2`, above `(3/8)²/2`. -/
example := sq_mul_le_fitLoss_of_tendsto_adamRun (by norm_num [Hyper.Regular]) (by norm_num)
  tendsto_adamRun_half fun h0 => by
    have := congrFun (congrFun h0 0) 0
    norm_num [Matrix.mul_apply] at this

/-- The zero pair rests on the squared loss of the kernel `0`, and fits it. -/
example := eq_zero_of_tendsto_adamRun_of_fit (Ω := (Set.univ : Set (Fin 1 × Fin 1))) (K := 0)
  (k := Fin 1) (U := 0) (V := 0) (Hyper.source_regular 1) (by norm_num [Hyper.source])
  (tendsto_adamRun_of_decay_mul_eq (Hyper.source_regular 1) fun ⟨q, b⟩ => by
    rcases q with _ | _ <;> cases b <;> simp [pairField_pairCoords, pairCoords, reIm])
  fun _ _ => by simp

end Transformer.Grokking.FlatSpectrum.Training
