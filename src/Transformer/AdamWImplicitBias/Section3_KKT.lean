module

public import Transformer.AdamWImplicitBias.Section2_Preliminaries
public import Mathlib.Analysis.Calculus.ContDiff.Basic
public import Mathlib.Analysis.Convex.Deriv

/-!
# §3.2 The non-convex setting: limits of normalized steepest descent are KKT points

Xie and Li, arXiv:2404.04454, §3.2, with the proof of Appendix A.3.

* Definition 3.6, the KKT points of `min_{‖x‖ ≤ 1/λ} L(x)`, is `IsKKT`. For a convex `L` they
  are constrained minimizers (`IsKKT.le_of_convexOn`, the paragraph after the definition).
* Lemma 3.8 (`isKKT_iff`): `x` is a KKT point iff `‖x‖ ≤ 1/λ` and
  `⟨−λx, ∇L(x)⟩ = ‖∇L(x)‖_*`.
* Lemma 3.9 (`nsdwd_limit`): if a run of eq. (1) converges to `x∞`, the `η`-weighted averages
  of its updates converge to `Δ∞ = −λx∞`, which attains the dual norm of `∇L(x∞)` and has
  norm at most `1`.
* Theorem 3.7 (`nsdwd_isKKT`): the limit is a KKT point.

`L` is continuously differentiable, the learning rates are nonnegative, and `λ > 0` wherever
`1/λ` appears; the source assumes these without stating them. The paragraph between Lemma 3.8
and Lemma 3.9 explains the proof and makes no further claim.
-/

@[expose] public section

noncomputable section

open Filter Topology

namespace Transformer.AdamWImplicitBias

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- Definition 3.6: `x` is a KKT point of `min_{‖x‖ ≤ 1/λ} L(x)`: some `s ≥ 0` has
`‖x‖ ≤ 1/λ`, `0 ∈ ∇L(x) + ∂(s‖·‖)(x)` and `s(‖x‖ − 1/λ) = 0`. -/
def IsKKT (L : E → ℝ) (decay : ℝ) (x : E) : Prop :=
  ∃ s, 0 ≤ s ∧ ‖x‖ ≤ 1 / decay ∧ IsSubgradient (fun y => s * ‖y‖) x (-fderiv ℝ L x) ∧
    s * (‖x‖ - 1 / decay) = 0

/-- The `η`-weighted average `∑_{t=1}^T η_t Δ_t / ∑_{t=1}^T η_t` of Lemmas 3.9 and 4.1. -/
def weightedAverage (η : ℕ → ℝ) (Δ : ℕ → E) (T : ℕ) : E :=
  (∑ t ∈ Finset.Icc 1 T, η t)⁻¹ • ∑ t ∈ Finset.Icc 1 T, η t • Δ t

/-- A convex `L` differentiable at `x` lies above its tangent plane there. Adapted from
`Transformer.AMSGrad.convex_first_order` (`Vec d`) to a normed space. -/
theorem convexOn_first_order {L : E → ℝ} (hconv : ConvexOn ℝ Set.univ L) {x : E}
    (hdiff : DifferentiableAt ℝ L x) (y : E) : L x + fderiv ℝ L x (y - x) ≤ L y := by
  set g : ℝ → ℝ := fun s => L (x + s • (y - x))
  have hline : HasDerivAt (fun s : ℝ => x + s • (y - x)) (y - x) 0 := by
    simpa using ((hasDerivAt_id (0 : ℝ)).smul_const (y - x)).const_add x
  have hg : HasDerivAt g (fderiv ℝ L x (y - x)) 0 := by
    have := (by simpa using hdiff : DifferentiableAt ℝ L (x + (0 : ℝ) • (y - x))).hasFDerivAt
      |>.comp_hasDerivAt (0 : ℝ) hline
    rwa [zero_smul, add_zero] at this
  have hgc : ConvexOn ℝ Set.univ g := by
    refine ⟨convex_univ, fun a _ b _ p q hp hq hpq => ?_⟩
    have h := hconv.2 (Set.mem_univ (x + a • (y - x))) (Set.mem_univ (x + b • (y - x)))
      hp hq hpq
    simp only [g, smul_eq_mul]
    convert h using 2
    rw [smul_add, smul_add, add_add_add_comm, ← add_smul, hpq, one_smul, smul_smul, smul_smul,
      ← add_smul]
  have h := hgc.deriv_le_slope (Set.mem_univ 0) (Set.mem_univ 1) one_pos hg.differentiableAt
  rw [hg.deriv, slope_def_field] at h
  simp only [g, zero_smul, add_zero, one_smul, add_sub_cancel, sub_zero, div_one] at h
  linarith

/-- §3.2, after Definition 3.6: for a convex `L` every KKT point minimizes `L` over the ball
`‖y‖ ≤ 1/λ`. -/
theorem IsKKT.le_of_convexOn {L : E → ℝ} {decay : ℝ} {x : E} (h : IsKKT L decay x)
    (hconv : ConvexOn ℝ Set.univ L) (hdiff : DifferentiableAt ℝ L x) {y : E}
    (hy : ‖y‖ ≤ 1 / decay) : L x ≤ L y := by
  obtain ⟨s, hs, -, hsub, hcomp⟩ := h
  have h1 := convexOn_first_order hconv hdiff y
  have h2 := hsub y
  simp only [neg_apply] at h2
  nlinarith [mul_le_mul_of_nonneg_left hy hs]

/-- Lemma 3.8: for `λ > 0`, `x` is a KKT point of `min_{‖x‖ ≤ 1/λ} L(x)` iff `‖x‖ ≤ 1/λ` and
`⟨−λx, ∇L(x)⟩ = ‖∇L(x)‖_*`. -/
theorem isKKT_iff {L : E → ℝ} {decay : ℝ} (hdecay : 0 < decay) (x : E) :
    IsKKT L decay x ↔ ‖x‖ ≤ 1 / decay ∧ fderiv ℝ L x (-decay • x) = ‖fderiv ℝ L x‖ := by
  set g := fderiv ℝ L x
  rw [map_smul, smul_eq_mul]
  constructor
  · rintro ⟨s, hs, hx, hsub, hcomp⟩
    refine ⟨hx, ?_⟩
    have hy (y : E) : -g y ≤ s * ‖y‖ - s * ‖x‖ - g x := by
      have := hsub y
      simp only [neg_apply, map_sub] at this
      linarith
    have h0 := hy 0
    have h2 := hy ((2 : ℝ) • x)
    simp only [map_zero, norm_zero, map_smul, smul_eq_mul, norm_smul, Real.norm_eq_abs,
      abs_two] at h0 h2
    have hgx : g x = -(s * ‖x‖) := by linarith
    have hbound (y : E) : |g y| ≤ s * ‖y‖ := by
      have h1 := hy y
      have h3 := hy (-y)
      simp only [map_neg, norm_neg, neg_neg] at h3
      rw [abs_le]
      constructor <;> linarith
    have hgn : ‖g‖ ≤ s := g.opNorm_le_bound hs fun y => by rw [Real.norm_eq_abs]; exact hbound y
    rcases hs.eq_or_lt with rfl | hspos
    · have : ‖g‖ = 0 := le_antisymm hgn (norm_nonneg _)
      rw [this, hgx]
      ring
    · have hxn : ‖x‖ = 1 / decay := by
        have := mul_eq_zero.1 hcomp
        rcases this with h | h
        · exact absurd h hspos.ne'
        · linarith
      have hge : s ≤ ‖g‖ := by
        have habs : s * ‖x‖ ≤ ‖g‖ * ‖x‖ := by
          have := g.le_opNorm x
          rw [Real.norm_eq_abs, hgx, abs_neg, abs_of_nonneg (by positivity)] at this
          exact this
        have hxpos : 0 < ‖x‖ := by rw [hxn]; positivity
        exact le_of_mul_le_mul_right habs hxpos
      rw [hgx, hxn, le_antisymm hgn hge]
      field_simp
  · rintro ⟨hx, hg⟩
    have hxd : ‖x‖ * decay ≤ 1 := (le_div_iff₀ hdecay).1 hx
    have hgx := (neg_le_abs (g x)).trans (g.le_opNorm x)
    have prod : ‖g‖ * (1 - decay * ‖x‖) = 0 := by
      refine le_antisymm ?_ (mul_nonneg (norm_nonneg _) (by linarith))
      nlinarith [mul_le_mul_of_nonneg_left hgx hdecay.le]
    have key : ‖g‖ * ‖x‖ + g x = 0 := by
      have : decay * (‖g‖ * ‖x‖ + g x) = 0 := by linear_combination -prod - hg
      exact (mul_eq_zero.1 this).resolve_left hdecay.ne'
    refine ⟨‖g‖, norm_nonneg _, hx, fun y => ?_, ?_⟩
    · show ‖g‖ * ‖x‖ + (-g) (y - x) ≤ ‖g‖ * ‖y‖
      rw [neg_apply, map_sub]
      linarith [(neg_le_abs (g y)).trans (g.le_opNorm y)]
    · have : ‖g‖ * (‖x‖ - 1 / decay) = -(‖g‖ * (1 - decay * ‖x‖)) / decay := by
        field_simp
        ring
      rw [this, prod, neg_zero, zero_div]

/-- Lemma 3.9: if a run of eq. (1) on a continuously differentiable `L`, with nonnegative
learning rates of divergent sum, converges to `x∞`, then
1. `Δ∞ = lim_T ∑_{t=1}^T η_t Δ_t / ∑_{t=1}^T η_t` exists and equals `−λx∞`;
2. `⟨∇L(x∞), Δ∞⟩ = ‖∇L(x∞)‖_*`;
3. `‖Δ∞‖ ≤ 1`. -/
theorem nsdwd_limit {L : E → ℝ} {decay : ℝ} {η : ℕ → ℝ} {x Δ : ℕ → E} {xinf : E}
    (hL : ContDiff ℝ 1 L) (hη : ∀ t, 0 ≤ η (t + 1))
    (hsum : Tendsto (fun T => ∑ t ∈ Finset.Icc 1 T, η t) atTop atTop)
    (hrun : IsNSDWD L decay η x Δ) (hlim : Tendsto x atTop (𝓝 xinf)) :
    Tendsto (weightedAverage η Δ) atTop (𝓝 (-decay • xinf)) ∧
      fderiv ℝ L xinf (-decay • xinf) = ‖fderiv ℝ L xinf‖ ∧ ‖-decay • xinf‖ ≤ 1 := by
  sorry

/-- Theorem 3.7: if a run of eq. (1) on a continuously differentiable `L`, with nonnegative
learning rates of divergent sum, converges to `x∞`, then `x∞` is a KKT point of
`min_{‖x‖ ≤ 1/λ} L(x)`. -/
theorem nsdwd_isKKT {L : E → ℝ} {decay : ℝ} {η : ℕ → ℝ} {x Δ : ℕ → E} {xinf : E}
    (hdecay : 0 < decay) (hL : ContDiff ℝ 1 L) (hη : ∀ t, 0 ≤ η (t + 1))
    (hsum : Tendsto (fun T => ∑ t ∈ Finset.Icc 1 T, η t) atTop atTop)
    (hrun : IsNSDWD L decay η x Δ) (hlim : Tendsto x atTop (𝓝 xinf)) :
    IsKKT L decay xinf := by
  sorry

example := nsdwd_isKKT (E := ℝ) (L := fun _ => 0) (η := fun _ => 1) one_pos contDiff_const
  (fun _ => zero_le_one) (by simpa using tendsto_natCast_atTop_atTop)
  (isNSDWD_const 0 1 _) tendsto_const_nhds

example := nsdwd_limit (E := ℝ) (L := fun _ => 0) (decay := 1) (η := fun _ => 1) contDiff_const
  (fun _ => zero_le_one) (by simpa using tendsto_natCast_atTop_atTop)
  (isNSDWD_const 0 1 _) tendsto_const_nhds

example : IsKKT (fun _ : ℝ => (0 : ℝ)) 1 0 :=
  (isKKT_iff one_pos 0).2 ⟨by simp, by simp⟩

example {y : ℝ} (hy : ‖y‖ ≤ 1 / 1) : (fun _ : ℝ => (0 : ℝ)) 0 ≤ (fun _ : ℝ => (0 : ℝ)) y :=
  IsKKT.le_of_convexOn ((isKKT_iff one_pos 0).2 ⟨by simp, by simp⟩)
    (convexOn_const 0 convex_univ) (differentiableAt_const 0) hy

example (y : ℝ) := convexOn_first_order (L := id) (x := (0 : ℝ)) (convexOn_id convex_univ)
  differentiableAt_id y

end Transformer.AdamWImplicitBias
