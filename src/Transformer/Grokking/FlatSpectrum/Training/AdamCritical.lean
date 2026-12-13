module

public import Transformer.Grokking.FlatSpectrum.Training.AdamPenalty
public import Transformer.Grokking.Protocol.AdamLimitWitness

/-!
# A limit of AdamW is a critical point of `L + ε Σ h`

Source: `review/flat_spectrum.md`, items WD13 and WD17. With weight decay `λ > 0` and `ε > 0`,
a limit `θ` of AdamW satisfies `λ θ = − g/(|g| + ε)` in every coordinate
(`decay_mul_eq_of_tendsto_adamRun`). This file rewrites that identity as a critical point.

* The penalty `h(t) = −|t| − log(1 − λ|t|)/λ` has the derivative `λ t/(1 − λ|t|)` inside the box
  `λ|t| < 1`, also at `t = 0`, where it is `0` (`hasDerivAt_adamPenalty`).
* For `λ, ε > 0`, `λ θ = − g/(|g| + ε)` holds exactly when `λ|θ| < 1` and
  `g + ε λ θ/(1 − λ|θ|) = 0` (`decay_mul_eq_iff`).
* So if every update sees the gradient `g` of a loss `L` and the run converges to `θ`, the
  derivative of `L + ε Σ_i h(θ_i)` vanishes at `θ` (`hasFDerivAt_add_adamPenalty_eq_zero`):
  the limits of AdamW are critical points of the penalized loss whose penalty Lemma 1 for `h`
  (`mul_nuclearNorm_isGLB`) compares with the nuclear norm.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.Training

open Filter Topology Asymptotics Transformer.Grokking.Protocol

variable {lam t : ℝ}

/-- `h = O(t²)` at `0`: `|h(s)| ≤ (3/2) λ s²` once `λ|s| < 1/2`. -/
lemma adamPenalty_isBigO_sq (hlam : 0 < lam) :
    (fun s => adamPenalty lam s) =O[𝓝 0] fun s => s ^ 2 := by
  have hr : 0 < 1 / (2 * lam) := by positivity
  have hev : ∀ᶠ s : ℝ in 𝓝 0, lam * |s| < 1 / 2 := by
    filter_upwards [Ioo_mem_nhds (neg_lt_zero.mpr hr) hr] with s hs
    have : |s| < 1 / (2 * lam) := abs_lt.mpr hs
    calc lam * |s| < lam * (1 / (2 * lam)) := by gcongr
      _ = 1 / 2 := by field_simp
  refine IsBigO.of_bound (3 / 2 * lam) ?_
  filter_upwards [hev] with s hs
  have hs1 : lam * |s| < 1 := by linarith
  have hl := adamPenalty_lower hlam hs1
  have hu := adamPenalty_le hlam hs1
  have h0 : 0 ≤ lam * |s| := mul_nonneg hlam.le (abs_nonneg s)
  have hc : lam ^ 2 * |s| ^ 3 / (1 - lam * |s|) ≤ lam * s ^ 2 := by
    rw [div_le_iff₀ (by linarith), ← sq_abs s]
    nlinarith [mul_nonneg (mul_nonneg h0 h0) (abs_nonneg s), sq_nonneg (lam * |s|)]
  have hpos : 0 ≤ adamPenalty lam s := by
    have : 0 ≤ lam * s ^ 2 / 2 + lam ^ 2 * |s| ^ 3 / 3 := by positivity
    linarith
  rw [Real.norm_eq_abs, Real.norm_eq_abs, abs_of_nonneg hpos, abs_of_nonneg (sq_nonneg s)]
  linarith

/-- **The derivative of the penalty**: `h'(t) = λ t/(1 − λ|t|)` inside the box. -/
theorem hasDerivAt_adamPenalty (hlam : 0 < lam) (ht : lam * |t| < 1) :
    HasDerivAt (adamPenalty lam) (lam * t / (1 - lam * |t|)) t := by
  rcases lt_trichotomy t 0 with hneg | rfl | hpos
  · rw [abs_of_neg hneg] at ht ⊢
    have hne : 1 + lam * t ≠ 0 := by linarith
    have h1 : HasDerivAt (fun s => 1 + lam * s) (lam * 1) t :=
      ((hasDerivAt_id' t).const_mul lam).const_add 1
    have h2 := (hasDerivAt_id' t).fun_sub ((h1.log hne).div_const lam)
    refine (h2.congr_deriv ?_).congr_of_eventuallyEq ?_
    · rw [show (1 : ℝ) - lam * -t = 1 + lam * t by ring]
      field_simp
      ring
    · filter_upwards [eventually_lt_nhds hneg] with s hs
      rw [adamPenalty, abs_of_neg hs, show (1 : ℝ) - lam * -s = 1 + lam * s by ring]
      ring
  · simp only [abs_zero, mul_zero, sub_zero, zero_div]
    rw [hasDerivAt_iff_isLittleO_nhds_zero]
    have h0 : adamPenalty lam 0 = 0 := by simp [adamPenalty]
    simp only [zero_add, h0, sub_zero, smul_zero]
    exact (adamPenalty_isBigO_sq hlam).trans_isLittleO (isLittleO_pow_id one_lt_two)
  · rw [abs_of_pos hpos] at ht ⊢
    have hne : 1 - lam * t ≠ 0 := by linarith
    have h1 : HasDerivAt (fun s => 1 - lam * s) (-(lam * 1)) t :=
      ((hasDerivAt_id' t).const_mul lam).const_sub 1
    have h2 := ((hasDerivAt_id' t).fun_neg).fun_sub ((h1.log hne).div_const lam)
    refine (h2.congr_deriv ?_).congr_of_eventuallyEq ?_
    · field_simp
      ring
    · filter_upwards [eventually_gt_nhds hpos] with s hs
      rw [adamPenalty, abs_of_pos hs]

example := hasDerivAt_adamPenalty (lam := 1) (t := 1 / 2) one_pos (by norm_num)

/-- **The limit identity of AdamW is a critical point** (`review/flat_spectrum.md`, item WD17):
for `λ, ε > 0`, `λ θ = − g/(|g| + ε)` holds exactly when `λ|θ| < 1` and
`g + ε λ θ/(1 − λ|θ|) = 0`. -/
theorem decay_mul_eq_iff {eps g θ : ℝ} (hlam : 0 < lam) (heps : 0 < eps) :
    lam * θ = -(g / (|g| + eps)) ↔
      lam * |θ| < 1 ∧ g + eps * (lam * θ / (1 - lam * |θ|)) = 0 := by
  have ha : 0 < |g| + eps := by positivity
  constructor
  · intro h
    have h1 : lam * θ * (|g| + eps) = -g := by
      rw [h]; field_simp
    have h2 : lam * |θ| * (|g| + eps) = |g| := by
      have := congrArg abs h1
      rwa [abs_mul, abs_mul, abs_of_pos hlam, abs_of_pos ha, abs_neg] at this
    have hbox : lam * |θ| < 1 := by nlinarith
    refine ⟨hbox, ?_⟩
    have hd : 1 - lam * |θ| ≠ 0 := by linarith
    have hz : (g * (1 - lam * |θ|) + eps * (lam * θ)) * (|g| + eps) = 0 := by
      linear_combination (-g) * h2 + eps * h1
    have hz' := (mul_eq_zero.mp hz).resolve_right ha.ne'
    field_simp
    linarith
  · rintro ⟨hbox, hc⟩
    have hd : 0 < 1 - lam * |θ| := by linarith
    have hg : g = -(eps * (lam * θ) / (1 - lam * |θ|)) := by
      rw [mul_div_assoc]; linarith
    have habs : |g| = eps * (lam * |θ|) / (1 - lam * |θ|) := by
      rw [hg, abs_neg, abs_div, abs_mul, abs_mul, abs_of_pos heps, abs_of_pos hlam,
        abs_of_pos hd]
    have hsum : |g| + eps = eps / (1 - lam * |θ|) := by
      rw [habs]; field_simp; ring
    rw [hsum, hg]
    field_simp

example := (decay_mul_eq_iff (lam := 1) (eps := 1) (g := -1) (θ := 1 / 2) one_pos one_pos).mp
  (by norm_num)

variable {ι : Type*} [Fintype ι] {h : Hyper} {g : (ι → ℝ) → ι → ℝ} {θ₀ θ : ι → ℝ}

/-- **A limit of AdamW is a critical point of `L + ε Σ h`** (`review/flat_spectrum.md`, items
WD13 and WD17): if every update sees one continuous field `g`, the constants are regular with
weight decay `λ > 0`, `g θ` is the gradient of `L` at the limit `θ`, then the derivative of
`L + ε Σ_i h(θ_i)` vanishes at `θ`. -/
theorem hasFDerivAt_add_adamPenalty_eq_zero {L : (ι → ℝ) → ℝ} (hh : h.Regular)
    (hd : 0 < h.decay) (hg : Continuous g)
    (hL : HasFDerivAt L (∑ i, g θ i • ContinuousLinearMap.proj (R := ℝ) (φ := fun _ => ℝ) i) θ)
    (hlim : Tendsto (fun t => (adamRun h (fun _ => g) θ₀ t).params) atTop (𝓝 θ)) :
    HasFDerivAt (fun x => L x + h.eps * ∑ i, adamPenalty h.decay (x i))
      (0 : (ι → ℝ) →L[ℝ] ℝ) θ := by
  have key (i : ι) := (decay_mul_eq_iff hd hh.2.2.2.2.2).mp
    (decay_mul_eq_of_tendsto_adamRun hh hg hlim i)
  have hpen : HasFDerivAt (fun x => ∑ i, adamPenalty h.decay (x i))
      (∑ i, (h.decay * θ i / (1 - h.decay * |θ i|)) •
        ContinuousLinearMap.proj (R := ℝ) (φ := fun _ => ℝ) i) θ :=
    HasFDerivAt.fun_sum (u := Finset.univ) fun i _ =>
      HasDerivAt.comp_hasFDerivAt (f := fun x : ι → ℝ => x i) θ
        (hasDerivAt_adamPenalty hd (key i).1) (hasFDerivAt_apply i θ)
  refine (hL.add (hpen.const_mul h.eps)).congr_fderiv ?_
  ext v
  simp only [_root_.add_apply, _root_.smul_apply,
    FunLike.coe_sum, Finset.sum_apply, ContinuousLinearMap.proj_apply,
    smul_eq_mul, _root_.zero_apply, Finset.mul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_eq_zero fun i _ => ?_
  linear_combination v i * (key i).2

/-- The zero run of the zero field at weight decay `1`: its limit `0` is a critical point. -/
example := hasFDerivAt_add_adamPenalty_eq_zero (ι := Fin 2) (L := fun _ => 0)
  (g := fun _ => 0) (θ₀ := 0) (θ := 0)
  (Hyper.source_regular 1) (by norm_num [Hyper.source]) continuous_const
  ((hasFDerivAt_const 0 0).congr_fderiv (by simp))
  (tendsto_const_nhds.congr fun t => by rw [adamRun_zero])

end Transformer.Grokking.FlatSpectrum.Training
