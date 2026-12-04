module

public import Mathlib.Analysis.Convex.Hull
public import Mathlib.Analysis.InnerProductSpace.LinearMap
public import Mathlib.Topology.Connected.Clopen
public import Mathlib.Topology.MetricSpace.ProperSpace
public import Mathlib.Topology.Order.Compact

/-!
# Steering with a convex hull of phase velocities

Source: `review/flat_spectrum.md`, *Reaching a region by selected AdamW phases*.
An interior ball of phase velocities supplies a strict descent direction
toward every distinct target. The estimate also accepts approximate velocities
with a norm error smaller than half the ball radius.
-/

@[expose] public section

namespace Transformer.Grokking.AdamW

open Filter Set
open scoped RealInnerProductSpace Topology

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- A ball in the hull of phase velocities supplies a phase whose component
along a prescribed nonzero displacement exceeds half its radius times the
length of the displacement. See `review/flat_spectrum.md`, *Reaching a
region by selected AdamW phases*. -/
theorem exists_phase_inner_gt_of_ball_subset_convexHull {ι : Type*} (v : ι → E)
    {σ : ℝ} (hσ : 0 < σ) (hhull : Metric.ball (0 : E) σ ⊆ convexHull ℝ (range v))
    {e : E} (he : e ≠ 0) :
    ∃ i, (σ / 2) * ‖e‖ < ⟪e, v i⟫ := by
  by_contra! h
  let f := (innerSL ℝ e).toLinearMap
  let U := f ⁻¹' Iic ((σ / 2) * ‖e‖)
  have hU : Convex ℝ U := (convex_Iic _).linear_preimage f
  have hsubset : convexHull ℝ (range v) ⊆ U := convexHull_min
    (fun _ ⟨i, hi⟩ => hi ▸ h i) hU
  let a := 3 * σ / 4 / ‖e‖
  have he' : 0 < ‖e‖ := norm_pos_iff.mpr he
  have ha : 0 ≤ a := by dsimp only [a]; positivity
  have hamul : a * ‖e‖ = 3 * σ / 4 := div_mul_cancel₀ _ he'.ne'
  have hball : a • e ∈ Metric.ball (0 : E) σ := by
    rw [Metric.mem_ball, dist_zero_right, norm_smul, Real.norm_eq_abs, abs_of_nonneg ha, hamul]
    linarith
  have hvalue : ⟪e, a • e⟫ ≤ (σ / 2) * ‖e‖ := hsubset (hhull hball)
  rw [real_inner_smul_right, real_inner_self_eq_norm_sq, pow_two, ← mul_assoc, hamul] at hvalue
  nlinarith only [hvalue, mul_pos hσ he']

private theorem exists_small_smul_sub_lt {e v : E} (h : 0 < ⟪e, v⟫) :
    ∃ η ∈ Ioo (0 : ℝ) 1, ‖e - η • v‖ < ‖e‖ := by
  let c := ⟪e, v⟫
  have hc : 0 < c := h
  let η := min (1 / 2 : ℝ) (c / (‖v‖ ^ 2 + 1))
  have hη : 0 < η := lt_min (by norm_num) (div_pos h (by positivity))
  have hη' : η < 1 := (min_le_left _ _).trans_lt (by norm_num)
  have hbound : η * (‖v‖ ^ 2 + 1) ≤ c :=
    (le_div_iff₀ (by positivity)).mp (min_le_right _ _)
  have hfactor : η * ‖v‖ ^ 2 - 2 * c < 0 := by linarith only [hη, hc, hbound]
  have hsq : ‖e - η • v‖ ^ 2 < ‖e‖ ^ 2 := by
    rw [norm_sub_sq_real, real_inner_smul_right, norm_smul, Real.norm_eq_abs, abs_of_pos hη]
    nlinarith only [mul_neg_of_pos_of_neg hη hfactor]
  exact ⟨η, ⟨hη, hη'⟩, lt_of_pow_lt_pow_left₀ 2 (norm_nonneg _) hsq⟩

private theorem exists_phase_step_toward {ι : Type*} (reference actual : ι → E)
    {σ : ℝ} (hσ : 0 < σ) (hhull : Metric.ball (0 : E) σ ⊆ convexHull ℝ (range reference))
    (hclose : ∀ i, ‖actual i - reference i‖ < σ / 2)
    {x target : E} (hne : target ≠ x) :
    ∃ i, ∃ η ∈ Ioo (0 : ℝ) 1, dist (x + η • actual i) target < dist x target := by
  let e := target - x
  have he : e ≠ 0 := sub_ne_zero.mpr hne
  obtain ⟨i, hi⟩ := exists_phase_inner_gt_of_ball_subset_convexHull reference hσ hhull he
  have herr := (le_abs_self _).trans (abs_real_inner_le_norm e (reference i - actual i))
  rw [inner_sub_right, norm_sub_rev (reference i) (actual i)] at herr
  have hsmall := mul_lt_mul_of_pos_left (hclose i) (norm_pos_iff.mpr he)
  have hpos : 0 < ⟪e, actual i⟫ := by nlinarith only [hi, herr, hsmall]
  obtain ⟨η, hη, hηstep⟩ := exists_small_smul_sub_lt hpos
  refine ⟨i, η, hη, ?_⟩
  simpa only [e, sub_sub, ← dist_eq_norm, dist_comm target] using hηstep

/-- A ball in the hull at a reached point makes every sufficiently nearby
target approximable by steps staying in the regular region. The reference
phases may be approximations at the reached point. See
`review/flat_spectrum.md`, *Reaching a region by selected AdamW phases*. -/
theorem exists_ball_subset_closure_of_phase_hull [ProperSpace E] {ι : Type*} [Finite ι]
    {S R : Set E} {center : E} (hc : center ∈ closure S) (hR : R ∈ 𝓝 center)
    (velocity : ι → E → E) (hcont : ∀ i, ContinuousAt (velocity i) center)
    (hstep : ∀ w ∈ closure S, w ∈ R → ∀ i η, η ∈ Ioo (0 : ℝ) 1 →
      w + η • velocity i w ∈ closure S)
    (reference : ι → E) {σ : ℝ} (hσ : 0 < σ)
    (hhull : Metric.ball (0 : E) σ ⊆ convexHull ℝ (range reference))
    (herr : ∀ i, ‖velocity i center - reference i‖ < σ / 2) :
    ∃ r > 0, Metric.ball center r ⊆ closure S := by
  have hnear : ∀ᶠ w in 𝓝 center, ∀ i, ‖velocity i w - reference i‖ < σ / 2 :=
    eventually_all.mpr fun i => ((hcont i).sub continuousAt_const).norm.eventually_lt (continuousAt_const)
      (herr i)
  obtain ⟨r, hr, hball⟩ := Metric.mem_nhds_iff.mp (inter_mem hR hnear)
  refine ⟨r / 2, by positivity, ?_⟩
  intro target htarget
  by_contra hnot
  let K := closure S ∩ Metric.closedBall target (dist center target)
  have hcK : center ∈ K := ⟨hc, Metric.mem_closedBall.mpr le_rfl⟩
  have hcompact : IsCompact K :=
    (isCompact_closedBall _ _).inter_left isClosed_closure
  obtain ⟨w, hw, hmin⟩ := hcompact.exists_isMinOn ⟨center, hcK⟩
    (continuous_id.dist (continuous_const (y := target))).continuousOn
  have hwnear : w ∈ Metric.ball center r := by
    apply Metric.mem_ball.mpr
    have hd := Metric.mem_closedBall.mp hw.2
    have ht := Metric.mem_ball.mp htarget
    have htriangle := dist_triangle w target center
    rw [dist_comm center target] at hd
    linarith
  obtain ⟨hwR, hwclose⟩ := hball hwnear
  obtain ⟨i, η, hη, hlt⟩ := exists_phase_step_toward reference (fun i => velocity i w) hσ
    hhull hwclose (ne_of_mem_of_not_mem hw.1 hnot).symm
  have hnew : w + η • velocity i w ∈ K :=
    ⟨hstep w hw.1 hwR i η hη, Metric.mem_closedBall.mpr (hlt.le.trans hw.2)⟩
  exact (not_lt_of_ge (hmin hnew)) hlt

/-- In `review/flat_spectrum.md` (*Reaching a region by selected AdamW
phases*), the local ball test extends along a connected set from one
reached point. The estimates may vary from point to point. -/
theorem subset_closure_of_preconnected_phase_hulls [ProperSpace E] {ι : Type*} [Finite ι]
    {S R K : Set E} (hR : IsOpen R) (hK : IsPreconnected K) (hKR : K ⊆ R)
    {center : E} (hcK : center ∈ K) (hc : center ∈ closure S)
    (velocity : ι → E → E) (hcont : ∀ w ∈ R, ∀ i, ContinuousAt (velocity i) w)
    (hstep : ∀ w ∈ closure S, w ∈ R → ∀ i η, η ∈ Ioo (0 : ℝ) 1 →
      w + η • velocity i w ∈ closure S)
    (hhull : ∀ w ∈ K, ∃ σ > 0, ∃ reference : ι → E,
      Metric.ball (0 : E) σ ⊆ convexHull ℝ (range reference) ∧
        ∀ i, ‖velocity i w - reference i‖ < σ / 2) :
    K ⊆ closure S := by
  have hlocal {w : E} (hwK : w ∈ K) (hw : w ∈ closure S) : w ∈ interior (closure S) := by
    obtain ⟨σ, hσ, reference, href, herr⟩ := hhull w hwK
    obtain ⟨r, hr, hball⟩ := exists_ball_subset_closure_of_phase_hull hw (hR.mem_nhds (hKR hwK))
      velocity (hcont w (hKR hwK)) hstep reference hσ href herr
    exact mem_interior_iff_mem_nhds.mpr (mem_of_superset (Metric.ball_mem_nhds w hr) hball)
  have hcover : K ⊆ interior (closure S) ∪ (closure S)ᶜ := by
    intro w hwK
    by_cases hw : w ∈ closure S
    · exact Or.inl (hlocal hwK hw)
    · exact Or.inr hw
  have hsep : Disjoint (interior (closure S)) (closure S)ᶜ :=
    Set.disjoint_left.mpr fun _ ha hb => hb (interior_subset ha)
  exact (IsPreconnected.subset_left_of_subset_union isOpen_interior isClosed_closure.isOpen_compl
    hsep hcover ⟨center, hcK, hlocal hcK hc⟩ hK).trans interior_subset

private theorem ball_subset_signed_unit_hull :
    Metric.ball (0 : ℝ) 1 ⊆ convexHull ℝ (range fun i : Bool => if i then (1 : ℝ) else -1) := by
  intro x hx
  have hx' : |x| < 1 := by simpa only [Metric.mem_ball, Real.dist_eq, sub_zero] using hx
  have hn : (-1 : ℝ) ∈ convexHull ℝ (range fun i : Bool => if i then (1 : ℝ) else -1) :=
    subset_convexHull ℝ _ ⟨false, rfl⟩
  have hp : (1 : ℝ) ∈ convexHull ℝ (range fun i : Bool => if i then (1 : ℝ) else -1) :=
    subset_convexHull ℝ _ ⟨true, rfl⟩
  have hcomb := convex_convexHull ℝ _ hn hp (show 0 ≤ (1 - x) / 2 by linarith [(abs_lt.mp hx').2])
    (show 0 ≤ (1 + x) / 2 by linarith [(abs_lt.mp hx').1])
    (show (1 - x) / 2 + (1 + x) / 2 = 1 by ring)
  convert hcomb using 1
  simp only [smul_eq_mul]
  ring

example : ∃ i : Bool, (1 / 2 : ℝ) * ‖(1 : ℝ)‖ <
    ⟪(1 : ℝ), (fun i : Bool => if i then (1 : ℝ) else -1) i⟫ :=
  exists_phase_inner_gt_of_ball_subset_convexHull _ zero_lt_one ball_subset_signed_unit_hull one_ne_zero

example : Metric.ball (0 : ℝ) 1 ⊆ closure (Set.Ioo (-2 : ℝ) 2) := by
  let v (i : Bool) (_ : ℝ) : ℝ := if i then 1 else -1
  have hcenter : (0 : ℝ) ∈ Metric.ball (0 : ℝ) 1 := Metric.mem_ball_self zero_lt_one
  refine subset_closure_of_preconnected_phase_hulls Metric.isOpen_ball
    (convex_ball (0 : ℝ) 1).isPreconnected Subset.rfl hcenter (subset_closure (by norm_num))
    v (fun _ _ _ => continuousAt_const) ?_ ?_
  · intro w _ hw i η hη
    apply subset_closure
    have hw' : |w| < 1 := by simpa only [Metric.mem_ball, Real.dist_eq, sub_zero] using hw
    obtain ⟨hwl, hwr⟩ := abs_lt.mp hw'
    cases i <;> simp only [v, Bool.false_eq_true, ite_false, ite_true, smul_eq_mul, mem_Ioo] <;>
      constructor <;> linarith only [hwl, hwr, hη.1, hη.2]
  · exact fun _ _ => ⟨1, zero_lt_one, fun i => v i 0, ball_subset_signed_unit_hull,
      fun i => by simp only [v, sub_self, norm_zero]; norm_num⟩

end Transformer.Grokking.AdamW
