module

public import Mathlib.Topology.Algebra.MetricSpace.Lipschitz
public import Transformer.Grokking.Protocol.AdamConvergence.Box
public import Transformer.Grokking.Protocol.AdamConvergence.PartialDefs

/-!
# The box of a partially decayed run, and the constants of the loss on it

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `adamw` and `finish_backward`;
`review/flat_spectrum.md`, items WD13 and WD17. The box `coordinateBox radii` is compact and
convex (`isCompact_coordinateBox`, `convex_coordinateBox`). On a compact set

* each coordinate of the damped gradient is Lipschitz, with one constant for all of them, when the
  factors are locally Lipschitz and the loss is analytic (`exists_lipschitzOnWith_dampedField`);
* the damped gradient is bounded (`exists_abs_dampedField_le`);
* positive factors that are at most `1` are at least some positive number
  (`exists_le_damping`): their product is continuous and at most each of them.

The decayed coordinates get a radius on whose border the decay is stronger than the normalized
gradient (`exists_partialRadius`): `G` bounds the damped gradient on the box of radius `1 / decay`
at the decayed coordinates and `bound` at the others, and every number below `1 / decay` that is
larger than each `|start i|` and than `G / (G + ε) / decay` is such a radius.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Filter Topology
open scoped NNReal

variable {ι : Type*} {radii : ι → ℝ} {decays : ι → Bool} {eps decay bound : ℝ}

theorem isCompact_coordinateBox (radii : ι → ℝ) : IsCompact (coordinateBox radii) := by
  have image : coordinateBox radii =
      WithLp.toLp 2 '' Set.univ.pi fun coordinate => Set.Icc (-radii coordinate)
        (radii coordinate) := by
    ext point
    constructor
    · exact fun member => ⟨WithLp.ofLp point, fun coordinate _ => abs_le.1 (member coordinate), rfl⟩
    · rintro ⟨values, member, rfl⟩ coordinate
      exact abs_le.2 (member coordinate trivial)
  rw [image]
  exact (isCompact_univ_pi fun _ => isCompact_Icc).image (PiLp.continuous_toLp 2 _)

theorem convex_coordinateBox (radii : ι → ℝ) : Convex ℝ (coordinateBox radii) := by
  intro first first_member second second_member left right left_nonneg right_nonneg total coordinate
  have first_le := mul_le_mul_of_nonneg_left (first_member coordinate) left_nonneg
  have second_le := mul_le_mul_of_nonneg_left (second_member coordinate) right_nonneg
  rw [PiLp.add_apply, PiLp.smul_apply, PiLp.smul_apply, smul_eq_mul, smul_eq_mul]
  refine (abs_add_le _ _).trans ?_
  rw [abs_mul, abs_mul, abs_of_nonneg left_nonneg, abs_of_nonneg right_nonneg]
  calc left * |first coordinate| + right * |second coordinate|
      ≤ left * radii coordinate + right * radii coordinate := add_le_add first_le second_le
    _ = radii coordinate := by rw [← add_mul, total, one_mul]

/-- The box grows with the radius of the decayed coordinates. -/
lemma coordinateBox_partialRadii_mono {small large : ℝ} (le_large : small ≤ large) :
    coordinateBox (partialRadii decays small bound) ⊆
      coordinateBox (partialRadii decays large bound) := by
  intro point member coordinate
  refine (member coordinate).trans ?_
  unfold partialRadii
  split_ifs
  exacts [le_large, le_rfl]

variable [Fintype ι] {loss : EuclideanSpace ℝ ι → ℝ} {damping : EuclideanSpace ℝ ι → ι → ℝ}

/-- Every coordinate of the damped gradient is locally Lipschitz. -/
theorem locallyLipschitz_dampedField (analytic : ∀ point, AnalyticAt ℝ loss point)
    (damping_lipschitz : ∀ coordinate, LocallyLipschitz fun point => damping point coordinate)
    (coordinate : ι) : LocallyLipschitz fun point : EuclideanSpace ℝ ι =>
      dampedField loss damping (WithLp.ofLp point) coordinate := by
  have slope : LocallyLipschitz fun point => gradient loss point coordinate :=
    ((EuclideanSpace.proj coordinate : EuclideanSpace ℝ ι →L[ℝ] ℝ).contDiff.comp
      (contDiff_gradient_of_analytic analytic)).locallyLipschitz
  exact (contDiff_mul (𝕜 := ℝ) (𝔸 := ℝ) (n := 1)).locallyLipschitz.comp
    ((damping_lipschitz coordinate).prodMk slope)

/-- **One Lipschitz constant for all coordinates of the damped gradient** on a compact set. -/
theorem exists_lipschitzOnWith_dampedField (analytic : ∀ point, AnalyticAt ℝ loss point)
    (damping_lipschitz : ∀ coordinate, LocallyLipschitz fun point => damping point coordinate)
    {region : Set (EuclideanSpace ℝ ι)} (compact : IsCompact region) :
    ∃ smoothness : ℝ≥0, ∀ coordinate, LipschitzOnWith smoothness
      (fun point => dampedField loss damping (WithLp.ofLp point) coordinate) region := by
  choose constant lipschitz using fun coordinate =>
    (locallyLipschitz_dampedField analytic damping_lipschitz
      coordinate).locallyLipschitzOn.exists_lipschitzOnWith_of_compact compact
  exact ⟨Finset.univ.sup constant, fun coordinate =>
    (lipschitz coordinate).weaken (Finset.le_sup (Finset.mem_univ coordinate))⟩

/-- **The damped gradient is bounded** on a compact set. -/
theorem exists_abs_dampedField_le (analytic : ∀ point, AnalyticAt ℝ loss point)
    (damping_lipschitz : ∀ coordinate, LocallyLipschitz fun point => damping point coordinate)
    {region : Set (EuclideanSpace ℝ ι)} (compact : IsCompact region) :
    ∃ size, 0 ≤ size ∧ ∀ point ∈ region, ∀ coordinate,
      |dampedField loss damping (WithLp.ofLp point) coordinate| ≤ size := by
  obtain ⟨size, size_le⟩ := compact.exists_bound_of_continuousOn
    (f := fun point => dampedField loss damping (WithLp.ofLp point))
    (continuous_pi fun coordinate => (locallyLipschitz_dampedField analytic damping_lipschitz
      coordinate).continuous).continuousOn
  exact ⟨max size 0, le_max_right _ _, fun point member coordinate =>
    (norm_le_pi_norm (dampedField loss damping (WithLp.ofLp point)) coordinate).trans
      ((size_le point member).trans (le_max_left _ _))⟩

/-- **Positive factors have a positive lower bound** on a compact set. -/
theorem exists_le_damping (damping_pos : ∀ point coordinate, 0 < damping point coordinate)
    (damping_le : ∀ point coordinate, damping point coordinate ≤ 1)
    (damping_lipschitz : ∀ coordinate, LocallyLipschitz fun point => damping point coordinate)
    {region : Set (EuclideanSpace ℝ ι)} (compact : IsCompact region) :
    ∃ least > 0, least ≤ 1 ∧ ∀ point ∈ region, ∀ coordinate,
      least ≤ damping point coordinate := by
  classical
  obtain ⟨least, least_pos, least_le⟩ := compact.exists_forall_le' (a := (0 : ℝ))
    (f := fun point => ∏ coordinate, damping point coordinate)
    (continuous_finsetProd _ fun coordinate _ =>
      (damping_lipschitz coordinate).continuous).continuousOn
    fun point _ => Finset.prod_pos fun coordinate _ => damping_pos point coordinate
  refine ⟨min least 1, lt_min least_pos one_pos, min_le_right _ _, fun point member coordinate =>
    (min_le_left _ _).trans ((least_le point member).trans ?_)⟩
  rw [← Finset.mul_prod_erase _ _ (Finset.mem_univ coordinate)]
  exact mul_le_of_le_one_right (damping_pos point coordinate).le (Finset.prod_le_one₀
    (fun other _ => (damping_pos point other).le) fun other _ => damping_le point other)

/-- **The radius of the decayed coordinates.** On the border of the box the decay is stronger than
the normalized damped gradient. -/
theorem exists_partialRadius (analytic : ∀ point, AnalyticAt ℝ loss point)
    (damping_lipschitz : ∀ coordinate, LocallyLipschitz fun point => damping point coordinate)
    (eps_pos : 0 < eps) (decay_pos : 0 < decay) {start : ι → ℝ}
    (inside : ∀ coordinate, decays coordinate → decay * |start coordinate| < 1) (bound : ℝ) :
    ∃ radius size : ℝ, decay * radius < 1 ∧
      (∀ coordinate, decays coordinate → |start coordinate| ≤ radius) ∧ 0 ≤ size ∧
      size / (size + eps) < decay * radius ∧
      ∀ point ∈ coordinateBox (partialRadii decays radius bound), ∀ coordinate,
        |dampedField loss damping (WithLp.ofLp point) coordinate| ≤ size := by
  obtain ⟨size, size_nonneg, size_le⟩ := exists_abs_dampedField_le analytic damping_lipschitz
    (isCompact_coordinateBox (partialRadii decays (1 / decay) bound))
  have quotient_lt : size / (size + eps) < 1 := (div_lt_one (by positivity)).2 (by linarith)
  have starts : ∀ᶠ radius in 𝓝[<] (1 / decay), ∀ coordinate, decays coordinate →
      |start coordinate| ≤ radius := eventually_all.2 fun coordinate => by
    by_cases decayed : decays coordinate
    · filter_upwards [Ioo_mem_nhdsLT ((lt_div_iff₀' decay_pos).2 (inside coordinate decayed))]
        with radius member _ using member.1.le
    · exact Eventually.of_forall fun _ holds => absurd holds decayed
  obtain ⟨radius, start_le, above, below⟩ := (starts.and (Ioo_mem_nhdsLT
    (div_lt_div_of_pos_right quotient_lt decay_pos))).exists
  exact ⟨radius, size, (lt_div_iff₀' decay_pos).1 below, start_le, size_nonneg,
    (div_lt_iff₀' decay_pos).1 above, fun point member =>
      size_le point (coordinateBox_partialRadii_mono below.le member)⟩

/-! The witnesses: the loss `0` on two coordinates of which the first is decayed, with the factors
`1`. -/

example := coordinateBox_partialRadii_mono (decays := fun index : Fin 2 => index = 0) (bound := 3)
  (one_le_two (α := ℝ))

example := locallyLipschitz_dampedField (loss := (0 : EuclideanSpace ℝ (Fin 2) → ℝ))
  (damping := fun _ _ => 1) (fun _ => analyticAt_const) (fun _ => LocallyLipschitz.const 1) 0

example := exists_lipschitzOnWith_dampedField (loss := (0 : EuclideanSpace ℝ (Fin 2) → ℝ))
  (damping := fun _ _ => 1) (fun _ => analyticAt_const) (fun _ => LocallyLipschitz.const 1)
  (isCompact_coordinateBox fun _ => 1)

example := exists_abs_dampedField_le (loss := (0 : EuclideanSpace ℝ (Fin 2) → ℝ))
  (damping := fun _ _ => 1) (fun _ => analyticAt_const) (fun _ => LocallyLipschitz.const 1)
  (isCompact_coordinateBox fun _ => 1)

example := exists_le_damping (damping := fun (_ : EuclideanSpace ℝ (Fin 2)) _ => 1)
  (fun _ _ => one_pos) (fun _ _ => le_rfl) (fun _ => LocallyLipschitz.const 1)
  (isCompact_coordinateBox fun _ => 1)

example := exists_partialRadius (loss := (0 : EuclideanSpace ℝ (Fin 2) → ℝ)) (eps := 1)
  (damping := fun _ _ => 1) (decay := 1) (decays := fun index => index = 0)
  (fun _ => analyticAt_const) (fun _ => LocallyLipschitz.const 1) one_pos one_pos
  (start := fun index => if index = 0 then 1 / 2 else 5) (fun index first => by
    rw [ite_eq_left (of_decide_eq_true first)]
    norm_num [abs_of_pos]) 7

end Transformer.Grokking.Protocol.AdamConvergence
