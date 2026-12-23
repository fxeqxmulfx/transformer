module

public import Transformer.Optimization.AnalyticLiftInequality

/-!
# The Łojasiewicz gradient inequality of a function analytic on finitely many pieces

Source: `lojasiewicz1963propriete` for one analytic function, proved in
`Landscape.Lojasiewicz.analytic_gradient_inequality`; `review/flat_spectrum.md`, items WD13 and
WD17, for the Lyapunov function of AdamW, which is analytic on every closed orthant but not
across the coordinate hyperplanes.

A gradient inequality `|f x - f z| ^ a ≤ C ‖∇f x‖` near `z` holds with every larger exponent,
because `|f x - f z| ≤ 1` near `z` (`gradient_inequality_mono`). So the exponent of one analytic
function may be taken in `[1/2, 1)` (`exists_gradient_inequality_of_analyticAt`).

Now let finitely many closed sets cover the space, and let `f` have on each of them the value and
the gradient of a function that is analytic at `z`
(`exists_gradient_inequality_of_finite_pieces`). A piece that does not contain `z` stays away from
a neighbourhood of `z`. A piece that contains `z` has the inequality of its own analytic function,
whose value at `z` is `f z`. The exponent for `f` is the largest exponent of the pieces and the
constant is the sum of their constants: the piece that contains `x` proves the inequality at `x`.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Filter Topology

/-- **A larger exponent and a larger constant**: a gradient inequality near `point` with the
exponent `lower ≥ 0` gives the one with every exponent `upper ≥ lower`, since the values near
`point` differ from the value at `point` by at most `1`. The slope is any function, so that the
inequality can be read on a piece with the gradient of another function. -/
theorem gradient_inequality_mono {X : Type*} [TopologicalSpace X] {value slope : X → ℝ}
    {point : X} {piece : Set X} {lower upper small large : ℝ}
    (continuous : ContinuousAt value point)
    (slope_nonneg : ∀ nearby, 0 ≤ slope nearby) (lower_nonneg : 0 ≤ lower)
    (exponents : lower ≤ upper) (constants : small ≤ large)
    (inequality : ∀ᶠ nearby in 𝓝 point, nearby ∈ piece →
      |value nearby - value point| ^ lower ≤ small * slope nearby) :
    ∀ᶠ nearby in 𝓝 point, nearby ∈ piece →
      |value nearby - value point| ^ upper ≤ large * slope nearby := by
  have close : ∀ᶠ nearby in 𝓝 point, |value nearby - value point| < 1 := by
    simpa only [Real.dist_eq] using Metric.tendsto_nhds.1 continuous 1 one_pos
  filter_upwards [inequality, close] with nearby bound near member
  calc |value nearby - value point| ^ upper ≤ |value nearby - value point| ^ lower :=
        Real.rpow_le_rpow_of_exponent_ge' (abs_nonneg _) near.le lower_nonneg exponents
    _ ≤ small * slope nearby := bound member
    _ ≤ large * slope nearby := mul_le_mul_of_nonneg_right constants (slope_nonneg nearby)

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]

/-- **Łojasiewicz's inequality with an exponent in `[1/2, 1)`** for a function that is analytic at
`point` of a finite-dimensional inner product space (`lojasiewicz1963propriete`). -/
theorem exists_gradient_inequality_of_analyticAt {value : E → ℝ} {point : E}
    (analytic : AnalyticAt ℝ value point) :
    ∃ exponent constant : ℝ, 1 / 2 ≤ exponent ∧ exponent < 1 ∧ 0 < constant ∧
      ∀ᶠ nearby in 𝓝 point,
        |value nearby - value point| ^ exponent ≤ constant * ‖gradient value nearby‖ := by
  obtain ⟨exponent, constant, positive, less, constant_pos, inequality⟩ :=
    Transformer.Optimization.HasAnalyticLift.analytic_local_fderiv_inequality analytic
  refine ⟨max (1 / 2) exponent, constant, le_max_left _ _, max_lt (by norm_num) less,
    constant_pos, ?_⟩
  have larger := gradient_inequality_mono (piece := Set.univ) analytic.continuousAt
    (fun nearby => norm_nonneg (gradient value nearby)) positive.le (le_max_right (1 / 2) exponent)
    le_rfl (inequality.mono fun nearby bound _ => by
      rwa [gradient, LinearIsometryEquiv.norm_map])
  exact larger.mono fun nearby bound => bound (Set.mem_univ nearby)

/-- **The gradient inequality of a function that is analytic on finitely many closed pieces.** The
closed sets `piece index` cover the space; on `piece index`, near `point`, the function has the
value and the gradient of `extension index`, which is analytic at `point`. Then
`|value nearby - value point| ^ exponent ≤ constant * ‖∇ value nearby‖` near `point`, with
`exponent` the largest exponent of the finitely many extensions and `constant` the sum of their
constants. -/
theorem exists_gradient_inequality_of_finite_pieces {index : Type*} [Finite index]
    {value : E → ℝ} {point : E} (continuous : ContinuousAt value point)
    {piece : index → Set E} (closed : ∀ position, IsClosed (piece position))
    (cover : ∀ nearby, ∃ position, nearby ∈ piece position)
    {extension : index → E → ℝ} (analytic : ∀ position, AnalyticAt ℝ (extension position) point)
    (agree : ∀ position, ∀ᶠ nearby in 𝓝 point, nearby ∈ piece position →
      value nearby = extension position nearby ∧
        gradient value nearby = gradient (extension position) nearby) :
    ∃ exponent constant : ℝ, 1 / 2 ≤ exponent ∧ exponent < 1 ∧ 0 < constant ∧
      ∀ᶠ nearby in 𝓝 point,
        |value nearby - value point| ^ exponent ≤ constant * ‖gradient value nearby‖ := by
  cases nonempty_fintype index
  have nonempty : (Finset.univ : Finset index).Nonempty :=
    let ⟨position, _⟩ := cover point
    ⟨position, Finset.mem_univ position⟩
  choose exponent constant half less constant_pos inequality using fun position =>
    exists_gradient_inequality_of_analyticAt (analytic position)
  have largest (position : index) : exponent position ≤ Finset.univ.sup' nonempty exponent :=
    Finset.le_sup' exponent (Finset.mem_univ position)
  refine ⟨Finset.univ.sup' nonempty exponent, ∑ position, constant position, ?_,
    (Finset.sup'_lt_iff nonempty).2 fun position _ => less position,
    Finset.sum_pos (fun position _ => constant_pos position) nonempty, ?_⟩
  · obtain ⟨position, _⟩ := cover point
    exact (half position).trans (largest position)
  have pieces (position : index) : ∀ᶠ nearby in 𝓝 point, nearby ∈ piece position →
      |value nearby - value point| ^ Finset.univ.sup' nonempty exponent ≤
        (∑ position, constant position) * ‖gradient value nearby‖ := by
    refine gradient_inequality_mono continuous (fun nearby => norm_nonneg _)
      (one_half_pos.le.trans (half position)) (largest position)
      (Finset.single_le_sum (fun other _ => (constant_pos other).le) (Finset.mem_univ position)) ?_
    by_cases member : point ∈ piece position
    · have base := ((agree position).self_of_nhds member).1
      filter_upwards [agree position, inequality position] with nearby same bound inside
      rwa [(same inside).1, (same inside).2, base]
    · filter_upwards [(closed position).isOpen_compl.mem_nhds member] with nearby outside inside
      exact absurd inside outside
  filter_upwards [eventually_all.2 pieces] with nearby bound
  obtain ⟨position, member⟩ := cover nearby
  exact bound position member

/-! The witnesses: the constant function `0` on the line, on the whole line as one piece and on the
two closed half-lines. -/

example := gradient_inequality_mono (value := fun _ : ℝ => (0 : ℝ)) (slope := fun _ => 1)
  (point := 0) (piece := Set.univ) (lower := 1 / 2) (upper := 3 / 4) (small := 1) (large := 2)
  continuousAt_const (fun _ => zero_le_one) (by norm_num) (by norm_num) (by norm_num)
  (Eventually.of_forall fun _ _ => by simp)

example := exists_gradient_inequality_of_analyticAt (value := fun point : ℝ => point) (point := 0)
  analyticAt_id

example := exists_gradient_inequality_of_finite_pieces (index := Bool)
  (value := fun _ : ℝ => (0 : ℝ)) (point := 0) continuousAt_const
  (piece := fun position => if position then Set.Ici 0 else Set.Iic 0)
  (fun position => by cases position <;> simp [isClosed_Iic, isClosed_Ici])
  (fun nearby => (le_total 0 nearby).elim (fun right => ⟨true, by simpa using right⟩)
    fun left => ⟨false, by simpa using left⟩)
  (extension := fun _ _ => 0) (fun _ => analyticAt_const)
  (fun _ => Eventually.of_forall fun _ _ => ⟨rfl, rfl⟩)

end Transformer.Grokking.Protocol.AdamConvergence
