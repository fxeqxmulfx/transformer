module

public import Transformer.Grokking.Protocol.AdamConvergence.RegionDefs

/-!
# The start of Capri-Initialization is in an open set with positive probability

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, the initialization that
`experiments/capri_milli_v3` shares. The law `initialLaw` of the start is a product of nondegenerate
centered Gaussians on the decayed coordinates and of fixed numbers on the others. A neighbourhood of
a point contains a product of open sets around it. A nondegenerate Gaussian gives a positive
probability to every open set that is not empty, and a fixed number is in each open set around it.
So a neighbourhood of a point with the fixed values on the undecayed coordinates has positive
probability (`initialLaw_pos_of_mem_nhds`).

The starts in a region whose energy is at most a level contain a neighbourhood of every point of the
interior with less energy (`region_sublevel_mem_nhds`), and so have positive probability when one of
these points has the fixed values (`initialLaw_region_pos`).
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Filter Topology MeasureTheory ProbabilityTheory

variable {ι : Type*} [Fintype ι]

/-- **A neighbourhood of a point with the fixed values has positive probability.** -/
theorem initialLaw_pos_of_mem_nhds (decays : ι → Bool) {variance : ι → NNReal}
    (variance_pos : ∀ i, decays i → 0 < variance i) {fixed witness : ι → ℝ}
    (agrees : ∀ i, ¬ decays i → witness i = fixed i) {starts : Set (ι → ℝ)}
    (near : starts ∈ 𝓝 witness) : 0 < initialLaw decays variance fixed starts := by
  rw [nhds_pi, Filter.mem_pi'] at near
  obtain ⟨indices, sides, sides_near, product_subset⟩ := near
  have each : ∀ coordinate, SigmaFinite (if decays coordinate then
      gaussianReal 0 (variance coordinate) else Measure.dirac (fixed coordinate)) :=
    fun coordinate => by split_ifs <;> infer_instance
  refine lt_of_lt_of_le ?_ (measure_mono ((Set.pi_mono' (fun _ _ => subset_rfl)
    (Set.subset_univ (indices : Set ι))).trans product_subset))
  rw [initialLaw, Measure.pi_pi]
  refine CanonicallyOrderedAdd.prod_pos.2 fun coordinate _ => ?_
  split_ifs with decayed
  · exact (gaussianReal_absolutelyContinuous' 0 (variance_pos coordinate decayed).ne').pos_mono
      (Measure.measure_pos_of_mem_nhds volume (sides_near coordinate))
  · rw [Measure.dirac_apply_of_mem (agrees coordinate decayed ▸
      mem_of_mem_nhds (sides_near coordinate))]
    exact one_pos

/-- **The starts in the region below the level surround each such point of its interior.** -/
theorem region_sublevel_mem_nhds {loss : EuclideanSpace ℝ ι → ℝ} (continuous : Continuous loss)
    {decays : ι → Bool} {eps decay level : ℝ} (decay_pos : 0 < decay)
    {region : Set (EuclideanSpace ℝ ι)}
    (inside : ∀ point ∈ region, ∀ i, decays i → decay * |point i| < 1)
    {witness : EuclideanSpace ℝ ι} (interior_mem : witness ∈ interior region)
    (below : energy loss decays eps decay witness < level) :
    {start | WithLp.toLp 2 start ∈ region ∧
      energy loss decays eps decay (WithLp.toLp 2 start) ≤ level} ∈ 𝓝 (WithLp.ofLp witness) := by
  have low : ∀ᶠ nearby in 𝓝 witness, energy loss decays eps decay nearby ≤ level :=
    ((continuousAt_energy continuous.continuousAt eps decay_pos
      (inside witness (interior_subset interior_mem))).eventually_lt_const below).mono
        fun _ => le_of_lt
  exact (PiLp.continuous_toLp 2 _).continuousAt.preimage_mem_nhds
    (inter_mem (mem_interior_iff_mem_nhds.1 interior_mem) low)

/-- **Right starts have positive probability.** If some point of the interior of the region with
energy below `level` has the fixed values on the undecayed coordinates, the starts inside the region
below the level have positive probability. -/
theorem initialLaw_region_pos {loss : EuclideanSpace ℝ ι → ℝ} (continuous : Continuous loss)
    (decays : ι → Bool) {variance : ι → NNReal} (variance_pos : ∀ i, decays i → 0 < variance i)
    {fixed : ι → ℝ} {eps decay level : ℝ} (decay_pos : 0 < decay)
    {region : Set (EuclideanSpace ℝ ι)}
    (inside : ∀ point ∈ region, ∀ i, decays i → decay * |point i| < 1)
    {witness : EuclideanSpace ℝ ι} (interior_mem : witness ∈ interior region)
    (below : energy loss decays eps decay witness < level)
    (agrees : ∀ i, ¬ decays i → witness i = fixed i) :
    0 < initialLaw decays variance fixed {start | WithLp.toLp 2 start ∈ region ∧
      energy loss decays eps decay (WithLp.toLp 2 start) ≤ level} :=
  initialLaw_pos_of_mem_nhds decays variance_pos (witness := WithLp.ofLp witness) agrees
    (region_sublevel_mem_nhds continuous decay_pos inside interior_mem below)

/-! The witness: the loss `(x₀ x₁ - 1)²` on two coordinates, of which the first is decayed and
starts from a standard Gaussian and the second starts at `1`. The point `(0, 1)` has the energy `1`,
and the closed ball of radius `1/2` around it is in the open box of the decay `1`. -/

/-- In the ball of radius `1/2` around `(0, 1)` the first coordinate is in the open box of the
decay `1`. -/
lemma decayed_of_mem_closedBall_zero_one {point : EuclideanSpace ℝ (Fin 2)}
    (member : point ∈ Metric.closedBall (WithLp.toLp 2 ![0, 1]) (1 / 2)) (index : Fin 2)
    (first : (decide (index = 0) : Bool)) : 1 * |point index| < 1 := by
  obtain rfl := of_decide_eq_true first
  have near := (PiLp.norm_apply_le (point - WithLp.toLp 2 ![0, 1]) 0).trans
    (mem_closedBall_iff_norm.1 member)
  rw [PiLp.sub_apply, Real.norm_eq_abs] at near
  norm_num at near ⊢
  linarith

example := initialLaw_pos_of_mem_nhds (fun index : Fin 2 => index = 0) (variance := fun _ => 1)
  (fun _ _ => one_pos) (fixed := 1) (witness := ![0, 1])
  (fun index second => by fin_cases index <;> simp_all)
  (Metric.ball_mem_nhds (![0, 1] : Fin 2 → ℝ) one_pos)

example := initialLaw_region_pos (loss := fun point : EuclideanSpace ℝ (Fin 2) =>
    (point 0 * point 1 - 1) ^ 2)
  (continuous_iff_continuousAt.2 fun point => (analyticAt_product_loss point).continuousAt)
  (fun index => index = 0) (variance := fun _ => 1) (fun _ _ => one_pos) (fixed := 1) (eps := 1)
  (decay := 1) (level := 2) one_pos (region := Metric.closedBall (WithLp.toLp 2 ![0, 1]) (1 / 2))
  (fun _ member => decayed_of_mem_closedBall_zero_one member) (witness := WithLp.toLp 2 ![0, 1])
  (mem_interior_iff_mem_nhds.2 (Metric.closedBall_mem_nhds _ (by norm_num)))
  (by norm_num [energy, Fin.sum_univ_two, Transformer.Grokking.FlatSpectrum.Training.adamPenalty])
  (fun index second => by fin_cases index <;> simp_all)

end Transformer.Grokking.Protocol.AdamConvergence
