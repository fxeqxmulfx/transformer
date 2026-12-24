module

public import Transformer.CapriMilli.V3.ExistsTraining
public import Transformer.CapriMilli.V3.RightConditions
public import Transformer.Grokking.Protocol.AdamConvergence.RegionFaces

/-!
# Capri-Milli v3 trained from a walled region of right weights

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `train_division`;
`experiments/capri_milli_v2/capri_milli_v2.cu`, `adamw`, `finish_backward` and `initial`, which v3
shares; `review/flat_spectrum.md`, items WD13 and WD17, for the energy. The theorems are not in the
source.

`EndsRight` says of a run that all `903264` answers are right after every update and at the limit,
`EscapesRight` that they are right until an offset of LeRoPE or a gain of SSMax reaches `bound`.

`exists_starts_endsRight_or_escapesRight` is the condition: a compact region of right weights in the
open box of the decay, a wall of the energy `meanLoss + ε Σ h` on its frontier, and an initial point
(offsets `0`, gains `1`) inside it below the wall. Then with positive probability of the start, for
every small rate, the run ends at right answers. AdamW does not pull the offsets and the gains back,
so the theorem allows holes in the wall where one of them is at least `bound`. With a hole the run
may escape instead; with a complete wall it does not.

**What the condition is.** The energy and the answers of given weights can be computed, but a wall
is a statement about all points of a frontier, in `405664` dimensions at the trained shape. With
holes the hypotheses hold for the trained shape with all triples seen, a small decay and a small `ε`
(`RightTable`). A region with a complete wall is not known for any constants, and such a wall is
above the initial point by at most what turning one band of LeRoPE less adds to the mean loss
(`RightRoom`). That this is little was measured on three trained networks, which are not initial
points, and is not proved. The starts already answer everything right, the probability is only
positive, and the bound of the rate is not computed. A run that ends at wrong answers starts outside
`starts`, has a rate that is not below `rateBound`, or escapes.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Filter Topology
open Grokking.FlatSpectrum.DivisionSum (Question)
open Grokking.Protocol (Hyper)
open Grokking.Protocol.AdamConvergence

variable {shape : Shape} {activationBound beta1 beta2 eps decay bound : ℝ}

/-- **A run that ends at right answers**: after every update the network answers all `903264`
triples right, and the weights converge to weights that do. -/
def EndsRight (activationBound : ℝ) (path : ℕ → Weights (divisionShape shape)) : Prop :=
  (∀ step question, AnswersRight activationBound (path step) question) ∧
    ∃ limit : Weights (divisionShape shape), Tendsto path atTop (𝓝 limit) ∧
      ∀ question, AnswersRight activationBound limit question

/-- A run in which an offset of LeRoPE or a gain of SSMax reaches `bound` in absolute value, with
all `903264` answers right before that update. -/
def EscapesRight (activationBound bound : ℝ) (path : ℕ → Weights (divisionShape shape)) : Prop :=
  ∃ step, (∃ coordinate, ¬ decays coordinate ∧ bound ≤ |path step coordinate|) ∧
    ∀ past < step, ∀ question, AnswersRight activationBound (path past) question

/-- A path in a region of right weights that converges in it ends right. -/
theorem endsRight_of_mem {region : Set (EuclideanSpace ℝ (Coordinate (divisionShape shape)))}
    (right : region ⊆ rightWeights shape activationBound) {path : ℕ → Weights (divisionShape shape)}
    (stays : ∀ step, WithLp.toLp 2 (path step) ∈ region)
    {limit : EuclideanSpace ℝ (Coordinate (divisionShape shape))} (limit_mem : limit ∈ region)
    (converges : Tendsto (fun step => WithLp.toLp 2 (path step)) atTop (𝓝 limit)) :
    EndsRight activationBound path :=
  ⟨fun step => right (stays step), WithLp.ofLp limit,
    ((PiLp.continuous_ofLp 2 _).tendsto limit).comp converges, right limit_mem⟩

/-- The weights of the full-batch run, as points of the Euclidean space, are the path of the
partially decayed AdamW on the capped gradient of the mean loss. -/
theorem partialAdamPath_eq_fullBatchPath (activationBound : ℝ) (seen : Finset Question)
    (hyper : Hyper) (start : Weights (divisionShape shape)) :
    partialAdamPath hyper decays (dampedField (meanLoss activationBound seen) fun point =>
      offsetDamping (WithLp.ofLp (gradient (meanLoss activationBound seen) point))) start =
        fun step => WithLp.toLp 2 (fullBatchPath activationBound seen hyper start step) :=
  rfl

/-- **(1) A walled region of right weights below an initial point ends training at right answers.**

Take a compact region of weights whose decayed coordinates are in the open box of the decay and with
which the network answers every triple right. Let the energy `meanLoss + ε Σ h` be at least
`barrier` on its frontier, but for points where an offset or a gain has reached `bound` (`wall`),
and let some interior point with the offsets `0` and the gains `1` have an energy below
`level < barrier`. Then there are an open set of starts, of positive probability under
Capri-Initialization v1, and one bound of the rate for all of them. From each of these starts, for
each rate below the bound, the full-batch AdamW ends at right answers, or an offset or a gain
reaches `bound` after right answers up to then. The second case needs a hole of the wall: a point of
the frontier with an energy below `barrier`. If the energy is at least `barrier` on the whole
frontier, every one of these runs ends at right answers. -/
theorem exists_starts_endsRight_or_escapesRight (seen : Finset Question) (warmup : ℕ)
    (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1) (beta2_nonneg : 0 ≤ beta2)
    (beta2_lt : beta2 < 1) (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    {region : Set (EuclideanSpace ℝ (Coordinate (divisionShape shape)))}
    (compact : IsCompact region)
    (inside : ∀ point ∈ region, ∀ i, decays i → decay * |point i| < 1)
    (right : region ⊆ rightWeights shape activationBound) {level barrier : ℝ}
    (gap : level < barrier)
    (wall : ∀ point ∈ frontier region,
      barrier ≤ energy (meanLoss activationBound seen) decays eps decay point ∨
        ∃ i, ¬ decays i ∧ bound ≤ |point i|)
    {variance : Coordinate (divisionShape shape) → NNReal}
    (variance_pos : ∀ i, decays i → 0 < variance i)
    {witness : EuclideanSpace ℝ (Coordinate (divisionShape shape))}
    (interior_mem : witness ∈ interior region)
    (below : energy (meanLoss activationBound seen) decays eps decay witness < level)
    (offsets : ∀ band, witness (.offset band) = 0)
    (gains : ∀ block head, witness (.gain block head) = 1) :
    ∃ starts : Set (Weights (divisionShape shape)), IsOpen starts ∧ WithLp.ofLp witness ∈ starts ∧
      0 < initialLaw decays variance (undecayedStart (divisionShape shape)) starts ∧
      ∃ rateBound > 0, ∀ rate, 0 < rate → rate < rateBound → ∀ start ∈ starts,
        let path := fullBatchPath activationBound seen
          ⟨rate, warmup, beta1, beta2, eps, decay⟩ start
        EndsRight activationBound path ∨ EscapesRight activationBound bound path ∧
          ∃ point ∈ frontier region,
            energy (meanLoss activationBound seen) decays eps decay point < barrier ∧
              ∃ i, ¬ decays i ∧ bound ≤ |point i| := by
  have analytic := analyticAt_meanLoss (shape := shape) activationBound seen
  set good : Set (Weights (divisionShape shape)) := {start | WithLp.toLp 2 start ∈ region ∧
    energy (meanLoss activationBound seen) decays eps decay (WithLp.toLp 2 start) ≤ level}
  have near : interior good ∈ 𝓝 (WithLp.ofLp witness) := interior_mem_nhds.2
    (region_sublevel_mem_nhds (continuous_iff_continuousAt.2 fun point =>
      (analytic point).continuousAt) decay_pos inside interior_mem below)
  have agrees (i : Coordinate (divisionShape shape)) (free : ¬ decays i) :
      WithLp.ofLp witness i = undecayedStart (divisionShape shape) i := by
    cases i <;> first | exact offsets _ | exact gains _ _ | exact absurd rfl free
  obtain ⟨rateBound, rateBound_pos, runs⟩ := partialAdamW_converges_or_escapes analytic decays
    (fun _ => offsetDamping_pos _) (fun _ => offsetDamping_le_one _)
    (fun _ _ => offsetDamping_of_decays _) (locallyLipschitz_meanLoss_damping activationBound seen)
    warmup beta1_nonneg beta1_lt beta2_nonneg beta2_lt eps_pos decay_pos compact inside gap wall
  refine ⟨interior good, isOpen_interior, mem_of_mem_nhds near,
    initialLaw_pos_of_mem_nhds decays variance_pos agrees near, rateBound, rateBound_pos,
    fun rate rate_pos rate_lt start member => ?_⟩
  obtain ⟨start_mem, start_le⟩ : start ∈ good := interior_subset member
  have run := runs rate rate_pos rate_lt start start_mem start_le
  simp only [partialAdamPath_eq_fullBatchPath] at run
  generalize fullBatchPath activationBound seen ⟨rate, warmup, beta1, beta2, eps, decay⟩ start =
    path at run ⊢
  exact run.imp (fun ⟨stays, _, limit_mem, converges, _⟩ =>
      endsRight_of_mem right stays limit_mem converges)
    (And.imp_left fun ⟨step, reached, before⟩ =>
      ⟨step, reached, fun past earlier => right (before past earlier)⟩)

/-! The witnesses: a run that rests at the weights of `exists_trained_seenSpread`, which are right.
The hypotheses of `exists_starts_endsRight_or_escapesRight` are discharged in `RightTable.lean`, in
the proof of `exists_starts_endsRight_or_escapesRight_of_energy_lt`, for the region of the low
energies, and there in an example for hand-written weights of the trained shape. -/

example : ∃ weights : Weights trainedShape,
    EndsRight (shape := trainedShape) 6 fun _ => weights := by
  obtain ⟨weights, -, -, spread⟩ := exists_trained_seenSpread (activationBound := 6) (by norm_num)
  exact ⟨weights, endsRight_of_mem (shape := trainedShape) (region := {WithLp.toLp 2 weights})
    (Set.singleton_subset_iff.2 (mem_rightWeights_of_seenSpread (shape := trainedShape)
      (spread Finset.univ exists_mem_univ_cell))) (fun _ => rfl) rfl tendsto_const_nhds⟩

end Transformer.CapriMilli.V3
