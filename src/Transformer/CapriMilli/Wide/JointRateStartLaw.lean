module

public import Transformer.CapriMilli.Wide.JointRateMost
public import Transformer.CapriMilli.Wide.JointRateSquares

/-!
# A much wider Capri-Milli at one learning rate: most starts are good

`exists_rateStart`: with enough channels most random starts satisfy `RateStart`, for a share of the
gap and a radius that do not depend on the number of units, if

* the numbers of the table have the variance `level · eps`, with `eps` that of RMSNorm;
* the queries, keys, values and `Out` start small together: `C⁴` times the product of the two
  variances is at most `level · eps · chance² / 5000`, for `C` channels;
* the variance of `Down` is at most some number over the square of the number of units.

`Up` may have any positive variance. Each group of `903264` units is good with a high probability,
so at least half of the groups are (`measure_most_le`), and `near_of_groups` gives the rest.

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `initial`, which
`experiments/capri_milli_v3` shares, for the independent Gaussian draws, the offsets `0` and the
gains `1`. The variances are chosen by hand: the program has `1 / 128` for all of them.
-/

@[expose] public section

open MeasureTheory
open Transformer.Capri (rowEps)
open Transformer.CapriMilli.V3
open Transformer.Grokking.Protocol.AdamConvergence (initialLaw isProbabilityMeasure_initialLaw
  undecayedStart)

namespace Transformer.CapriMilli.Wide

variable {heads bands units : ℕ+}

theorem card_channel_widened : Fintype.card
    (Capri.Channel (divisionShape (widened heads bands units)).toShape) = channelsOf heads bands :=
  card_channel _

/-- The sum of one number over the entries of a square matrix. -/
theorem sum_channels (value : ℝ) :
    (∑ _output : Capri.Channel (divisionShape (widened heads bands units)).toShape,
      ∑ _input : Capri.Channel (divisionShape (widened heads bands units)).toShape, value) =
        (channelsOf heads bands : ℝ) ^ 2 * value := by
  rw [Finset.sum_const, Finset.sum_const, Finset.card_univ, card_channel_widened, nsmul_eq_mul,
    nsmul_eq_mul]
  ring

/-- The matrix `Down` starts small enough, except with a small probability. -/
theorem down_event {table attention out up down : NNReal} {spread chance : ℝ}
    (spread_pos : 0 < spread)
    (small : ((units : ℕ) : ℝ) ^ 2 * down ≤ chance * spread / channelsOf heads bands) :
    initialLaw decays (startVariance table attention out up down)
        (undecayedStart (divisionShape (widened heads bands units)))
        {weights | spread ≤ (units : ℕ) * ‖lastDown weights‖ ^ 2} ≤ ENNReal.ofReal chance := by
  have count_pos : (0 : ℝ) < (units : ℕ) := by exact_mod_cast units.pos
  have channels := channelsOf_pos heads bands
  have event := initialLaw_matrix_le (startVariance table attention out up down)
    (undecayedStart (divisionShape (widened heads bands units)))
    (entry := fun input output => .down (lastBlock _) input output)
    (by rintro ⟨input, output⟩ ⟨other_input, other_output⟩ same; simpa using same)
    (fun _ _ => rfl) (bound := spread / (units : ℕ)) (by positivity)
  refine (measure_mono fun weights large => ?_).trans (event.trans (ENNReal.ofReal_le_ofReal ?_))
  · change spread / (units : ℕ) ≤ _
    rw [div_le_iff₀ count_pos]
    refine (Set.mem_ofPred.1 large).trans_eq ?_
    rw [EuclideanSpace.real_norm_sq_eq, Fintype.sum_prod_type, mul_comm]
    rfl
  · have total : (∑ input : Capri.Inner (divisionShape (widened heads bands units)).toShape,
        ∑ output : Capri.Channel (divisionShape (widened heads bands units)).toShape,
          ((startVariance table attention out up down
            (.down (lastBlock (divisionShape (widened heads bands units))) input output) : NNReal) :
              ℝ)) = (units : ℕ) * (channelsOf heads bands * down) := by
      simp only [startVariance, Finset.sum_const, Finset.card_univ, nsmul_eq_mul, Fintype.card_fin]
      exact congrArg (fun channels : ℕ => ((units : ℕ) : ℝ) * (channels * down))
        (card_channel_widened (units := units))
    rw [total, div_le_iff₀ (by positivity)]
    rw [le_div_iff₀ channels] at small
    refine le_of_mul_le_mul_right (le_trans (le_of_eq ?_) (small.trans_eq ?_)) count_pos
    · ring
    · field_simp

/-- **Most starts are good**, with a share and a radius that the units do not change. -/
theorem exists_rateStart {chance : ℝ} (chance_pos : 0 < chance) :
    ∃ channelBound : ℕ, ∀ heads bands : ℕ+, channelBound ≤ channelsOf heads bands →
      ∀ {activationBound : ℝ}, 0 < activationBound → ∀ {level : ℝ}, 0 < level → level ≤ 1 / 8 →
      ∀ table attention out up : NNReal, (table : ℝ) = level * rowEps → 0 < attention → 0 < out →
      0 < up → (channelsOf heads bands : ℝ) ^ 4 * (attention * out) ≤
        level * rowEps * chance ^ 2 / 5000 → ∀ spread : ℝ, 0 < spread →
      ∃ share > 0, ∃ radius > 0, ∃ downBound > 0, ∀ units : ℕ+, (groupSize : ℕ) ≤ units →
      ∀ down : NNReal, ((units : ℕ) : ℝ) ^ 2 * down ≤ downBound → ∃ total : ℝ, 0 ≤ total ∧
        initialLaw decays (startVariance table attention out up down)
          (undecayedStart (divisionShape (widened heads bands units))) {start |
            ¬ (RateStart activationBound (rowSize level (channelsOf heads bands)) share radius
              spread start ∧ decayedSquares start ≤ total)} ≤ ENNReal.ofReal chance := by
  set part := chance / 16 with part_eq
  have part_pos : 0 < part := by positivity
  obtain ⟨channelBound, fits⟩ := exists_channels_fit part_pos
  refine ⟨channelBound, fun heads bands wide activationBound bound_pos level level_pos level_le
    table attention out up table_eq attention_pos out_pos up_pos little spread spread_pos => ?_⟩
  have eps_pos := rowEps_pos
  have channels := channelsOf_pos heads bands
  have table_pos : 0 < table := by
    rw [← NNReal.coe_pos, table_eq]
    positivity
  have attention_real : (0 : ℝ) < attention := attention_pos
  have value_eq : valueVariance (startVariance (heads := heads) (bands := bands)
      (units := groupSize) table attention out up 0) (lastBlock _) =
        (channelsOf heads bands : ℝ) ^ 2 * attention :=
      sum_channels (heads := heads) (bands := bands) (units := groupSize) (attention : ℝ)
  have out_eq : outVariance (startVariance (heads := heads) (bands := bands)
      (units := groupSize) table attention out up 0) (lastBlock _) =
        (channelsOf heads bands : ℝ) ^ 2 * out :=
      sum_channels (heads := heads) (bands := bands) (units := groupSize) (out : ℝ)
  have fit := fits (widened heads bands groupSize) wide level level_pos
    (startVariance table attention out up 0)
    (undecayedStart (divisionShape (widened heads bands groupSize))) (fun _ _ => table_eq)
    (by rw [value_eq]; positivity) (by
      rw [value_eq, out_eq]
      have : 0 ≤ level * rowEps * chance ^ 2 := by positivity
      rw [part_eq]
      linarith)
  obtain ⟨good, good_closed, seldom, radius, radius_pos, gap, gap_pos, near⟩ := exists_good
    (heads := heads) (bands := bands) (few := groupSize) le_rfl bound_pos table_pos attention_pos
      out_pos up_pos part_pos fit
  refine ⟨gap ^ 2 / (4 * 903264), by positivity, radius, radius_pos,
    chance / 4 * spread / channelsOf heads bands, by positivity,
    fun units enough down down_le => ?_⟩
  set variance := startVariance (heads := heads) (bands := bands) (units := units) table attention
    out up down with variance_eq
  set law := initialLaw decays variance (undecayedStart (divisionShape (widened heads bands units)))
    with law_eq
  set spent := ∑ place ∈ Finset.univ.filter fun place => decays place, (variance place : ℝ)
    with spent_eq
  have spent_nonneg : 0 ≤ spent := Finset.sum_nonneg fun _ _ => NNReal.coe_nonneg _
  set total := 4 * spent / chance + 1 with total_eq
  have total_pos : 0 < total := by positivity
  refine ⟨total, total_pos.le, ?_⟩
  have groups : Nonempty (Fin ((units : ℕ) / groupSize)) :=
    ⟨⟨0, Nat.div_pos enough (PNat.pos _)⟩⟩
  have group_event := measure_most_le (law := law)
    (good := fun each => groupNetwork each ⁻¹' good) (fun each =>
      good_closed.measurableSet.preimage (measurable_thinned _)) (chance :=
        ENNReal.ofReal (2 * part)) fun each => by
      refine (le_of_eq (Measure.map_apply (μ := law) (measurable_thinned (groupOf each))
        good_closed.measurableSet.compl).symm).trans ?_
      exact (congrArg (fun measure => measure goodᶜ) (startLaw_map_thinned
        (groupOf_injective_right each) table attention out up down)).trans_le seldom
  have down_event := down_event (table := table) (attention := attention) (out := out) (up := up)
    (chance := chance / 4) spread_pos down_le
  have total_event := initialLaw_sum_sq_le (decayed := decays) variance
    (undecayedStart (divisionShape (widened heads bands units)))
    (places := Finset.univ.filter fun place => decays place)
    (fun place member => (Finset.mem_filter.1 member).2) total_pos
  have total_small : spent / total ≤ chance / 4 := by
    rw [div_le_iff₀ total_pos, total_eq]
    have : chance / 4 * (4 * spent / chance + 1) = spent + chance / 4 := by field_simp
    linarith
  refine (measure_mono_ae (t := {weights | ¬ ∃ chosen : Finset (Fin ((units : ℕ) / groupSize)),
    Fintype.card (Fin ((units : ℕ) / groupSize)) ≤ 2 * chosen.card ∧
      ∀ each ∈ chosen, weights ∈ groupNetwork each ⁻¹' good} ∪
        ({weights | spread ≤ (units : ℕ) * ‖lastDown weights‖ ^ 2} ∪
          {weights | total ≤ ∑ place ∈ Finset.univ.filter fun place => decays place,
            weights place ^ 2})) ?_).trans ?_
  · filter_upwards [ae_agrees decays variance (undecayedStart _)] with weights agrees bad
    by_contra outside
    simp only [Set.mem_union, not_or, Set.mem_ofPred_eq, not_not, not_le] at outside
    obtain ⟨⟨chosen, most, inside⟩, small, bounded⟩ := outside
    refine bad ⟨⟨fun other close => near_of_groups enough level_pos level_le radius_pos.le
      gap_pos.le most (fun each member => near _ (inside each member)) close, small.le,
        fun coordinate undecayed => ?_⟩, ?_⟩
    · rw [agrees coordinate undecayed]
      exact abs_undecayedStart_le_one coordinate
    · rw [decayedSquares, ← Finset.sum_filter]
      exact bounded.le
  · refine (measure_union_le _ _).trans ((add_le_add group_event ((measure_union_le _ _).trans
      (add_le_add down_event (total_event.trans (ENNReal.ofReal_le_ofReal total_small))))).trans ?_)
    rw [← ENNReal.ofReal_ofNat 2, ← ENNReal.ofReal_mul (by norm_num), ← ENNReal.ofReal_add
      (by positivity) (by positivity), ← ENNReal.ofReal_add (by positivity) (by positivity)]
    refine ENNReal.ofReal_le_ofReal ?_
    rw [part_eq]
    linarith

end Transformer.CapriMilli.Wide
