module

public import Transformer.CapriMilli.Wide.JointPaceSlow
public import Transformer.CapriMilli.Wide.JointPaceStart

/-!
# A much wider Capri-Milli, all weights trained together: the loss falls below any threshold

`exists_low_loss`: one block and one pass of Capri-Milli v3, at least one unit of the feed-forward
layer for each question, enough channels, and a start with small variances of the table, the values
and `Out` (`JointPaceStart.lean`). Then for every small decay and rate there is a step `first`, and
for every later step `last` a bound of the paces, such that for most starts, along every schedule
that is slow at first (`SlowAtFirst`) at once, the loss of all weights is below the threshold at all
steps from `first` to `last`. How many channels are enough depends on the threshold and on the part
of the starts that is left out.

The run in which the last matrix alone moves has this (`JointPaceLimit.lean`), and the loss after a
number of steps is continuous in the paces (`JointPaceSlow.lean`).

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`, in the real arithmetic
of `CapriMilli.V3`; the training and the start are chosen here.
-/

@[expose] public section

open Filter MeasureTheory Topology
open Transformer.Capri (rowEps)
open Transformer.CapriMilli.V3
open Transformer.Grokking.FlatSpectrum.DivisionSum (Question)
open Transformer.Grokking.Protocol.AdamConvergence (initialLaw isProbabilityMeasure_initialLaw
  undecayedStart)

namespace Transformer.CapriMilli.Wide

/-- With enough channels one write reaches a loss below any threshold. -/
theorem exists_channels_reach_lt {threshold : ℝ} (threshold_pos : 0 < threshold) :
    ∃ channelBound : ℕ, ∀ channels ≥ channelBound,
      96 * Real.exp (-((channels : ℝ) / 32)) < threshold := by
  have falls : Tendsto (fun channels : ℕ => 96 * Real.exp (-((channels : ℝ) / 32))) atTop
      (𝓝 (96 * 0)) := (Real.tendsto_exp_neg_atTop_nhds_zero.comp
    (tendsto_natCast_atTop_atTop.atTop_div_const (by norm_num : (0 : ℝ) < 32))).const_mul 96
  rw [mul_zero] at falls
  exact eventually_atTop.1 (falls.eventually_lt_const threshold_pos)

/-- Variances that `exists_low_loss` allows, for every shape: `1` for the matrices, `eps / 24` for
the table and a small number for `Out`. -/
theorem exists_quiet_variance (shape : Shape) {limit : ℝ} (limit_pos : 0 < limit) :
    ∃ variance : Coordinate (divisionShape shape) → NNReal,
      (∀ coordinate, 0 < variance coordinate) ∧
      (∀ token channel, (variance (.table token channel) : ℝ) = rowEps / 24) ∧
      valueVariance variance (lastBlock _) * outVariance variance (lastBlock _) ≤ limit := by
  set count := (Fintype.card (Capri.Channel (divisionShape shape).toShape) : ℝ) with count_eq
  set small : ℝ := limit / (count ^ 4 + 1) with small_eq
  have small_pos : 0 < small := by positivity
  have eps_pos : (0 : ℝ) < rowEps / 24 := div_pos rowEps_pos (by norm_num)
  refine ⟨fun
    | .table _ _ => ⟨rowEps / 24, eps_pos.le⟩
    | .out _ _ _ => ⟨small, small_pos.le⟩
    | _ => 1, fun coordinate => ?_, fun _ _ => rfl, ?_⟩
  · cases coordinate
    case table => exact eps_pos
    case out => exact small_pos
    all_goals exact one_pos
  · simp only [valueVariance, outVariance, NNReal.coe_one, Finset.sum_const,
      Finset.card_univ, nsmul_eq_mul, mul_one]
    rw [← count_eq]
    change count * count * (count * (count * small)) ≤ limit
    have whole : small * (count ^ 4 + 1) = limit := div_mul_cancel₀ _ (by positivity)
    nlinarith

/-- **The loss of all weights falls below any threshold for most starts**, along all schedules that
are slow at first. -/
theorem exists_low_loss {chance threshold : ℝ} (chance_pos : 0 < chance)
    (threshold_pos : 0 < threshold) :
    ∃ channelBound : ℕ, ∀ shape : Shape, shape.layers = 1 → shape.passes = 1 →
      channelBound ≤ shape.width → Fintype.card Question ≤ shape.projectedWidth →
      ∀ {activationBound : ℝ}, 0 < activationBound →
      ∀ variance : Coordinate (divisionShape shape) → NNReal,
      (∀ coordinate, decays coordinate → 0 < variance coordinate) →
      (∀ token channel, (variance (.table token channel) : ℝ) = rowEps / 24) →
      valueVariance variance (lastBlock _) * outVariance variance (lastBlock _) ≤
        rowEps * chance ^ 2 / 40000 →
      ∃ rateBound > 0, ∃ decayBound > 0, ∀ decay, 0 < decay → decay < decayBound →
      ∀ rate, 0 < rate → rate < rateBound →
      ∃ first : ℕ, ∀ last ≥ first, ∃ paceBound > 0, paceBound ≤ 1 ∧
      initialLaw decays variance (undecayedStart (divisionShape shape))
        {start | ∀ pace, SlowAtFirst paceBound last pace → ∀ step ≥ first, step ≤ last →
          pacedLoss activationBound decay rate pace step start < threshold}ᶜ ≤
        ENNReal.ofReal chance := by
  obtain ⟨channelBound, prepares⟩ := exists_prepared (half_pos chance_pos)
  obtain ⟨channelReach, reaches⟩ := exists_channels_reach_lt threshold_pos
  refine ⟨max channelBound (max channelReach 98), fun shape one_block one_pass wide units
    activationBound bound_pos variance variance_pos table little => ?_⟩
  obtain ⟨gap, gap_pos, size, prepared⟩ := prepares shape one_block
    ((le_max_left _ _).trans wide) units bound_pos variance variance_pos table
      (little.trans_eq (by ring))
  have reach : 96 * Real.exp (-(((divisionShape shape).width : ℝ) / 32)) < threshold :=
    reaches _ ((le_max_left _ _).trans ((le_max_right _ _).trans wide))
  have room : 97 < (divisionShape shape).width :=
    (le_max_right channelReach 98).trans ((le_max_right _ _).trans wide)
  obtain ⟨rateBound, rateBound_pos, ends⟩ := exists_rate_limit_run one_block one_pass room bound_pos
  obtain ⟨decayBound, decayBound_pos, limits⟩ := ends gap gap_pos size _ (sub_pos.2 reach)
  refine ⟨rateBound, rateBound_pos, decayBound, decayBound_pos, fun decay decay_pos decay_lt rate
    rate_pos rate_lt => ?_⟩
  set law := initialLaw decays variance (undecayedStart (divisionShape shape)) with law_eq
  have := isProbabilityMeasure_initialLaw decays variance (undecayedStart (divisionShape shape))
  have limit := limits decay decay_pos decay_lt rate rate_pos rate_lt
    (variance := variance) (fun entry => variance_pos _ rfl) (undecayedStart (divisionShape shape))
  simp only [add_sub_cancel] at limit
  have continuous := continuous_pacedLoss (shape := shape) activationBound decay rate
  set good : ℕ → Set (Weights (divisionShape shape)) := fun first => {start | ∀ step ≥ first,
    pacedLoss activationBound decay rate (fun _ => lastPace _) step start < threshold} with good_eq
  have measurable (first : ℕ) : MeasurableSet (good first) := by
    simp only [good_eq, Set.ofPred_forall]
    exact .iInter fun step => .iInter fun _ => (isOpen_lt ((continuous step).comp
      (continuous_const.prodMk continuous_id)) continuous_const).measurableSet
  have most : law (⋃ first, good first)ᶜ < ENNReal.ofReal chance := by
    refine (measure_mono_ae ?_).trans_lt (prepared.trans_lt
      ((ENNReal.ofReal_lt_ofReal_iff chance_pos).2 (half_lt_self chance_pos)))
    filter_upwards [limit] with start small outside ready
    obtain ⟨first, below⟩ := eventually_atTop.1 (small ready)
    exact outside (Set.mem_iUnion.2 ⟨first, below⟩)
  have grows : Monotone good :=
    fun _ _ le _ inside step after => inside step (le.trans after)
  obtain ⟨first, reached⟩ := exists_measure_compl_lt (law := law) grows measurable most
  exact ⟨first, fun last _ => exists_pace_of_lastPace activationBound decay rate _ reached⟩

/-! The witness: every shape with one block, one pass, enough channels and one unit for each
question, for the threshold `1 / 100` and one start out of a hundred left out. -/

example : ∃ channelBound : ℕ, ∀ shape : Shape, shape.layers = 1 → shape.passes = 1 →
    channelBound ≤ shape.width → Fintype.card Question ≤ shape.projectedWidth →
    ∃ rate > 0, ∃ decay > 0, ∃ variance, ∃ first : ℕ, ∃ paceBound > 0,
      initialLaw decays variance (undecayedStart (divisionShape shape))
        {start | ∀ pace, SlowAtFirst paceBound (first + 7) pace → ∀ step ≥ first,
          step ≤ first + 7 →
          pacedLoss (shape := shape) 6 decay rate pace step start < 1 / 100}ᶜ ≤
        ENNReal.ofReal (1 / 100) := by
  obtain ⟨channelBound, reaches⟩ := exists_low_loss (chance := 1 / 100) (threshold := 1 / 100)
    (by norm_num) (by norm_num)
  refine ⟨channelBound, fun shape one_block one_pass wide units => ?_⟩
  obtain ⟨variance, positive, table, little⟩ := exists_quiet_variance shape
    (limit := rowEps * (1 / 100) ^ 2 / 40000) (by have := rowEps_pos; positivity)
  obtain ⟨rateBound, rateBound_pos, decayBound, decayBound_pos, low⟩ := reaches shape one_block
    one_pass wide units (activationBound := 6) (by norm_num) variance (fun _ _ => positive _) table
      little
  obtain ⟨first, slow⟩ := low _ (half_pos decayBound_pos) (half_lt_self decayBound_pos) _
    (half_pos rateBound_pos) (half_lt_self rateBound_pos)
  obtain ⟨paceBound, paceBound_pos, -, most⟩ := slow (first + 7) (Nat.le_add_right _ _)
  exact ⟨_, half_pos rateBound_pos, _, half_pos decayBound_pos, variance, first, paceBound,
    paceBound_pos, most⟩

end Transformer.CapriMilli.Wide
