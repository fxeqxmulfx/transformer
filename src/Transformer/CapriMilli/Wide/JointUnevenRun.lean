module

public import Transformer.CapriMilli.V3.StaysSeeds
public import Transformer.CapriMilli.Wide.JointTrapLaw
public import Transformer.CapriMilli.Wide.JointUnevenEnergy
public import Transformer.CapriMilli.Wide.TrainingLaw

/-!
# On an uneven set of seen triples the zero weights do not hold a run

Source: `experiments/capri_milli_mixed/src/model.rs`, `engine.rs` and `src/data.rs`,
`Divide::hiding`, the network, the AdamW and the seen triples of the ten seeds of
`experiments/capri_milli_convergence/task.md`; `experiments/capri_milli_v2/capri_milli_v2.cu`,
`initial`, for the start; real arithmetic, every update on all seen triples.

`JointTrapSilu` has a ball around the zero weights from which AdamW on the full table goes to
weights with all logits `0`. If the seen triples are uneven at some `c` (`UnevenAt`), no ball around
the zero weights is such a trap for all small rates. In each there is an open set of starts, of
positive probability, from which the loss stays below `log 97` by a fixed amount for ever, or an
offset or a gain passes `bound` (`uneven_leaves_silence`). So the run does not converge to weights
at which every logit is `0`, as those of the trap do.

`JointUnevenPairs` applies this to the full table without the triples of one hidden pair.

What this does not say. It is about starts near the zero weights, and the program does not start
there (`JointTrapSize`). It does not say that all starts in the ball leave, how fast they do, or
that the loss falls any further. The bound of the rates depends on the ball and is not computed.
-/

@[expose] public section

open Filter Topology MeasureTheory
open Transformer.Capri (Token)
open Transformer.CapriMilli.V3
open Transformer.Grokking.FlatSpectrum.DivisionSum (Question answer)
open Transformer.Grokking.Protocol.AdamConvergence
open Transformer.Landscape.Neural (analyticAt_silu crossEntropy meanCrossEntropy silu)

namespace Transformer.CapriMilli.Wide

variable {shape : Shape} {activation : ℝ → ℝ}

/-- With all logits of the seen triples `0` the mean loss is `log 97`. -/
theorem meanLossWith_of_logits_eq_zero {seen : Finset Question} (nonempty : seen.Nonempty)
    {point : EuclideanSpace ℝ (Coordinate (divisionShape shape))}
    (zero : ∀ question ∈ seen, questionLogitsWith activation (WithLp.ofLp point) question = 0) :
    meanLossWith activation seen point = Real.log 97 := by
  have count : (seen.card : ℝ) ≠ 0 := by exact_mod_cast nonempty.card_pos.ne'
  have each (question : Question) (member : question ∈ seen) : crossEntropy
      (questionLogitsWith activation (WithLp.ofLp point) question)
        (residueToken (answer question)) = Real.log 97 := by
    rw [zero question member]
    change crossEntropy (fun _ => (0 : ℝ)) _ = _
    rw [Grokking.FlatSpectrum.Training.crossEntropy_zero]
    exact congrArg Real.log (by exact_mod_cast Fintype.card_fin 97)
  rw [meanLossWith, meanCrossEntropy, div_eq_iff count, Finset.sum_congr rfl each,
    Finset.sum_const, nsmul_eq_mul, mul_comm]

/-- **Near the zero weights there are starts that leave them**, when the seen triples are uneven at
some summand. For every analytic activation, every shape, `ε · decay ≤ 10⁻⁴` and every `radius`:
there is an open set of starts, none of whose numbers is further than `radius` from the zero weights
with the program's offsets and gains, and of positive probability, with this property. For every
schedule of small rates, after every update, an offset or a gain has passed `bound`, or the mean
loss is below `log 97` by at least `gap`; so a limit of the run has a logit that is not `0`. -/
theorem uneven_leaves_silence (smooth : ∀ value, AnalyticAt ℝ activation value)
    {seen : Finset Question} {summand : ZMod 97} (uneven : UnevenAt seen summand)
    {beta1 beta2 eps decay radius : ℝ} (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1)
    (beta2_nonneg : 0 ≤ beta2) (beta2_lt : beta2 < 1) (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    (small : eps * decay ≤ 1 / 10 ^ 4) (radius_pos : 0 < radius) (bound : ℝ)
    {variance : Coordinate (divisionShape shape) → NNReal}
    (variance_pos : ∀ coordinate, decays coordinate → 0 < variance coordinate) :
    ∃ starts : Set (Weights (divisionShape shape)), IsOpen starts ∧
      0 < initialLaw decays variance (undecayedStart (divisionShape shape)) starts ∧
      (∀ start ∈ starts, ∀ coordinate,
        |start coordinate - silentStart (divisionShape shape) coordinate| < radius) ∧
      ∃ gap > 0, ∃ rateBound > 0, ∀ rates : ℕ → ℝ,
        (∀ update, 0 ≤ rates update ∧ rates update ≤ rateBound) →
        ∀ path : ℕ → Weights (divisionShape shape),
        IsMinibatchPath rates (coordinateDecay decay decays) beta1 beta2 eps
          (fun _ => programFieldWith activation seen) path → path 0 ∈ starts →
        (∀ step, (∃ past ≤ step, ∃ coordinate, ¬ decays coordinate ∧
            bound < |path past coordinate|) ∨
          meanLossWith activation seen (WithLp.toLp 2 (path step)) ≤ Real.log 97 - gap) ∧
        ∀ limit : EuclideanSpace ℝ (Coordinate (divisionShape shape)),
          Tendsto path atTop (𝓝 (WithLp.ofLp limit)) →
            (∃ past, ∃ coordinate, ¬ decays coordinate ∧ bound < |path past coordinate|) ∨
              ∃ question ∈ seen,
                questionLogitsWith activation (WithLp.ofLp limit) question ≠ 0 := by
  have limits : ∀ᶠ height in 𝓝[>] (0 : ℝ), height < min radius (1 / (4 * decay)) :=
    (Tendsto.eventually_lt_const (by positivity) tendsto_id).filter_mono nhdsWithin_le_nhds
  obtain ⟨height, low, height_lt, height_pos : 0 < height⟩ := ((energy_raisedRow_lt (shape := shape)
    activation uneven eps_pos decay_pos small).and (limits.and self_mem_nhdsWithin)).exists
  obtain ⟨height_radius, height_box⟩ := lt_min_iff.1 height_lt
  set center := raisedRow (divisionShape shape) (residueToken summand) height with center_eq
  have entries (coordinate : Coordinate (divisionShape shape)) :
      |center coordinate - silentStart (divisionShape shape) coordinate| ≤ height := by
    cases coordinate with
    | table token channel =>
      change |(if token = residueToken summand then height else 0) - 0| ≤ height
      split_ifs <;> simp [abs_of_pos height_pos, height_pos.le]
    | _ => simp [center_eq, raisedRow, silentStart, decays, undecayedStart, height_pos.le]
  have decayed_entries (coordinate : Coordinate (divisionShape shape))
      (decayed : decays coordinate) : |center coordinate| ≤ height := by
    have zero : silentStart (divisionShape shape) coordinate = 0 := ite_eq_left decayed
    simpa [zero] using entries coordinate
  set level := (energy (meanLossWith activation seen) decays eps decay (WithLp.toLp 2 center) +
    Real.log 97) / 2 with level_eq
  have near : ∀ᶠ start in 𝓝 center,
      energy (meanLossWith activation seen) decays eps decay (WithLp.toLp 2 start) < level ∧
        (∀ coordinate, |start coordinate - silentStart (divisionShape shape) coordinate| < radius) ∧
          ∀ coordinate, decays coordinate → |start coordinate| ≤ 1 / (2 * decay) := by
    refine (Tendsto.eventually_lt_const (by
        change energy _ _ _ _ (WithLp.toLp 2 center) < level
        linarith) ((continuousAt_energy
      (analyticAt_meanLossWith smooth seen _).continuousAt eps decay_pos fun coordinate decayed =>
        ?_).comp (PiLp.continuous_toLp 2 _).continuousAt)).and
          ((eventually_all.2 fun coordinate => ?_).and (eventually_all.2 fun coordinate =>
            eventually_all.2 fun decayed => ?_))
    · change decay * |center coordinate| < 1
      have := (decayed_entries coordinate decayed).trans_lt height_box
      rw [lt_div_iff₀ (by positivity)] at this
      linarith
    · have continuous : Continuous fun start : Weights (divisionShape shape) =>
          |start coordinate - silentStart (divisionShape shape) coordinate| :=
        ((continuous_apply coordinate).sub continuous_const).abs
      exact continuous.continuousAt.eventually_lt_const
        ((entries coordinate).trans_lt height_radius)
    · have continuous : Continuous fun start : Weights (divisionShape shape) =>
          |start coordinate| := (continuous_apply coordinate).abs
      refine (continuous.continuousAt.eventually_lt_const ((decayed_entries coordinate
        decayed).trans_lt (height_box.trans_le ?_))).mono fun _ => le_of_lt
      gcongr
      norm_num
  obtain ⟨rateBound, rateBound_pos, keeps⟩ := exists_runEnergy_le (decays := decays)
    (startRadius := 1 / (2 * decay)) (weight := 1) (analyticAt_meanLossWith (shape := shape) smooth
      seen) (fun _ => offsetDamping_pos _) (fun _ => offsetDamping_le_one _)
    (fun _ _ => offsetDamping_of_decays _)
    (locallyLipschitz_offsetDamping (analyticAt_meanLossWith smooth seen)) beta1_nonneg beta1_lt
    beta2_nonneg beta2_lt eps_pos decay_pos (by
      rw [mul_one_div, div_lt_one (by positivity)]
      linarith) bound one_pos
  have stays {rates : ℕ → ℝ} (rates_mem : ∀ update, 0 ≤ rates update ∧ rates update ≤ rateBound)
      {path : ℕ → Weights (divisionShape shape)}
      (run : IsMinibatchPath rates (coordinateDecay decay decays) beta1 beta2 eps
        (fun _ => programFieldWith activation seen) path)
      (member : path 0 ∈ interior {start | energy (meanLossWith activation seen) decays eps decay
        (WithLp.toLp 2 start) < level ∧ (∀ coordinate,
          |start coordinate - silentStart (divisionShape shape) coordinate| < radius) ∧
            ∀ coordinate, decays coordinate → |start coordinate| ≤ 1 / (2 * decay)}) (step : ℕ) :
      (∃ past ≤ step, ∃ coordinate, ¬ decays coordinate ∧ bound < |path past coordinate|) ∨
        meanLossWith activation seen (WithLp.toLp 2 (path step)) ≤
          Real.log 97 - (Real.log 97 - level) := by
    refine or_iff_not_imp_left.2 fun free => ?_
    push Not at free
    obtain ⟨start_low, -, start_near⟩ := interior_subset member
    obtain ⟨above, below⟩ := keeps rates rates_mem path run start_near 0 step (Nat.zero_le _)
      fun past before coordinate undecayed => free past before coordinate (by simpa using undecayed)
    rw [runEnergy_zero] at below
    have total : meanLossWith activation seen (WithLp.toLp 2 (path step)) < level :=
      (above.trans below).trans_lt start_low
    linarith
  refine ⟨_, isOpen_interior, initialLaw_pos_of_mem_nhds decays variance_pos (witness := center)
    (fun coordinate free => ?_) (interior_mem_nhds.2 near), fun start member =>
      (interior_subset member).2.1, Real.log 97 - level, by linarith, rateBound, rateBound_pos,
        fun rates rates_mem path run member =>
          ⟨stays rates_mem run member, fun limit converges => ?_⟩⟩
  · cases coordinate <;> first | exact absurd rfl free | rfl
  · refine or_iff_not_imp_left.2 fun free => ?_
    by_contra silent
    push Not at free silent
    have nonempty : seen.Nonempty := Finset.ne_empty_iff_nonempty.1 fun none => by
      simp [UnevenAt, seenAt, rightAt, none] at uneven
    have tends := ((analyticAt_meanLossWith smooth seen limit).continuousAt.tendsto.comp
      ((PiLp.continuous_toLp 2 _).tendsto _)).comp converges
    have bounded := le_of_tendsto tends (Eventually.of_forall fun step =>
      (stays rates_mem run member step).resolve_left fun ⟨past, _, coordinate, undecayed, passed⟩ =>
        (free past coordinate undecayed).not_gt passed)
    rw [meanLossWith_of_logits_eq_zero nonempty silent] at bounded
    linarith

/-! The witnesses, at the trained shape: the zero weights, and the one seen triple `(0, 1, 5)`,
which is uneven at `5`, with the constants of the seeds. -/


example := meanLossWith_of_logits_eq_zero (shape := trainedShape) (activation := silu)
  (Finset.singleton_nonempty ((0, 1), 5)) (point := 0) fun question _ => by
    funext token
    have row (other : Token trainedShape.toShape) : tableRow (0 : Weights trainedShape) other = 0 :=
      (silent_zero trainedShape).tableRow_eq other
    simp [questionLogitsWith, logitsWith, Landscape.Neural.tiedReadout, row]

example := uneven_leaves_silence (shape := trainedShape) analyticAt_silu unevenAt_singleton
  (beta1 := 9 / 10) (beta2 := 49 / 50) (eps := 1 / 10 ^ 8) (decay := 1 / 100) (radius := 1)
  (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  one_pos 128 (variance := 1) fun _ _ => one_pos

end Transformer.CapriMilli.Wide
