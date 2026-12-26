module

public import Transformer.CapriMilli.V3.RightProgram
public import Transformer.CapriMilli.Wide.JointTrapProgram

/-!
# Two outcomes of positive probability, for the program's own warmup

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `wsd`, `initial`, `finish_backward` and
`adamw`; `experiments/capri_milli_v3/capri_milli_v3.cu`, `train_division`; in real arithmetic,
without the cooldown and with the full table at each update.

`trained_shape_start_decides` (`JointTrapProgram.lean`) is about the full-batch run whose update `t`
has the rate `(t - 1) / warmup` of the peak while it warms up, as in openai/grok. The program's
update `t` has `t / warmup`. Here the same is proved for the program (`program_start_decides`): at
the trained shape, for small decays, `ε` and rates, a run ends at right answers, or lets an offset
or a gain reach `bound`, with positive probability, and with positive probability it is trapped
where no question is answered. Neither probability is computed. The starts of the first kind that
the proof has answer every question right before the first update. It is not proved that right
answers alone, without the escape, have positive probability. The starts of the second kind that it
has lie in a tiny ball around the zero weights (`JointTrapSilu` has its size). So the theorem does
not say what decides a recorded run.
-/

@[expose] public section

open Filter Topology MeasureTheory
open Transformer.CapriMilli.V3
open Transformer.Grokking.FlatSpectrum.DivisionSum (Question)
open Transformer.Grokking.Protocol.AdamConvergence

namespace Transformer.CapriMilli.Wide

/-- **At the trained shape, on the full table, the program's training is trapped with positive
probability, and with positive probability it ends at right answers or lets an offset or a gain
reach `bound`.** This is for small decays, `ε` and rates. That right answers alone have positive
probability is not proved. -/
theorem program_start_decides {activationBound : ℝ} (bound_pos : 0 < activationBound)
    {variance : Coordinate trainedShape → NNReal}
    (variance_pos : ∀ coordinate, decays coordinate → 0 < variance coordinate) (warmup : ℕ)
    {beta1 beta2 : ℝ} (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1) (beta2_nonneg : 0 ≤ beta2)
    (beta2_lt : beta2 < 1) {bound : ℝ} (bound_gt : 1 < bound) :
    ∃ decayBound > 0, ∀ decay, 0 < decay → decay < decayBound → ∃ epsBound > 0,
      ∀ eps, 0 < eps → eps < epsBound → ∃ rateBound > 0, ∀ rate, 0 < rate → rate ≤ rateBound →
        let path : Weights trainedShape → ℕ → Weights trainedShape := fun start step =>
          (programRun (shape := trainedShape) ⟨rate, warmup, beta1, beta2, eps, decay⟩
            activationBound Finset.univ start step).params
        0 < initialLaw decays variance (undecayedStart trainedShape)
            {start | EndsRightOrEscapes (shape := trainedShape) activationBound Finset.univ bound
              (path start)} ∧
          0 < initialLaw decays variance (undecayedStart trainedShape)
            {start | ¬ EndsRightOrEscapes (shape := trainedShape) activationBound Finset.univ bound
              (path start) ∧
                Trapped (shape := trainedShape) activationBound (bound - 1) (path start)} := by
  obtain ⟨startRadius, radius_pos, exists_eps⟩ :=
    exists_trained_starts_energy_lt bound_pos variance_pos
  refine ⟨1 / startRadius, by positivity, fun decay decay_pos decay_lt => ?_⟩
  have inside : decay * startRadius < 1 := (lt_div_iff₀ radius_pos).1 decay_lt
  obtain ⟨epsBound, epsBound_pos, exists_set⟩ := exists_eps decay decay_pos inside
  refine ⟨epsBound, epsBound_pos, fun eps eps_pos eps_lt => ?_⟩
  obtain ⟨starts, -, positive, good⟩ := exists_set eps eps_pos eps_lt
  obtain ⟨rateBound, rateBound_pos, ends⟩ := exists_rateBound_program_endsRightOrEscapes
    (shape := trainedShape) (seen := Finset.univ) activationBound beta1_nonneg beta1_lt beta2_nonneg
    beta2_lt eps_pos decay_pos inside bound
  obtain ⟨wrong, -, wrong_positive, trapped⟩ := program_fails_with_positive_probability
    (shape := trainedShape) (beta2 := beta2) activationBound beta1_nonneg beta1_lt eps_pos decay_pos
      (sub_pos.2 bound_gt) warmup variance_pos
  refine ⟨min rateBound (1 / decay), by positivity, fun rate rate_pos rate_le => ⟨?_, ?_⟩⟩
  · exact positive.trans_le (measure_mono fun start member => ends rate rate_pos
      (rate_le.trans (min_le_left _ _)) warmup start (fun coordinate _ => (good start member).1
        coordinate) ((good start member).2 Finset.univ Finset.univ_nonempty))
  · refine wrong_positive.trans_le (measure_mono fun start member => ?_)
    have held := trapped rate rate_pos
      ((le_div_iff₀ decay_pos).1 (rate_le.trans (min_le_right _ _))) start member
    exact ⟨held.not_endsRightOrEscapes, held⟩

/-! The witness, with the constants of the runs. -/

example := program_start_decides (activationBound := 6) (by norm_num) (variance := 1)
  (fun _ _ => one_pos) 1000 (beta1 := 9 / 10) (beta2 := 49 / 50) (by norm_num) (by norm_num)
  (by norm_num) (by norm_num) (bound := 2) (by norm_num)

end Transformer.CapriMilli.Wide
