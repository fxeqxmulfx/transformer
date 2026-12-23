module

public import Transformer.CapriMilli.V3.AnalyticDamping
public import Transformer.CapriMilli.V3.SpreadDefs
public import Transformer.Grokking.Protocol.AdamConvergence.RegionBasin

/-!
# Capri-Milli v3: what is left to show for right answers on `(a / b + c) mod 97`

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `train_division`;
`experiments/capri_milli_v2/capri_milli_v2.cu`, `adamw`, `finish_backward` and `initial`, which v3
shares; the README of v3, the second task. `rightWeights` is the set of the weights with which the
network answers all `903264` triples right, the trained ones and the held-out ones. It is open
(`isOpen_rightWeights`): there are finitely many triples and wrong residues, and each margin is a
continuous function of the weights.

`exists_starts_run_to_good` needs an analytic loss, a damping, an open set of good weights and a
region. For the network the first three hold: the mean cross-entropy is analytic
(`analyticAt_meanLoss`), the cap of the offsets' gradient is a damping (`meanLoss_damping`), and
`rightWeights` is open. The example at the end applies the theorem to the recorded shape and
constants. Its hypotheses are what is left: a compact region of weights with a wall of the energy,
in which every stationary point below the wall answers every triple right, and which contains, below
`level`, some weights with the offsets `0` and the gains `1`. Then with positive probability of the
start, for every small rate, the network answers every triple right from some update on.

Limits. It is an example with hypotheses and not a theorem of the network, because no such region is
known: neither that it exists nor that it does not. The bound of the rate is not computed, so the
recorded rates `0.003` and `0.01` are not placed on either side of it. The update sees all trained
triples and not `2048` of them, and its warmup has the rates `(t - 1) / 1000` of openai/grok, where
the program has `t / 1000`; the recorded runs also end with a cooldown.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Filter Topology
open Transformer.CapriMilli.V3
open Transformer.Grokking.FlatSpectrum.DivisionSum (Question)

/-- The weights with which the network answers every triple `(a, b, c)`, `b ≠ 0`, right. -/
def rightWeights (shape : Shape) (activationBound : ℝ) :
    Set (EuclideanSpace ℝ (Coordinate (divisionShape shape))) :=
  {point | ∀ question, AnswersRight activationBound (WithLp.ofLp point) question}

/-- The numbers that `initial` gives the coordinates without decay: the gains `1` and the offsets
`0`. At the other coordinates, which start from Gaussians, the value is not used. -/
def undecayedStart (shape : Shape) : Weights shape
  | .gain _ _ => 1
  | _ => 0

/-- **The weights with only right answers are an open set**, at every shape. -/
theorem isOpen_rightWeights (shape : Shape) (activationBound : ℝ) :
    IsOpen (rightWeights shape activationBound) := by
  simp only [rightWeights, AnswersRight, Set.ofPred_forall]
  refine isOpen_iInter_of_finite fun question => isOpen_iInter_of_finite fun wrong =>
    isOpen_iInter_of_finite fun _ => ?_
  have logit (residue : ZMod 97) : Continuous fun
      point : EuclideanSpace ℝ (Coordinate (divisionShape shape)) =>
        questionLogits activationBound (WithLp.ofLp point) question (residueToken residue) :=
    continuous_iff_continuousAt.2 fun point => (analyticAt_logits activationBound
      (Landscape.Neural.analyticAt_parameter · point) (questionTokens question) 2
        (residueToken residue)).continuousAt
  exact isOpen_lt continuous_const ((logit _).sub (logit wrong))

/-! The theorem at the recorded shape and constants: 4 blocks, width 128, one pass, `β₁ = 0.9`,
`β₂ = 0.98`, `ε = 10⁻⁸`, decay `0.01`, whose box is `|x| < 100`, and any set of trained triples. The
bound of the activation is the `c = 6` of the program; the recorded runs had `c = 6.07676355567`,
which changes nothing in the proof. The table and the matrices start from
centered Gaussians, in the program of variance one over the fan-in. -/

example := isOpen_rightWeights trainedShape 6

example (seen : Finset Question) {region : Set (EuclideanSpace ℝ (Coordinate trainedShape))}
    (compact : IsCompact region) (inside : ∀ point ∈ region, ∀ i, decays i → |point i| < 100)
    {level barrier : ℝ} (gap : level < barrier)
    (wall : ∀ point ∈ frontier region, barrier ≤
      energy (meanLoss (shape := trainedShape) 6 seen) decays (1 / 10 ^ 8) (1 / 100) point)
    (stationary_right : ∀ point ∈ region,
      energy (meanLoss (shape := trainedShape) 6 seen) decays (1 / 10 ^ 8) (1 / 100) point <
        barrier → partialPenalizedGradient (meanLoss (shape := trainedShape) 6 seen) (1 / 10 ^ 8)
          (1 / 100) decays point = 0 → point ∈ rightWeights trainedShape 6)
    {variance : Coordinate trainedShape → NNReal} (variance_pos : ∀ i, decays i → 0 < variance i)
    {witness : EuclideanSpace ℝ (Coordinate trainedShape)}
    (interior_mem : witness ∈ interior region)
    (below : energy (meanLoss (shape := trainedShape) 6 seen) decays (1 / 10 ^ 8) (1 / 100)
      witness < level)
    (offsets : ∀ band, witness (.offset band) = 0)
    (gains : ∀ block head, witness (.gain block head) = 1) :
    ∃ starts : Set (Weights trainedShape), IsOpen starts ∧
      0 < initialLaw decays variance (undecayedStart trainedShape) starts ∧
      ∃ rateBound > 0, ∀ rate, 0 < rate → rate < rateBound → ∀ start ∈ starts,
        ∀ᶠ step in atTop, ∀ question, AnswersRight (shape := trainedShape) 6
          (partialAdamRun (trainedHyper rate) decays
            (programField (shape := trainedShape) 6 seen) start step).params question := by
  obtain ⟨-, damping_pos, damping_le, -, damping_decayed, damping_lipschitz⟩ :=
    meanLoss_damping (shape := trainedShape) 6 seen
  obtain ⟨starts, starts_open, positive, rateBound, rateBound_pos, runs⟩ :=
    exists_starts_run_to_good (analyticAt_meanLoss (shape := trainedShape) 6 seen) decays
      damping_pos damping_le damping_decayed damping_lipschitz (beta1 := 9 / 10)
      (beta2 := 49 / 50) (eps := 1 / 10 ^ 8) (decay := 1 / 100) 1000 (by norm_num) (by norm_num)
      (by norm_num) (by norm_num) (by norm_num) (by norm_num) compact
      (fun point member i decayed => by linarith [inside point member i decayed]) gap wall
      (isOpen_rightWeights trainedShape 6) stationary_right variance_pos
      (fixed := undecayedStart trainedShape) interior_mem below fun i free => by
        cases i <;> first | exact offsets _ | exact gains _ _ | exact absurd rfl free
  refine ⟨starts, starts_open, positive, rateBound, rateBound_pos,
    fun rate rate_pos rate_lt start start_mem => ?_⟩
  obtain ⟨-, -, -, eventually_right⟩ := runs rate rate_pos rate_lt start start_mem
  exact eventually_right

end Transformer.Grokking.Protocol.AdamConvergence
