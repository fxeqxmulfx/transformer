module

public import Transformer.CapriMilli.V3.OffsetExchange

/-!
# Capri-Milli v3: the energy of training has copies with large offsets

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference` and `train_division`;
`experiments/capri_milli_v2/capri_milli_v2.cu`, `Layout` and `adamw`, which v3 shares;
`review/flat_spectrum.md`, items WD13 and WD17, for the energy `meanLoss + ε Σ h`. The theorems are
not in the source.

`OffsetTurns` and `OffsetExchange` give two changes of the offsets of LeRoPE that no logit sees:
full turns more at each position, and another order of the bands. Neither changes the energy
(`energy_withTurns`, `energy_exchanged`), because the decay does not see the offsets and the decayed
numbers at most change places.

So the energy alone never confines the offsets: whatever the level, the weights of the decay box
with an energy of at most this level are an unbounded set, if there are any
(`not_isBounded_energy_le`). In the theorems on training the case *an offset or a gain reaches
`bound`* cannot be excluded by the growth of the energy far away; `OffsetFaces` has the
consequences. Nothing here says that a run reaches such a copy.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Capri (Band)
open Grokking.FlatSpectrum.DivisionSum (Question answer)
open Grokking.FlatSpectrum.Training (adamPenalty)
open Grokking.Protocol.AdamConvergence

variable {shape : Shape} {activationBound eps decay : ℝ} {seen : Finset Question}

/-- Equal logits give equal training losses. -/
theorem meanLoss_eq_of_logits_eq {first second : Weights (divisionShape shape)}
    (same : ∀ question, questionLogits activationBound first question =
      questionLogits activationBound second question) (seen : Finset Question) :
    meanLoss activationBound seen (WithLp.toLp 2 first) =
      meanLoss activationBound seen (WithLp.toLp 2 second) :=
  congrArg (fun scores => Landscape.Neural.meanCrossEntropy seen scores fun question =>
    residueToken (answer question)) (funext same)

/-- **Full turns do not change the energy.** -/
theorem energy_withTurns (weights : Weights (divisionShape shape))
    (turns : Band (divisionShape shape).toShape → ℕ) :
    energy (meanLoss activationBound seen) decays eps decay
        (WithLp.toLp 2 (withTurns weights turns)) =
      energy (meanLoss activationBound seen) decays eps decay (WithLp.toLp 2 weights) := by
  unfold energy
  rw [meanLoss_eq_of_logits_eq (fun question => logits_withTurns _ weights turns _ _) seen]
  refine congrArg (_ + eps * ·) (Finset.sum_congr rfl fun coordinate _ => ?_)
  cases coordinate <;> rfl

/-- **The order of the bands does not change the energy.** -/
theorem energy_exchanged (weights : Weights (divisionShape shape))
    (order : Equiv.Perm (Band (divisionShape shape).toShape)) :
    energy (meanLoss activationBound seen) decays eps decay
        (WithLp.toLp 2 (exchanged weights order)) =
      energy (meanLoss activationBound seen) decays eps decay (WithLp.toLp 2 weights) := by
  unfold energy
  rw [meanLoss_eq_of_logits_eq (fun question => logits_exchanged weights order _ _ _) seen]
  refine congrArg (_ + eps * ·) (Eq.trans (Finset.sum_congr rfl fun coordinate _ => ?_)
    (Equiv.sum_comp (coordinateOrder order) fun coordinate =>
      if decays coordinate then adamPenalty decay (weights coordinate) else 0))
  change (if decays coordinate then adamPenalty decay (exchanged weights order coordinate) else 0) =
    if decays (movedCoordinate order coordinate) then
      adamPenalty decay (weights (movedCoordinate order coordinate)) else 0
  rw [decays_movedCoordinate]
  split_ifs with decayed
  · rw [exchanged_of_decays weights order decayed]
  · rfl

/-- **No level of the energy confines the offsets.** The weights of the decay box whose energy is at
most a level are an unbounded set as soon as there is one. -/
theorem not_isBounded_energy_le {level : ℝ} {weights : Weights (divisionShape shape)}
    (inside : ∀ i, decays i → decay * |weights i| < 1)
    (low : energy (meanLoss activationBound seen) decays eps decay (WithLp.toLp 2 weights) ≤
      level) : ¬ Bornology.IsBounded {point : EuclideanSpace ℝ (Coordinate (divisionShape shape)) |
        (∀ i, decays i → decay * |point i| < 1) ∧
          energy (meanLoss activationBound seen) decays eps decay point ≤ level} := by
  intro bounded
  obtain ⟨radius, within⟩ := bounded.exists_norm_le
  let band : Band (divisionShape shape).toShape := ⟨0, shape.bands.pos⟩
  obtain ⟨turns, large, same, -⟩ := exists_same_logits_offset_ge weights band (radius + 1)
  have member := within (WithLp.toLp 2 (withTurns weights turns)) ⟨fun i decayed => by
    change decay * |withTurns weights turns i| < 1
    rw [same i fun free => by
      subst free
      exact Bool.false_ne_true decayed]
    exact inside i decayed, (energy_withTurns weights turns).trans_le low⟩
  have offset_le := (PiLp.norm_apply_le _ (Coordinate.offset band)).trans member
  rw [Real.norm_eq_abs] at offset_le
  have := (le_abs_self _).trans offset_le
  change withTurns weights turns (.offset band) ≤ radius at this
  linarith

/-! The witnesses, at the trained shape: the zero checkpoint, which is in the box of every decay. -/

example := meanLoss_eq_of_logits_eq (shape := trainedShape) (activationBound := 6)
  (first := withTurns 0 1) (second := 0) (fun _ => logits_withTurns 6 0 1 _ _) Finset.univ

example := not_isBounded_energy_le (shape := trainedShape) (activationBound := 6)
  (seen := Finset.univ) (eps := 1 / 10 ^ 8) (decay := 1 / 100) (weights := 0) (by simp) le_rfl

end Transformer.CapriMilli.V3
