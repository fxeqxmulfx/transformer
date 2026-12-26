module

public import Transformer.TwoBases.SelfFound.EndsMinimum
public import Transformer.TwoBases.SelfFound.JointCharacters

/-!
# Runs that end with the waves that they have

Source: the question below which loss a run on `a / b + c` modulo 97 must end with Dirichlet
characters (`EndsMain`), for the training of all units at once in `TrainingJoint`.

* `runs_end_near_sharedNetwork`: gradient descent from an open set of starts of positive volume ends
  in local minima near the network of `exists_sharedNetwork_minimum`, with exactly its loss and with
  its units only.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter Topology MeasureTheory
open Transformer.Landscape.SaddleAvoidance
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97

variable {k l : Type*} [Fintype k] [Fintype l] {waves : Finset (ZMod 97)ˣ}
  (place : (ZMod 97)ˣ ↪ k) (reader : waves ↪ l) {line turn : (ZMod 97)ˣ → (ZMod 97)ˣ → ℂ}

/-- **Runs near a network with several waves end near it**, with its loss, with weights in its units
only, and with any property `good` that all weights near it have. -/
theorem runs_end_near_sharedNetwork [Nonempty waves] (lines : SharedLines waves line turn)
    {decay root : ℝ} (decay_pos : 0 < decay) (root_pos : 0 < root)
    (root_eq : root ^ 6 = 97 * waves.card)
    (small : decay * (√(864 * waves.card) * root) < 4000 * waves.card) :
    ∃ first > 0, ∃ second > 0,
      let bottom := sharedNetwork (k := k) (l := l) place reader line turn first second
      4656 * (97 - waves.card : ℝ) ≤ jointLoss decay bottom ∧
      jointLoss decay bottom ≤
        4656 * (97 - waves.card : ℝ) + decay * (√(864 * waves.card) * root) ∧
      (∃ size, 5 / 6 < size ∧ size < 1 ∧ ∀ question candidate,
        jointScores bottom question candidate =
          ((size / 97 : ℝ) : ℂ) * ∑ r : waves, waveAt r (answer question - candidate)) ∧
      ∃ largest > 0, ∀ rate, 0 < rate → rate < largest → ∀ good : AllWeights k l → Prop,
        (∀ᶠ weights in 𝓝 bottom, good weights) →
          ∃ starts : Set (AllWeights k l), IsOpen starts ∧ 0 < MeasureTheory.volume starts ∧
            ∀ start ∈ starts, ∃ limit, EndsRight decay rate (jointLoss decay bottom) start limit ∧
              (∀ j ∉ Set.range place, ∀ index, limit (.inl (j, index)) = 0) ∧
              (∀ u ∉ Set.range reader, ∀ index, limit (.inr (u, index)) = 0) ∧ good limit := by
  obtain ⟨first, first_pos, second, second_pos, room, floor, ceiling, right, scores⟩ :=
    exists_sharedNetwork_minimum place reader lines decay_pos root_pos root_eq small
  refine ⟨first, first_pos, second, second_pos, floor, ceiling, scores, ?_⟩
  set bottom := sharedNetwork (k := k) (l := l) place reader line turn first second
  have least : IsLocalMin (jointLoss decay) bottom := room.mono fun weights h => by
    linarith [mul_nonneg (div_pos decay_pos four_pos).le (spareSquare_nonneg place reader weights)]
  obtain ⟨largest, largest_pos, keep⟩ := exists_tendsto_near_isLocalMin
    (analyticOnNhd_jointLoss (k := k) (l := l) decay) (Set.toFinite {bottom}).isCompact
  refine ⟨largest, largest_pos, fun rate rate_pos rate_lt good near => ?_⟩
  obtain ⟨reach, reach_pos, all⟩ := Metric.eventually_nhds_iff_ball.mp
    (((eventually_all.mpr fun question => eventually_picksFirst (right question)).and room).and
      near)
  obtain ⟨starts, inside, starts_open, member⟩ := _root_.eventually_nhds_iff.mp
    (keep rate rate_pos rate_lt bottom rfl least reach reach_pos)
  refine ⟨starts, starts_open, starts_open.measure_pos MeasureTheory.volume ⟨_, member⟩,
    fun start here => ?_⟩
  obtain ⟨limit, close, same, minimum, tends⟩ := inside start here
  obtain ⟨⟨answers, spare⟩, kept_good⟩ := all limit close
  have none : spareSquare place reader limit = 0 := by
    refine le_antisymm ?_ (spareSquare_nonneg place reader limit)
    rw [same] at spare
    exact nonpos_of_mul_nonpos_right (by linarith) (div_pos decay_pos four_pos)
  have fixed : limit = kept (univ.map place) (univ.map reader) limit := by
    rwa [spareSquare, sq_eq_zero_iff, norm_eq_zero, sub_eq_zero] at none
  refine ⟨limit, ⟨tends, minimum, same, answers⟩, fun j outside index => ?_,
    fun u outside index => ?_, kept_good⟩
  · rw [fixed]
    exact kept_first_idle _ _ limit ((not_congr (mem_map_univ_iff place j)).mpr outside) index
  · rw [fixed]
    exact kept_second_idle _ _ limit ((not_congr (mem_map_univ_iff reader u)).mpr outside) index

/-- The waves of the squares with the characters, widths `96` and `48` and weight decay `1`: for
every small rate an open set of starts of positive volume leads to right answers. -/
example : ∃ largest > 0, ∀ rate, 0 < rate → rate < largest →
    ∃ starts : Set (AllWeights (ZMod 97)ˣ squares), IsOpen starts ∧
      0 < MeasureTheory.volume starts ∧
        ∀ start ∈ starts, ∃ value limit, EndsRight 1 rate value start limit := by
  have : Nonempty squares := (card_pos.mp (by rw [card_squares]; norm_num)).to_subtype
  obtain ⟨root, root_pos, root_eq⟩ := exists_root (count := squares.card) card_waves_pos
  have pressure := pressure_le (most := 833) card_waves_pos root_eq (by norm_num)
    (by rw [card_squares]; norm_num)
  obtain ⟨first, -, second, -, -, -, -, largest, largest_pos, runs⟩ := runs_end_near_sharedNetwork
    (Function.Embedding.refl (ZMod 97)ˣ) (Function.Embedding.refl squares)
    (sharedLines_characters squares) one_pos root_pos root_eq
    (by rw [one_mul]; exact pressure.trans_lt (by rw [card_squares]; norm_num))
  refine ⟨largest, largest_pos, fun rate rate_pos rate_lt => ?_⟩
  obtain ⟨starts, starts_open, positive, ends⟩ := runs rate rate_pos rate_lt
    (fun weights => ∀ question, 0 ≤ ‖jointScores weights question 0‖)
    (Eventually.of_forall fun _ _ => norm_nonneg _)
  refine ⟨starts, starts_open, positive, fun start member => ?_⟩
  obtain ⟨limit, right, -⟩ := ends start member
  exact ⟨_, limit, right⟩

end Transformer.TwoBases.SelfFound
