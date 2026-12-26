module

public import Transformer.TwoBases.SelfFound.EndsMinimum
public import Transformer.TwoBases.SelfFound.EndsUnits
public import Transformer.TwoBases.SelfFound.JointCharacters

/-!
# Runs that end with the waves that they have

Source: the question below which loss a run on `a / b + c` modulo 97 must end with Dirichlet
characters (`EndsMain`), for the training of all units at once in `TrainingJoint`.

* `runs_end_near_sharedNetwork`: gradient descent from an open set of starts of positive volume ends
  in local minima near the network of `exists_sharedNetwork_minimum`, with exactly its loss, with
  one unit for each of its waves and lines, and with no other units.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter Topology MeasureTheory
open Transformer.Landscape.SaddleAvoidance
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97

variable {k l : Type*} [Fintype k] [Fintype l] {waves : Finset (ZMod 97)ˣ}
  (place : (ZMod 97)ˣ ↪ k) (reader : waves ↪ l)

/-- **Runs near a network with several waves end near it**: with its loss, which is the same for all
lines that these waves share, with one unit for each of its waves and lines up to the share
`tolerance`, with no weights in other units, and with any property `good` that all weights near it
have. -/
theorem runs_end_near_sharedNetwork [Nonempty waves] {decay root : ℝ} (decay_pos : 0 < decay)
    (root_pos : 0 < root) (root_eq : root ^ 6 = 97 * waves.card)
    (small : decay * (√(864 * waves.card) * root) < 4000 * waves.card) :
    ∃ first > 0, ∃ second > 0, ∃ value,
      4656 * (97 - waves.card : ℝ) ≤ value ∧
      value ≤ 4656 * (97 - waves.card : ℝ) + decay * (√(864 * waves.card) * root) ∧
      ∀ line turn, SharedLines waves line turn →
        let bottom := sharedNetwork (k := k) (l := l) place reader line turn first second
        (∃ size, 5 / 6 < size ∧ size < 1 ∧ ∀ question candidate,
          jointScores bottom question candidate =
            ((size / 97 : ℝ) : ℂ) * ∑ r : waves, waveAt r (answer question - candidate)) ∧
        ∃ largest > 0, ∀ rate, 0 < rate → rate < largest → ∀ tolerance > 0,
          ∀ good : AllWeights k l → Prop, (∀ᶠ weights in 𝓝 bottom, good weights) →
            ∃ starts : Set (AllWeights k l), IsOpen starts ∧ 0 < MeasureTheory.volume starts ∧
              ∀ start ∈ starts, ∃ limit, EndsRight decay rate value start limit ∧
                HoldsWaves tolerance waves limit ∧ HoldsLines tolerance line limit ∧
                (∀ j ∉ Set.range place, ∀ index, limit (.inl (j, index)) = 0) ∧ good limit := by
  obtain ⟨first, first_pos, second, second_pos, value, floor, ceiling, network⟩ :=
    exists_sharedNetwork_minimum place reader decay_pos root_pos root_eq small
  refine ⟨first, first_pos, second, second_pos, value, floor, ceiling, fun line turn lines => ?_⟩
  obtain ⟨equal, room, right, scores⟩ := network line turn lines
  refine ⟨scores, ?_⟩
  set bottom := sharedNetwork (k := k) (l := l) place reader line turn first second
  have least : IsLocalMin (jointLoss decay) bottom := room.mono fun weights h => by
    linarith [mul_nonneg (div_pos decay_pos four_pos).le (spareSquare_nonneg place reader weights)]
  obtain ⟨largest, largest_pos, keep⟩ := exists_tendsto_near_isLocalMin
    (analyticOnNhd_jointLoss (k := k) (l := l) decay) (Set.toFinite {bottom}).isCompact
  refine ⟨largest, largest_pos, fun rate rate_pos rate_lt tolerance tolerance_pos good near => ?_⟩
  obtain ⟨reach, reach_pos, all⟩ := Metric.eventually_nhds_iff_ball.mp
    ((((eventually_all.mpr fun question => eventually_picksFirst (right question)).and room).and
      near).and ((eventually_near_waves place reader line turn second_pos tolerance_pos).and
        (eventually_near_lines place reader line turn first_pos tolerance_pos)))
  obtain ⟨starts, inside, starts_open, member⟩ := _root_.eventually_nhds_iff.mp
    (keep rate rate_pos rate_lt bottom rfl least reach reach_pos)
  refine ⟨starts, starts_open, starts_open.measure_pos MeasureTheory.volume ⟨_, member⟩,
    fun start here => ?_⟩
  obtain ⟨limit, close, same, minimum, tends⟩ := inside start here
  obtain ⟨⟨⟨answers, spare⟩, kept_good⟩, near_waves, near_lines⟩ := all limit close
  have none : spareSquare place reader limit = 0 := by
    refine le_antisymm ?_ (spareSquare_nonneg place reader limit)
    rw [same, equal] at spare
    exact nonpos_of_mul_nonpos_right (by linarith) (div_pos decay_pos four_pos)
  have fixed : limit = kept (univ.map place) (univ.map reader) limit := by
    rwa [spareSquare, sq_eq_zero_iff, norm_eq_zero, sub_eq_zero] at none
  have idle : ∀ j ∉ Set.range place, ∀ index, limit (.inl (j, index)) = 0 := by
    intro j outside index
    rw [fixed]
    exact kept_first_idle _ _ limit ((not_congr (mem_map_univ_iff place j)).mpr outside) index
  refine ⟨limit, ⟨tends, minimum, same.trans equal, answers⟩, ⟨reader, near_waves,
    fun u outside index => ?_⟩, ⟨place, near_lines, idle⟩, idle, kept_good⟩
  rw [fixed]
  exact kept_second_idle _ _ limit ((not_congr (mem_map_univ_iff reader u)).mpr outside) index

/-- The waves of the squares with the characters, widths `96` and `48` and weight decay `1`. The
property `good` is a score near that of the network: at the right answer of a question the real part
stays above `2 / 5`, where the labels ask for `1`. -/
example : ∃ largest > 0, ∀ rate, 0 < rate → rate < largest →
    ∃ starts : Set (AllWeights (ZMod 97)ˣ squares), IsOpen starts ∧
      0 < MeasureTheory.volume starts ∧ ∀ start ∈ starts, ∃ value limit,
        EndsRight 1 rate value start limit ∧ HoldsWaves (1 / 100) squares limit ∧
          ∀ question, 2 / 5 < (jointScores limit question (answer question)).re := by
  have : Nonempty squares := (card_pos.mp (by rw [card_squares]; norm_num)).to_subtype
  obtain ⟨root, root_pos, root_eq⟩ := exists_root (count := squares.card) card_waves_pos
  have pressure := pressure_le (most := 833) card_waves_pos root_eq (by norm_num)
    (by rw [card_squares]; norm_num)
  obtain ⟨first, -, second, -, value, -, -, network⟩ := runs_end_near_sharedNetwork
    (Function.Embedding.refl (ZMod 97)ˣ) (Function.Embedding.refl squares) one_pos root_pos root_eq
    (by rw [one_mul]; exact pressure.trans_lt (by rw [card_squares]; norm_num))
  obtain ⟨⟨size, large, -, scores⟩, largest, largest_pos, runs⟩ :=
    network _ _ (sharedLines_characters squares)
  refine ⟨largest, largest_pos, fun rate rate_pos rate_lt => ?_⟩
  obtain ⟨starts, starts_open, positive, ends⟩ := runs rate rate_pos rate_lt (1 / 100)
    (by norm_num) (fun weights => ∀ question, 2 / 5 <
      (jointScores weights question (answer question)).re) (eventually_all.mpr fun question => by
        have score := Complex.continuous_re.comp
          (contDiff_jointScores (k := (ZMod 97)ˣ) (l := squares) question
            (answer question)).continuous
        refine (score.tendsto _).eventually_const_lt ?_
        simp only [Function.comp_apply, scores, sub_self, AddChar.map_zero_eq_one, sum_const,
          card_univ, Fintype.card_coe, card_squares, Complex.re_ofReal_mul]
        norm_num
        linarith)
  refine ⟨starts, starts_open, positive, fun start member => ?_⟩
  obtain ⟨limit, right, holds, -, -, high⟩ := ends start member
  exact ⟨_, limit, right, holds, high⟩

end Transformer.TwoBases.SelfFound
