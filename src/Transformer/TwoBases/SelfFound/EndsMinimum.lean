module

public import Transformer.TwoBases.SelfFound.EndsQuiet
public import Transformer.TwoBases.SelfFound.EndsScores

/-!
# Local minima at every number of waves

Source: the question below which loss a run on `a / b + c` modulo 97 must end with Dirichlet
characters (`EndsMain`), for the training of all units at once in `TrainingJoint`.

* `exists_sharedNetwork_minimum`: take any nonempty set of nonzero waves. For every weight decay
  below an explicit bound there are two sizes such that, for any `96` lines of the denominator that
  these waves share, the network with one unit for each wave and one for each line, at these sizes,
  is a local minimum of the loss of all weights of both layers, at any widths that have room for it.
  It answers every question right. Its loss is near `4656` times the number of the waves that it
  does not have, and is the same for all such lines.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter Topology
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97

variable {k l : Type*} [Fintype k] [Fintype l] {waves : Finset (ZMod 97)ˣ}
  (place : (ZMod 97)ˣ ↪ k) (reader : waves ↪ l)

lemma mem_map_univ_iff {X Y : Type*} [Fintype X] (embedding : X ↪ Y) (y : Y) :
    y ∈ univ.map embedding ↔ y ∈ Set.range embedding := by simp

/-- What a set of weights has outside of the units of the network, as a square. -/
noncomputable def spareSquare (weights : AllWeights k l) : ℝ :=
  ‖weights - kept (univ.map place) (univ.map reader) weights‖ ^ 2

lemma spareSquare_nonneg (weights : AllWeights k l) : 0 ≤ spareSquare place reader weights :=
  sq_nonneg _

/-- **A local minimum for any set of waves and any lines that they share.** `root` is the sixth root
of `97` times the number of waves. The sizes `first` and `second` of the functions and the loss
`value` depend on the waves and the weight decay and not on the lines: the loss does not prefer the
characters to other lines that these waves share. Near the network the loss is at least its value
there plus `decay / 4` times the squares of the weights of all other units. -/
theorem exists_sharedNetwork_minimum [Nonempty waves] {decay root : ℝ} (decay_pos : 0 < decay)
    (root_pos : 0 < root) (root_eq : root ^ 6 = 97 * waves.card)
    (small : decay * (√(864 * waves.card) * root) < 4000 * waves.card) :
    ∃ first > 0, ∃ second > 0, ∃ value,
      4656 * (97 - waves.card : ℝ) ≤ value ∧
      value ≤ 4656 * (97 - waves.card : ℝ) + decay * (√(864 * waves.card) * root) ∧
      ∀ line turn, SharedLines waves line turn →
        jointLoss decay (sharedNetwork place reader line turn first second) = value ∧
        (∀ᶠ weights in 𝓝 (sharedNetwork place reader line turn first second),
          value + decay / 4 * spareSquare place reader weights ≤ jointLoss decay weights) ∧
        (∀ question, PicksFirst (sharedNetwork place reader line turn first second) question
          (answer question)) ∧
        ∃ size, 5 / 6 < size ∧ size < 1 ∧ ∀ question candidate,
          jointScores (sharedNetwork place reader line turn first second) question candidate =
            ((size / 97 : ℝ) : ℂ) * ∑ r : waves, waveAt r (answer question - candidate) := by
  have card_pos := card_waves_pos (waves := waves)
  obtain ⟨depth, first, second, depth_pos, first_pos, second_pos, deep, shallow, rests, product,
    even, pace⟩ := exists_rest_scales card_pos decay_pos root_pos small
  have fits := cube_of_product root_pos root_eq product
  refine ⟨first, first_pos, second, second_pos, 451632 + 9312 * waves.card * well 1 depth depth,
    ?_, ?_, fun line turn lines => ?_⟩
  · have : 0 ≤ 9312 * (waves.card : ℝ) * (1 / 2 * (depth ^ 3 - 1) ^ 2 +
        3 * (depth ^ 2 * (1 - depth ^ 3)) * depth) := by
      have := sub_pos.mpr shallow
      positivity
    rw [well]
    linarith
  · rw [rests]
    have := mul_le_mul_of_nonneg_left (well_le_of_rest deep)
      (by positivity : 0 ≤ 9312 * (waves.card : ℝ))
    linarith
  have value : jointLoss decay (sharedNetwork place reader line turn first second) =
      451632 + 9312 * waves.card * well 1 depth depth := by
    rw [jointLoss, jointError_shared place reader lines fits, norm_sq_shared place reader lines,
      well]
    linear_combination (3 / 2 * decay) * even + 3 * (waves.card : ℝ) * pace
  refine ⟨value, ?_, picksFirst_shared place reader lines fits depth_pos, depth ^ 3,
    by linarith [five_lt_cube deep], shallow, jointScores_shared place reader lines fits⟩
  have quiet : kept (univ.map place) (univ.map reader)
      (sharedNetwork place reader line turn first second) =
        sharedNetwork place reader line turn first second :=
    kept_eq_self _ _
      (fun j outside => first_shared_eq_zero place reader line turn first second
        ((not_congr (mem_map_univ_iff place j)).mp outside))
      fun u outside => second_shared_eq_zero place reader line turn first second
        ((not_congr (mem_map_univ_iff reader u)).mp outside)
  have near := eventually_le_jointLoss reader depth_pos (pow_pos second_pos 2) decay_pos
    (five_lt_cube deep) shallow root_eq rests pace
    (evenTables_network place reader lines second_pos fits)
  have onto : Tendsto (fun weights : AllWeights k l =>
      kept (univ.map place) (univ.map reader) weights)
      (𝓝 (sharedNetwork place reader line turn first second))
      (𝓝 (sharedNetwork place reader line turn first second)) := by
    have h := (continuous_kept (univ.map place) (univ.map reader)).tendsto
      (sharedNetwork place reader line turn first second)
    rwa [quiet] at h
  filter_upwards [onto.eventually near, eventually_kept_le _ _ quiet decay_pos] with weights low
    calm
  have bound := low fun u outside index => kept_second_idle _ _ weights
    ((not_congr (mem_map_univ_iff reader u)).mpr outside) index
  rw [spareSquare]
  linarith

/-- The waves of the squares with the characters, the least widths and weight decay `1`. -/
example : ∃ first > 0, ∃ second > 0, IsLocalMin (jointLoss 1)
    (sharedNetwork (Function.Embedding.refl (ZMod 97)ˣ) (Function.Embedding.refl squares)
      (fun i b => ((√96 : ℝ) : ℂ)⁻¹ * characterOf i (b : ZMod 97))
      (fun i r => characterOf i (r : ZMod 97)) first second) := by
  have : Nonempty squares := (card_pos.mp (by rw [card_squares]; norm_num)).to_subtype
  obtain ⟨root, root_pos, root_eq⟩ := exists_root (count := squares.card) card_waves_pos
  have pressure := pressure_le (most := 833) card_waves_pos root_eq (by norm_num)
    (by rw [card_squares]; norm_num)
  obtain ⟨first, first_pos, second, second_pos, value, -, -, network⟩ :=
    exists_sharedNetwork_minimum (Function.Embedding.refl (ZMod 97)ˣ)
      (Function.Embedding.refl squares) one_pos root_pos root_eq (by
        rw [one_mul]; exact pressure.trans_lt (by rw [card_squares]; norm_num))
  obtain ⟨same, room, -⟩ := network _ _ (sharedLines_characters squares)
  exact ⟨first, first_pos, second, second_pos, room.mono fun weights h => by
    linarith [spareSquare_nonneg (Function.Embedding.refl _) (Function.Embedding.refl _) weights]⟩

end Transformer.TwoBases.SelfFound
