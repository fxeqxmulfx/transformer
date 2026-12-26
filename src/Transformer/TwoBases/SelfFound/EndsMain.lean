module

public import Transformer.TwoBases.SelfFound.EndsAgree
public import Transformer.TwoBases.SelfFound.EndsAnyMixture
public import Transformer.TwoBases.SelfFound.EndsForced

/-!
# A low loss does not ask for one character in each unit before half of it is gone

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself. Here all units of both layers are trained at once, by gradient descent with weight decay on
the squared error against the labels of all questions (`jointLoss`). From some random starts nearly
all characters and waves appeared (`experiments/capri_milli_convergence/tracks/joint-layers.md`),
and `joint_descent_keeps_many_units` says only how many units stay alive at a low loss. So: below
which loss must each living unit of the first layer be near one Dirichlet character?

* `squares_end_with_any_mixture` (`EndsAnyMixture`): with the waves of the `48` squares each unit of
  the first layer may mix two characters, one and its product with the Legendre symbol, in any
  proportion, for each of the `48` pairs its own. Open sets of starts lead to local minima with
  every such choice, and all of them have the same loss. The pure characters are one of the
  mixtures, and the loss does not prefer them.
* `joint_descent_ends_at_half_the_loss`: the even mixtures. No unit has more than a half and a bit
  of one character, all answers are right by more than a third of what the labels ask for, and the
  loss is at most `228144 + 833 * decay`, against `451632` without weights. So at widths of at least
  `96` and `48` a level that asks for one character in each unit lies at most there, and one that
  does so for all small weight decays lies at most at `228144`.
* `joint_descent_ends_with_any_waves`: with the pure characters runs end at every set of waves. So a
  loss near `4656 * (97 - n)` is a possible end for every `n` from `1` to `96`.
* `two_characters_of_squares` (`EndsAgree`): a unit that serves all waves of the squares holds two
  such characters at most. No table is behind these ends.
* `SharedLines.exists_character` (`EndsForced`): with more than `48` waves the functions that serve
  all of them are characters. So this construction gives nothing below `228144`.
* `characters_of_low_loss` (`EndsExplicit`): at widths of exactly `97` and `97` and a tiny weight
  decay an explicit level does ask for one character in each unit, a multiple of the weight decay.
* `characters_of_shared` (`EndsServedLines`): each unit of the explicit networks `sharedNetwork`,
  near which the runs above end, holds only characters that agree at all ratios of the waves. This
  is by their construction.
* `exists_class_of_service` (`EndsServed`): in any network of this kind a unit whose mean service of
  its waves is above their `blur` holds an explicit share of such characters.
  `characters_of_layer` (`EndsServedLayer`) has the same from the `excess` of the path sizes of the
  first layer, and says nothing unless that is small beside them. For real weights
  `real_pairs_of_layer` (`EndsServedRealLayer`) takes its place.

Between this level and `228144` the question is open. The theorems here do not say whether there is
a local minimum with other units there. A candidate at `223488` has the constant wave besides those
of the squares; see `experiments/capri_milli_convergence/tracks/units-and-waves.md`.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter Topology MeasureTheory
open Transformer.Landscape.SaddleAvoidance
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97

variable {k l : Type*} [Fintype k] [Fintype l]

/-- **Half of the loss, all answers right, and no unit near one character.** This is
`squares_end_with_any_mixture` for the even mixtures. Take any widths of at least `96` and `48` and
any weight decay up to `200`. For every small constant rate and every `tolerance` there is an open
set of starts of positive volume from which gradient descent on all weights of both layers converges
to a local minimum of the loss, where the following holds.

* The loss is between `228144` and `228144 + 833 * decay`. Without weights it is `451632`.
* All `903264` questions are answered right, and the score of the right answer leads each other one
  by more than `1 / 3`, where the labels ask for `1`.
* Exactly `96` units of the first layer and `48` of the second have weights.
* None of these `96` units is near one Dirichlet character: no character has more than `1 / 2` and a
  bit of the square of its function of the denominator. A multiple of a character has `96` in place
  of `48 + tolerance` in the last line.

**What it does not say.** The units are not free of characters: each is near an even mixture of two
of them. At other starts runs end with pure characters at exactly the same loss. The starts are near
the ends, and nothing is said about usual random starts. It gives no local minimum with such units
below `228144`, so it does not exclude that a run below this level must end with one character in
each unit. -/
theorem joint_descent_ends_at_half_the_loss (firstWidth : 96 ≤ Fintype.card k)
    (secondWidth : 48 ≤ Fintype.card l) {decay : ℝ} (decay_pos : 0 < decay)
    (decay_le : decay ≤ 200) :
    ∃ largest > 0, ∀ rate, 0 < rate → rate < largest → ∀ tolerance > 0,
      ∃ starts : Set (AllWeights k l), IsOpen starts ∧ 0 < MeasureTheory.volume starts ∧
        ∀ start ∈ starts, ∃ limit,
          Tendsto (fun step => (gradientStep (jointLoss decay) rate)^[step] start) atTop
            (𝓝 limit) ∧
          IsLocalMin (jointLoss decay) limit ∧
          228144 ≤ jointLoss decay limit ∧ jointLoss decay limit ≤ 228144 + 833 * decay ∧
          (∀ question, ∀ candidate ≠ answer question,
            (jointScores limit question candidate).re + 1 / 3 <
              (jointScores limit question (answer question)).re) ∧
          {j | ∃ index, limit (.inl (j, index)) ≠ 0}.ncard = 96 ∧
          {u | ∃ index, limit (.inr (u, index)) ≠ 0}.ncard = 48 ∧
          ∀ j character, characterSquare limit j character ≤
            (48 + tolerance) * size (denominators limit j) ^ 2 := by
  obtain ⟨value, floor, ceiling, mixtures⟩ :=
    squares_end_with_any_mixture (k := k) (l := l) firstWidth secondWidth decay_pos decay_le
  obtain ⟨largest, largest_pos, runs⟩ := mixtures _ _ proportions_even (1 / 2)
    fun _ => ⟨(Real.sq_sqrt (by norm_num)).le, (Real.sq_sqrt (by norm_num)).le⟩
  refine ⟨largest, largest_pos, fun rate rate_pos rate_lt tolerance tolerance_pos => ?_⟩
  obtain ⟨starts, starts_open, positive, ends⟩ := runs rate rate_pos rate_lt
    (min tolerance (1 / 2)) (lt_min tolerance_pos (by norm_num))
  refine ⟨starts, starts_open, positive, fun start member => ?_⟩
  obtain ⟨limit, ⟨tends, least, same, -⟩, lead, wavesHeld, linesHeld, share⟩ := ends start member
  have small : min tolerance (1 / 2) < 1 := (min_le_right _ _).trans_lt (by norm_num)
  refine ⟨limit, tends, least, floor.trans_eq same.symm, same.trans_le ceiling, lead, ?_, ?_,
    fun j character => (share j character).trans ?_⟩
  · rw [linesHeld.ncard_living small fun character =>
      exists_one_le_norm_mixture proportions_even _,
      ← Nat.card_congr characterOf, Nat.card_eq_fintype_card, card_nonzero]
  · rw [wavesHeld.ncard_living small, card_squares]
  · refine mul_le_mul_of_nonneg_right ?_ (sq_nonneg _)
    linarith [min_le_left tolerance (1 / 2)]

/-- The least widths and weight decay `1`: the loss at the end is between `228144` and `228977`. -/
example := joint_descent_ends_at_half_the_loss (k := Fin 96) (l := Fin 48) (by simp) (by simp)
  one_pos (by norm_num)

/-- **Runs end at every number of waves.** Take any nonempty set `waves` of nonzero residues, for
the waves `x ↦ ψ (r * x)` with `r` in it, any widths of at least `96` and the number of these waves,
and any weight decay up to `60`. For every small constant rate and every `tolerance` there is an
open set of starts of positive volume from which gradient descent on all weights of both layers
converges to a local minimum of the loss, where the following holds.

* The loss is at least `4656` for each of the `97` waves that is not in `waves`, and at most
  `65 * decay` more for each that is.
* All `903264` questions are answered right.
* The second layer has one unit for each wave in `waves`, up to the share `tolerance`, and all other
  units of this layer have no weights (`HoldsWaves`).
* The first layer has one unit for each of the `96` Dirichlet characters, up to the same share, and
  all other units of this layer have no weights (`HoldsLines`).

For a `tolerance` below `1` the units that are named do have weights (`HoldsWaves.ncard_living`,
`HoldsLines.ncard_living`). So with all answers right and the characters in place a run can stop at
any of these levels for good.

**What it does not say.** The starts are near the ends, and nothing is said about usual random
starts. -/
theorem joint_descent_ends_with_any_waves {waves : Finset (ZMod 97)ˣ} (nonempty : waves.Nonempty)
    (firstWidth : 96 ≤ Fintype.card k) (secondWidth : waves.card ≤ Fintype.card l) {decay : ℝ}
    (decay_pos : 0 < decay) (decay_le : decay ≤ 60) :
    ∃ value, 4656 * (97 - waves.card : ℝ) ≤ value ∧
      value ≤ 4656 * (97 - waves.card : ℝ) + 65 * decay * waves.card ∧
      ∃ largest > 0, ∀ rate, 0 < rate → rate < largest → ∀ tolerance > 0,
      ∃ starts : Set (AllWeights k l), IsOpen starts ∧ 0 < MeasureTheory.volume starts ∧
        ∀ start ∈ starts, ∃ limit, EndsRight decay rate value start limit ∧
          HoldsWaves tolerance waves limit ∧
          HoldsLines tolerance (fun (character : MulChar (ZMod 97) ℂ) (b : (ZMod 97)ˣ) =>
            character (b : ZMod 97)) limit := by
  have : Nonempty waves := nonempty.to_subtype
  have count_pos := card_waves_pos (waves := waves)
  have count_ge : (1 : ℝ) ≤ waves.card := by exact_mod_cast nonempty.card_pos
  obtain ⟨place⟩ : Nonempty ((ZMod 97)ˣ ↪ k) :=
    Function.Embedding.nonempty_of_card_le (by rwa [card_nonzero])
  obtain ⟨reader⟩ : Nonempty (waves ↪ l) :=
    Function.Embedding.nonempty_of_card_le (by rwa [Fintype.card_coe])
  obtain ⟨root, root_pos, root_eq⟩ := exists_root count_pos
  have pressure := pressure_le (most := 65 * waves.card) count_pos root_eq (by positivity) (by
    have h := pow_le_pow_right₀ count_ge (by norm_num : 4 ≤ 6)
    rw [mul_pow]
    linarith [pow_pos count_pos 6])
  have cost : decay * (√(864 * waves.card) * root) ≤ 65 * decay * waves.card := by
    calc _ ≤ decay * (65 * waves.card) := mul_le_mul_of_nonneg_left pressure decay_pos.le
      _ = _ := by ring
  obtain ⟨first, -, second, -, value, floor, ceiling, network⟩ :=
    runs_end_near_sharedNetwork place reader decay_pos root_pos root_eq (cost.trans_lt (by
      have := mul_le_mul_of_nonneg_right decay_le count_pos.le
      linarith))
  obtain ⟨-, largest, largest_pos, runs⟩ := network _ _ (sharedLines_characters waves)
  refine ⟨value, floor, ceiling.trans (by linarith), largest, largest_pos,
    fun rate rate_pos rate_lt tolerance tolerance_pos => ?_⟩
  have factor_ne : ((√96 : ℝ) : ℂ)⁻¹ ≠ 0 := by
    refine inv_ne_zero (Complex.ofReal_ne_zero.mpr ?_)
    positivity
  have factor_pos := norm_pos_iff.mpr factor_ne
  have share_pos : 0 < min tolerance (tolerance * ‖((√96 : ℝ) : ℂ)⁻¹‖) :=
    lt_min tolerance_pos (mul_pos tolerance_pos factor_pos)
  obtain ⟨starts, starts_open, positive, ends⟩ := runs rate rate_pos rate_lt _ share_pos
    (fun _ => True) (Eventually.of_forall fun _ => trivial)
  refine ⟨starts, starts_open, positive, fun start member => ?_⟩
  obtain ⟨limit, right, wavesHeld, linesHeld, -⟩ := ends start member
  exact ⟨limit, right, wavesHeld.mono (min_le_left _ _),
    (linesHeld.mono (min_le_right _ _)).change characterOf.symm factor_ne fun character b => by
      rw [Equiv.apply_symm_apply]⟩

/-- The two waves `ψ (x)` and `ψ (-x)`, widths `97` and `97` and weight decay `1`. -/
example := joint_descent_ends_with_any_waves (k := Fin 97) (l := Fin 97) (waves := {1, -1})
  (insert_nonempty _ _) (by simp) (card_le_two.trans (by simp)) one_pos (by norm_num)

end Transformer.TwoBases.SelfFound
