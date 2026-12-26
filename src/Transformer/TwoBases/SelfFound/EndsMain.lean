module

public import Transformer.TwoBases.SelfFound.EndsForced
public import Transformer.TwoBases.SelfFound.EndsLead
public import Transformer.TwoBases.SelfFound.EndsRuns

/-!
# A low loss does not ask for the characters before half of it is gone

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself. Here all units of both layers are trained at once, by gradient descent with weight decay on
the squared error against the labels of all questions (`jointLoss`). From some random starts nearly
all characters and waves appeared (`experiments/capri_milli_convergence/tracks/joint-layers.md`),
and `joint_descent_keeps_many_units` says only how many units stay alive at a low loss. So: below
which loss must each living unit of the first layer be near one Dirichlet character?

* `joint_descent_ends_at_half_the_loss`: no level above `228144` does it, which is half of the loss
  `451632` of the network without weights and `2328` more. For a small weight decay there are local
  minima just above `228144` that open sets of starts lead to. All answers are right there, by more
  than a third of what the labels ask for, and no unit of the first layer is near a character. They
  lie near a network with `48` of the `96` waves that are not constant. Each unit of its first layer
  serves all of these waves, and is a character on one half of the denominators and zero on the
  other (`EndsHalves`).
* `joint_descent_ends_with_any_waves` (`EndsCounts`): with the characters too, runs end at every
  number of waves. So a loss near `4656 * (97 - n)` is a possible end for every `n` from `1` to
  `96`.
* `SharedLines.exists_character` (`EndsForced`): with more than `48` waves the functions that serve
  all of them are characters. So this construction gives no local minimum without characters below
  `228144`.
* `characters_of_low_loss` (`EndsExplicit`): at widths of exactly `97` and `97` and a tiny weight
  decay an explicit level does it, a multiple of the weight decay.

Between this level and `228144` the question is open. The theorems here do not say whether there is
a local minimum without characters there.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter Topology MeasureTheory
open Transformer.Landscape.SaddleAvoidance
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97

variable {k l : Type*} [Fintype k] [Fintype l]

omit [Fintype k] [Fintype l] in
lemma continuous_denominatorProduct (j : k) (character : MulChar (ZMod 97) ℂ) :
    Continuous fun weights : AllWeights k l =>
      ‖∑ b : (ZMod 97)ˣ, denominators weights j b * conj (character (b : ZMod 97))‖ ^ 2 := by
  unfold denominators
  fun_prop

omit [Fintype k] [Fintype l] in
lemma continuous_size_denominators (j : k) :
    Continuous fun weights : AllWeights k l => size (denominators weights j) := by
  unfold size denominators
  fun_prop

/-- **Half of the loss, all answers right, and no characters.** Take any widths of at least `96` and
`48` and any weight decay up to `200`. For every small constant rate and every `tolerance` there is
an open set of starts of positive volume from which gradient descent on all weights of both layers
converges to a local minimum of the loss, where the following holds.

* The loss is between `228144` and `228144 + 833 * decay`. Without weights it is `451632`.
* All `903264` questions are answered right, and the score of the right answer leads each other one
  by more than `1 / 3`, where the labels ask for `1`.
* Exactly `96` units of the first layer and `48` of the second have weights.
* None of these `96` units is near a Dirichlet character: of the square of its function of the
  denominator no character has more than `1 / 2` and a bit. A unit that is a multiple of one has
  `96` in place of `48 + tolerance` in the last line.

**What it does not say.** The starts are near the ends, and nothing is said about usual random
starts. It gives no local minimum without characters below `228144`, so it does not exclude that a
run below this level must end with them. -/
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
          ∃ (living : Finset k) (readers : Finset l), living.card = 96 ∧ readers.card = 48 ∧
            (∀ j ∉ living, ∀ index, limit (.inl (j, index)) = 0) ∧
            (∀ u ∉ readers, ∀ index, limit (.inr (u, index)) = 0) ∧
            (∀ u ∈ readers, ∃ index, limit (.inr (u, index)) ≠ 0) ∧
            ∀ j ∈ living, denominators limit j ≠ 0 ∧ ∀ character : MulChar (ZMod 97) ℂ,
              ‖∑ b : (ZMod 97)ˣ, denominators limit j b * conj (character (b : ZMod 97))‖ ^ 2 ≤
                (48 + tolerance) * size (denominators limit j) ^ 2 := by
  have card : squares.card = 48 := card_squares
  have : Nonempty squares := (card_pos.mp (by rw [card]; norm_num)).to_subtype
  obtain ⟨place⟩ : Nonempty ((ZMod 97)ˣ ↪ k) :=
    Function.Embedding.nonempty_of_card_le (by rwa [card_nonzero])
  obtain ⟨reader⟩ : Nonempty (squares ↪ l) :=
    Function.Embedding.nonempty_of_card_le (by rwa [Fintype.card_coe, card])
  obtain ⟨root, root_pos, root_eq⟩ := exists_root (count := squares.card)
    (by rw [card]; norm_num)
  have pressure := pressure_le (most := 833) (by rw [card]; norm_num) root_eq (by norm_num)
    (by rw [card]; norm_num)
  have cost : decay * (√(864 * squares.card) * root) ≤ 833 * decay := by
    rw [mul_comm 833]
    exact mul_le_mul_of_nonneg_left pressure decay_pos.le
  obtain ⟨first, first_pos, second, second_pos, floor, ceiling, ⟨fraction, large, -, scores⟩,
    largest, largest_pos, runs⟩ :=
    runs_end_near_sharedNetwork place reader sharedLines_halves decay_pos root_pos root_eq
      (cost.trans_lt (by rw [card]; norm_num; linarith))
  refine ⟨largest, largest_pos, fun rate rate_pos rate_lt tolerance tolerance_pos => ?_⟩
  set bottom := sharedNetwork (k := k) (l := l) place reader halfLine
    (fun i r => characterOf i (r : ZMod 97)) first second with hbottom
  have leads : ∀ᶠ weights in 𝓝 bottom, ∀ question, ∀ candidate, candidate ≠ answer question →
      (jointScores weights question candidate).re + 1 / 3 <
        (jointScores weights question (answer question)).re := by
    refine eventually_all.mpr fun question => eventually_all.mpr fun candidate => ?_
    by_cases same : candidate = answer question
    · exact Eventually.of_forall fun _ differs => absurd same differs
    · have score (candidate : ZMod 97) : Continuous fun weights : AllWeights k l =>
          (jointScores weights question candidate).re :=
        Complex.continuous_re.comp (contDiff_jointScores question candidate).continuous
      refine ((((score candidate).add continuous_const).tendsto bottom).eventually_lt
        ((score (answer question)).tendsto bottom) ?_).mono fun _ less _ => less
      simp only [Pi.add_apply, scores, sub_self]
      exact lead_of_squares large (sub_ne_zero.mpr (Ne.symm same))
  have readings : ∀ᶠ weights in 𝓝 bottom, ∀ r : squares,
      weights (.inr (reader r, .inl ((r : (ZMod 97)ˣ) : ZMod 97))) ≠ 0 := by
    refine eventually_all.mpr fun r => ContinuousAt.eventually_ne
      (continuous_weight _).continuousAt ?_
    have value := reads_shared place reader halfLine (fun i r => characterOf i (r : ZMod 97))
      first second r ((r : (ZMod 97)ˣ) : ZMod 97)
    rw [ite_eq_left rfl] at value
    exact value.trans_ne (Complex.ofReal_ne_zero.mpr second_pos.ne')
  have values (i : (ZMod 97)ˣ) : denominators bottom (place i) = fun b =>
      (first : ℂ) * halfLine i b := funext fun b => denominators_shared place reader _ _ _ _ i b
  have sizes (i : (ZMod 97)ˣ) : size (denominators bottom (place i)) ^ 2 = first ^ 2 := by
    have own := sharedLines_halves.orthonormal i i
    rw [ite_eq_left rfl] at own
    simp only [Complex.mul_conj'] at own
    have unit : size (halfLine i) ^ 2 = 1 := by
      rw [size_sq_eq_sum]
      exact_mod_cast own
    rw [values, size_sq_mul, unit, Complex.norm_real, Real.norm_eq_abs, sq_abs, mul_one]
  have lines : ∀ᶠ weights in 𝓝 bottom, ∀ i, size (denominators weights (place i)) ≠ 0 ∧
      ∀ character : MulChar (ZMod 97) ℂ,
        ‖∑ b : (ZMod 97)ˣ, denominators weights (place i) b *
          conj (character (b : ZMod 97))‖ ^ 2 ≤
            (48 + tolerance) * size (denominators weights (place i)) ^ 2 := by
    refine eventually_all.mpr fun i => ((continuous_size_denominators
      (place i)).continuousAt.eventually_ne fun zero => ?_).and
        (eventually_all.mpr fun character => ?_)
    · have h := sizes i
      rw [zero, zero_pow two_ne_zero] at h
      exact (pow_pos first_pos 2).ne h
    · refine (((continuous_denominatorProduct (place i) character).tendsto bottom).eventually_lt
        ((continuous_const.mul ((continuous_size_denominators (place i)).pow 2)).tendsto bottom)
          ?_).mono fun _ less => less.le
      have part := mul_le_mul_of_nonneg_left (norm_sq_halfLine_le i character) (sq_nonneg first)
      simp only [Pi.mul_apply, Pi.pow_apply, sizes]
      simp only [values, mul_assoc, ← mul_sum]
      rw [norm_mul, mul_pow, Complex.norm_real, Real.norm_eq_abs, sq_abs]
      linarith [mul_pos tolerance_pos (pow_pos first_pos 2)]
  obtain ⟨starts, starts_open, positive, ends⟩ := runs rate rate_pos rate_lt _
    ((leads.and readings).and lines)
  refine ⟨starts, starts_open, positive, fun start member => ?_⟩
  obtain ⟨limit, ⟨tends, least, value, -⟩, firstIdle, secondIdle, ⟨lead, reading⟩, line⟩ :=
    ends start member
  rw [card] at floor
  rw [card] at ceiling cost
  refine ⟨limit, tends, least, ?_, ?_, lead, univ.map place, univ.map reader,
    by rw [card_map, card_univ, card_nonzero],
    by rw [card_map, card_univ, Fintype.card_coe, card],
    fun j outside => firstIdle j ((not_congr (mem_map_univ_iff place j)).mp outside),
    fun u outside => secondIdle u ((not_congr (mem_map_univ_iff reader u)).mp outside),
    fun u => ?_, fun j => ?_⟩
  · rw [value]
    norm_num at floor
    exact floor
  · rw [value]
    norm_num at ceiling cost
    linarith
  · rw [mem_map_univ_iff]
    rintro ⟨r, rfl⟩
    exact ⟨_, reading r⟩
  · rw [mem_map_univ_iff]
    rintro ⟨i, rfl⟩
    exact ⟨size_ne_zero.mp (line i).1, (line i).2⟩

/-- The least widths and weight decay `1`: the loss at the end is between `228144` and `228977`. -/
example := joint_descent_ends_at_half_the_loss (k := Fin 96) (l := Fin 48) (by simp) (by simp)
  one_pos (by norm_num)

end Transformer.TwoBases.SelfFound
