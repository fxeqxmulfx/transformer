module

public import Transformer.TwoBases.SelfFound.EndsMixtures
public import Transformer.TwoBases.SelfFound.EndsRuns

/-!
# Runs with half of the waves end with any mixture of two characters

Source: the question below which loss a run on `a / b + c` modulo 97 must end with Dirichlet
characters (`EndsMain`), for the training of all units at once in `TrainingJoint`.

* `squares_end_with_any_mixture`: with the waves of the `48` squares open sets of starts of positive
  volume lead to local minima where each unit of the first layer mixes a character and its product
  with the Legendre symbol, in proportions that are chosen beforehand, for each such pair its own.
  All these ends have exactly the same loss, the pure characters among them.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter Topology MeasureTheory
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97

variable {k l : Type*} [Fintype k] [Fintype l]

/-- The square of what a unit of the first layer has of a character. A unit whose function of the
denominator is a multiple of this character has `96` times the square of its size. -/
noncomputable def characterSquare (weights : AllWeights k l) (j : k)
    (character : MulChar (ZMod 97) ℂ) : ℝ :=
  ‖∑ b : (ZMod 97)ˣ, denominators weights j b * conj (character (b : ZMod 97))‖ ^ 2

/-- **Half of the waves, and any mixture of two characters.** Take any widths of at least `96` and
`48` and any weight decay up to `200`. There is one `value` of the loss, between `228144` and
`228144 + 833 * decay`, such that this holds for any `Proportions` of the two characters in a unit,
which may differ from pair to pair. For every small constant rate and every `tolerance` there is an
open set of starts of positive volume from which gradient descent on all weights of both layers
converges to a local minimum with exactly the loss `value`, where all `903264` answers are right and
the following holds.

* The score of the right answer leads each other one by more than `1 / 3`, where the labels ask for
  `1`.
* The second layer has one unit for each of the `48` waves of the squares, and the first one for
  each `mixture`: `own` times a character plus or minus `other` times its product with the Legendre
  symbol. This is up to the share `tolerance`, and no other units have weights.
* If the squares of all these numbers are at most `most`, no unit of the first layer has a larger
  share of one character than `most` and a bit.

With `own = 1` and `other = 0` these are the pure characters, so the loss does not prefer them.

**What it does not say.** The starts are near the ends, and nothing is said about usual random
starts, nor which mixtures they would lead to. -/
theorem squares_end_with_any_mixture (firstWidth : 96 ≤ Fintype.card k)
    (secondWidth : 48 ≤ Fintype.card l) {decay : ℝ} (decay_pos : 0 < decay)
    (decay_le : decay ≤ 200) :
    ∃ value, 228144 ≤ value ∧ value ≤ 228144 + 833 * decay ∧
      ∀ own other, Proportions own other →
      ∀ most, (∀ character, own character ^ 2 ≤ most ∧ other character ^ 2 ≤ most) →
      ∃ largest > 0, ∀ rate, 0 < rate → rate < largest → ∀ tolerance > 0,
      ∃ starts : Set (AllWeights k l), IsOpen starts ∧ 0 < MeasureTheory.volume starts ∧
        ∀ start ∈ starts, ∃ limit, EndsRight decay rate value start limit ∧
          (∀ question, ∀ candidate ≠ answer question,
            (jointScores limit question candidate).re + 1 / 3 <
              (jointScores limit question (answer question)).re) ∧
          HoldsWaves tolerance squares limit ∧ HoldsLines tolerance (mixture own other) limit ∧
          ∀ j character, characterSquare limit j character ≤
            (96 * most + tolerance) * size (denominators limit j) ^ 2 := by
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
  obtain ⟨first, first_pos, second, second_pos, value, floor, ceiling, network⟩ :=
    runs_end_near_sharedNetwork place reader decay_pos root_pos root_eq
      (cost.trans_lt (by rw [card]; norm_num; linarith))
  rw [card] at floor
  rw [card] at ceiling cost
  norm_num at floor ceiling cost
  refine ⟨value, floor, by linarith, fun own other proportions most shares_le => ?_⟩
  obtain ⟨⟨fraction, large, -, scores⟩, largest, largest_pos, runs⟩ :=
    network _ _ (sharedLines_mixed proportions)
  refine ⟨largest, largest_pos, fun rate rate_pos rate_lt tolerance tolerance_pos => ?_⟩
  set bottom := sharedNetwork (k := k) (l := l) place reader (mixedLine own other)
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
      refine ((((score candidate).fun_add continuous_const).tendsto bottom).eventually_lt
        ((score (answer question)).tendsto bottom) ?_).mono fun _ less _ => less
      simp only [scores, sub_self]
      exact lead_of_squares large (sub_ne_zero.mpr (Ne.symm same))
  have values (i : (ZMod 97)ˣ) : denominators bottom (place i) = fun b =>
      (first : ℂ) * mixedLine own other i b :=
    funext fun b => denominators_shared place reader _ _ _ _ i b
  have shares : ∀ᶠ weights in 𝓝 bottom, ∀ i character, characterSquare weights (place i) character ≤
      (96 * most + tolerance) * size (denominators weights (place i)) ^ 2 := by
    refine eventually_all.mpr fun i => eventually_all.mpr fun character => ?_
    have left : Continuous fun weights : AllWeights k l =>
        characterSquare weights (place i) character := by
      unfold characterSquare denominators
      fun_prop
    have right : Continuous fun weights : AllWeights k l =>
        (96 * most + tolerance) *
          size (denominators weights (place i)) ^ 2 := by
      unfold size denominators
      fun_prop
    refine ((left.tendsto bottom).eventually_lt (right.tendsto bottom) ?_).mono
      fun _ less => less.le
    have unit : size (mixedLine own other i) ^ 2 = 1 := by
      have self := (sharedLines_mixed proportions).orthonormal i i
      rw [ite_eq_left rfl] at self
      simp only [Complex.mul_conj'] at self
      rw [size_sq_eq_sum]
      exact_mod_cast self
    have part := mul_le_mul_of_nonneg_left ((norm_sq_mixedLine_le own other i character).trans
      (mul_le_mul_of_nonneg_left (max_le (shares_le _).1 (shares_le _).2) (by norm_num)))
      (sq_nonneg first)
    rw [characterSquare, values, size_sq_mul, unit]
    simp only [mul_assoc, ← mul_sum]
    rw [norm_mul, mul_pow, Complex.norm_real, Real.norm_eq_abs, sq_abs]
    linarith [mul_pos tolerance_pos (pow_pos first_pos 2)]
  have factor_ne : ((√96 : ℝ) : ℂ)⁻¹ ≠ 0 := by
    refine inv_ne_zero (Complex.ofReal_ne_zero.mpr ?_)
    positivity
  obtain ⟨starts, starts_open, positive, ends⟩ := runs rate rate_pos rate_lt
    (min tolerance (tolerance * ‖((√96 : ℝ) : ℂ)⁻¹‖))
    (lt_min tolerance_pos (mul_pos tolerance_pos (norm_pos_iff.mpr factor_ne))) _
    (leads.and shares)
  refine ⟨starts, starts_open, positive, fun start member => ?_⟩
  obtain ⟨limit, right, wavesHeld, linesHeld, idle, lead, share⟩ := ends start member
  refine ⟨limit, right, lead, wavesHeld.mono (min_le_left _ _),
    (linesHeld.mono (min_le_right _ _)).change characterOf.symm factor_ne fun character b => by
      rw [mixedLine, Equiv.apply_symm_apply], fun j character => ?_⟩
  by_cases used : j ∈ Set.range place
  · obtain ⟨i, rfl⟩ := used
    exact share i character
  · have zero (b) : denominators limit j b = 0 := idle j used _
    simp [characterSquare, size, zero]

/-- The least widths, weight decay `1`, and mixtures with the shares `9 / 25` and `16 / 25`. -/
example : ∃ value, 228144 ≤ value ∧ ∃ largest > 0, ∀ rate, 0 < rate → rate < largest →
    ∃ starts : Set (AllWeights (Fin 96) (Fin 48)), 0 < MeasureTheory.volume starts ∧
      ∀ start ∈ starts, ∃ limit, EndsRight 1 rate value start limit ∧
        HoldsLines (1 / 100) (mixture (fun _ => 3 / 5) fun _ => 4 / 5) limit := by
  obtain ⟨value, floor, -, mixtures⟩ := squares_end_with_any_mixture (k := Fin 96) (l := Fin 48)
    (by simp) (by simp) one_pos (by norm_num)
  obtain ⟨largest, largest_pos, runs⟩ := mixtures (fun _ => 3 / 5) (fun _ => 4 / 5)
    ⟨fun _ => by norm_num, fun _ => rfl, fun _ => rfl⟩ (16 / 25) fun _ => by norm_num
  refine ⟨value, floor, largest, largest_pos, fun rate rate_pos rate_lt => ?_⟩
  obtain ⟨starts, -, positive, ends⟩ := runs rate rate_pos rate_lt (1 / 100) (by norm_num)
  refine ⟨starts, positive, fun start member => ?_⟩
  obtain ⟨limit, right, -, -, lines, -⟩ := ends start member
  exact ⟨limit, right, lines⟩

end Transformer.TwoBases.SelfFound
