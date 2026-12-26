module

public import Transformer.TwoBases.SelfFound.JointFew
public import Transformer.TwoBases.SelfFound.JointLead
public import Transformer.TwoBases.SelfFound.JointOneWave
public import Transformer.TwoBases.SelfFound.JointStart

/-!
# Runs of both layers at once that end in a table

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`.

* `joint_descent_ends_in_a_table`: for an open set of starts of positive volume gradient descent on
  all weights of both layers goes from answers that are all off by `shift` to right answers, on all
  questions whose denominator is in a chosen set, and ends in a local minimum of the loss with one
  additive wave and a table of these denominators. Table and wave are there from the start.
* `IsOneWaveTable.le_jointLoss`: such an end keeps `96 / 97` of the loss of the network without
  weights.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter Topology MeasureTheory
open Transformer.Landscape.SaddleAvoidance
open Transformer.Grokking.FlatSpectrum.DivisionSum

variable {k l : Type*} [Fintype k] [Fintype l]

/-- **One wave leaves nearly the whole loss**: near a table with one wave the loss is at least
`446976`, against `451632` for the network without weights. -/
theorem IsOneWaveTable.le_jointLoss {tolerance : ℝ} {living : Finset (ZMod 97)ˣ}
    {wave : AddChar (ZMod 97) ℂ} {weights : AllWeights k l}
    (near : IsOneWaveTable tolerance living wave weights) {decay : ℝ} (decay_nonneg : 0 ≤ decay) :
    446976 ≤ jointLoss decay weights := by
  obtain ⟨-, unit, -, idle, -⟩ := near
  have h := le_jointLoss_of_few_second (used := {unit}) decay_nonneg fun u outside index =>
    idle u (fun same => outside (mem_singleton.mpr same)) index
  rw [card_singleton] at h
  norm_num at h
  exact h

/-- Weights whose loss is not above that of a minimum with room in the units that are not chosen
have nothing in these units. -/
lemma idle_of_room {living : Finset (ZMod 97)ˣ} {place : living ↪ k} {unit : l} {decay value : ℝ}
    (decay_pos : 0 < decay) {limit : AllWeights k l} (same : jointLoss decay limit = value)
    (room : value + decay / 4 * restSquares place unit limit ≤ jointLoss decay limit) :
    (∀ j ∉ Set.range place, ∀ index, limit (.inl (j, index)) = 0) ∧
      ∀ u ≠ unit, ∀ index, limit (.inr (u, index)) = 0 := by
  have empty : restSquares place unit limit = 0 := by
    have nonneg := restSquares_nonneg place unit limit
    nlinarith
  constructor
  · intro j outside index
    have h := first_weight_le place unit limit outside index
    rwa [empty, Real.sqrt_zero, norm_le_zero_iff] at h
  · intro u outside index
    have h := second_weight_le place unit limit outside index
    rwa [empty, Real.sqrt_zero, norm_le_zero_iff] at h

/-- **Runs that end in one wave and a table.** Take any nonempty set `living` of denominators, any
widths with room for it (`living.card` units in the first layer and one in the second), an additive
wave that is not constant, and a `shift` at which its real part is positive. Let the weight decay be
small, by the explicit bound `decay_lt`. Then for every small rate, constant through the whole run,
there is an open set of starts of positive volume from which gradient descent on all weights of both
layers at once does this:

* at the start the network answers `a / b + c + shift` to every question with `b` in `living`, so
  for `shift ≠ 0` all these answers are wrong, and for `shift = 0` all are right already;
* the run converges to a local minimum of the loss;
* there it answers all these questions right, and to questions with other denominators it gives all
  candidates scores below `tolerance`;
* there it is one additive wave with a table of the denominators (`IsOneWaveTable`): each unit of
  the first layer answers to one denominator and has no Dirichlet character.

**How little this fits.** The loss at the end is between `446976` and `451632`, the loss without any
weights. All scores are below `1 / 97`, where the label asks for `1`, and the right answer leads the
next candidate by less than `2.2 / 10 ^ 5`.

**What it does not say.** The starts lie near networks that have the wave and the table already,
with a wrong phase or with the right one; the run turns the phase, settles the scales and empties
the units that are not used. Nothing is said about how likely such starts are for a usual
initialization, or that a wave is found from nothing. The bound on the rate and the size of the set
are not computed, and the set may depend on the rate and on `tolerance`. All questions are in the
training data. -/
theorem joint_descent_ends_in_a_table {living : Finset (ZMod 97)ˣ} (nonempty : living.Nonempty)
    (width : living.card ≤ Fintype.card k) [Nonempty l] {wave : AddChar (ZMod 97) ℂ}
    (wave_ne : wave ≠ 1) {shift : ZMod 97} (forward : 0 < (wave shift).re) {decay : ℝ}
    (decay_pos : 0 < decay) (decay_lt : 6 * decay * (√97 * (wave shift).re) ^ (1 / 3 : ℝ) <
      √living.card * (97 * (wave shift).re ^ 2)) :
    ∃ largest > 0, ∀ rate, 0 < rate → rate < largest → ∀ tolerance > 0,
      ∃ starts : Set (AllWeights k l), IsOpen starts ∧ 0 < MeasureTheory.volume starts ∧
        ∀ start ∈ starts,
        (∀ question, question.1.2 ∈ living →
          PicksFirst start question (answer question + shift)) ∧
        ∃ limit, Tendsto (fun step => (gradientStep (jointLoss decay) rate)^[step] start) atTop
            (𝓝 limit) ∧
          IsLocalMin (jointLoss decay) limit ∧
          446976 ≤ jointLoss decay limit ∧ jointLoss decay limit < 451632 ∧
          (∀ question, question.1.2 ∈ living → PicksFirst limit question (answer question)) ∧
          (∀ question, (∀ candidate, ‖jointScores limit question candidate‖ < 1 / 97) ∧
            ∃ candidate ≠ answer question, (jointScores limit question (answer question)).re -
              (jointScores limit question candidate).re < 2.2 / 10 ^ 5) ∧
          (∀ question, question.1.2 ∉ living → ∀ candidate,
            ‖jointScores limit question candidate‖ < tolerance) ∧
          IsOneWaveTable tolerance living wave limit := by
  have : Nonempty living := nonempty.to_subtype
  obtain ⟨place⟩ : Nonempty (living ↪ k) :=
    Function.Embedding.nonempty_of_card_le (by rwa [Fintype.card_coe])
  obtain ⟨unit⟩ := ‹Nonempty l›
  obtain ⟨first, second, size, size_pos, phase, low⟩ :=
    exists_shifted_start nonempty place unit forward decay_lt
  set begin := tableNetwork wave place unit first second with hbegin
  have analytic := analyticOnNhd_jointLoss (k := k) (l := l) decay
  obtain ⟨largest, largest_pos, runs⟩ := exists_open_starts_tendsto_near analytic (start := begin)
    (isCompact_jointLoss_le decay_pos _) (family := tableFamily wave place unit)
    (tableFamily wave place unit).isClosed_of_finiteDimensional
    ((mem_tableFamily wave place unit).mpr ⟨first, second, rfl⟩)
    (fun rate point inside => gradientStep_mem_tableFamily wave_ne decay rate inside)
    fun point inside critical below => by
      obtain ⟨first, second, rfl⟩ := (mem_tableFamily wave place unit).mp inside
      filter_upwards [eventually_le_of_critical wave_ne decay_pos critical
        (below.trans_lt low)] with weights h
      linarith [mul_nonneg (div_pos decay_pos four_pos).le (restSquares_nonneg place unit weights)]
  refine ⟨largest, largest_pos, fun rate rate_pos rate_lt tolerance tolerance_pos => ?_⟩
  obtain ⟨middle, inside, critical, below, -, near⟩ := runs rate rate_pos rate_lt
  obtain ⟨last, lastSecond, rfl⟩ := (mem_tableFamily wave place unit).mp inside
  have middle_low := below.trans_lt low
  obtain ⟨radius, radius_pos, first_norm, second_norm, product, shallow, -, -⟩ :=
    scales_of_critical decay_pos critical middle_low
  have height_pos : 0 < √living.card * radius :=
    mul_pos (Real.sqrt_pos.mpr (Nat.cast_pos.mpr nonempty.card_pos)) radius_pos
  have depth_pos : 0 < (radius * (√living.card * radius)) ^ 3 := by positivity
  have right := eventually_answers_table (place := place) (unit := unit) wave_ne depth_pos
    (shift := 0) (first := last) (second := lastSecond)
    (by rw [product, AddChar.map_zero_eq_one, mul_one])
  have lines := eventually_lines (wave := wave) (place := place) (unit := unit) last lastSecond
    (norm_pos_iff.mp ((first_norm 0).symm ▸ radius_pos))
    (norm_pos_iff.mp ((first_norm 1).symm ▸ radius_pos))
    (norm_pos_iff.mp ((second_norm 1).symm ▸ height_pos))
    (norm_pos_iff.mp ((second_norm 2).symm ▸ height_pos)) tolerance_pos
  have faint := eventually_faint_table (place := place) (unit := unit) (first := last)
    (second := lastSecond) wave_ne depth_pos.le shallow product
  have silent := eventually_silent_table (wave := wave) (place := place) (unit := unit) last
    lastSecond tolerance_pos
  obtain ⟨reach, reach_pos, all⟩ := Metric.eventually_nhds_iff_ball.mp
    (((right.and faint).and silent).and
      (lines.and (eventually_le_of_critical wave_ne decay_pos critical middle_low)))
  obtain ⟨starts, starts_open, begin_mem, ends⟩ := near reach reach_pos
  obtain ⟨mistaken, mistaken_wrong, mistaken_open, begin_mistaken⟩ :=
    _root_.eventually_nhds_iff.mp
      (eventually_answers_table (place := place) (unit := unit) wave_ne size_pos phase)
  refine ⟨starts ∩ mistaken, starts_open.inter mistaken_open,
    (starts_open.inter mistaken_open).measure_pos MeasureTheory.volume
      ⟨begin, begin_mem, begin_mistaken⟩,
    fun start member => ⟨mistaken_wrong start member.2, ?_⟩⟩
  obtain ⟨limit, close, value, minimum, tends⟩ := ends start member.1
  obtain ⟨⟨⟨limit_right, faint⟩, silent⟩, limit_lines, room⟩ := all limit close
  obtain ⟨firstIdle, secondIdle⟩ := idle_of_room decay_pos value room
  have table : IsOneWaveTable tolerance living wave limit :=
    ⟨place, unit, firstIdle, secondIdle, limit_lines⟩
  exact ⟨limit, tends, minimum, table.le_jointLoss decay_pos.le, by rw [value]; linarith,
    fun question listed => by simpa using limit_right question listed, faint, silent, table⟩

/-- One denominator, one unit in each layer, weight decay `1`, and the first wave in its phase. -/
example := joint_descent_ends_in_a_table (k := Fin 1) (l := Fin 1) (living := {1})
  (singleton_nonempty _) (by simp) stdAddChar_ne (shift := 0) (by simp) (decay := 1) one_pos
  (by simpa using decay_one_lt (singleton_nonempty 1))

/-- Without weight decay the bound `446976` is reached: by the first wave with a table of all `96`
denominators whose scales have the product `√97`. -/
example : jointLoss 0 (tableNetwork ZMod.stdAddChar
    (Function.Embedding.refl (univ : Finset (ZMod 97)ˣ)) () ![((√97 : ℝ) : ℂ), 1, 1] fun _ => 1) =
      446976 := by
  have card : (univ : Finset (ZMod 97)ˣ).card = 96 := by rw [card_univ, card_nonzero]
  have square : √(97 : ℝ) * √97 = 97 := Real.mul_self_sqrt (by norm_num)
  rw [jointLoss_tableNetwork, card]
  simp only [strength, Matrix.cons_val, one_mul, mul_one, Complex.norm_real, Real.norm_eq_abs,
    Complex.ofReal_re, sq, square]
  norm_num

/-- One denominator, one unit in each layer: the table with all scales `1`. -/
example : 446976 ≤ jointLoss 1 (tableNetwork ZMod.stdAddChar
    (Function.Embedding.refl ({1} : Finset (ZMod 97)ˣ)) () (fun _ => 1) fun _ => 1) :=
  IsOneWaveTable.le_jointLoss (tolerance := 1) (living := {1}) (wave := ZMod.stdAddChar)
    ⟨Function.Embedding.refl _, (), fun _ outside => first_table_eq_zero _ _ _ _ _ outside,
      fun _ outside => second_table_eq_zero _ _ _ _ _ outside,
      (eventually_lines _ _ one_ne_zero one_ne_zero one_ne_zero one_ne_zero one_pos).self_of_nhds⟩
    zero_le_one

end Transformer.TwoBases.SelfFound
