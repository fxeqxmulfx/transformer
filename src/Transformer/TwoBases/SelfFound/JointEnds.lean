module

public import Transformer.Landscape.SaddleAvoidance.OpenStarts
public import Transformer.TwoBases.SelfFound.JointOneWave
public import Transformer.TwoBases.SelfFound.JointInvariant
public import Transformer.TwoBases.SelfFound.JointScales

/-!
# Where both layers end when nothing tells them to divide first

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`.

* `joint_descent_learns_a_table`: for an open set of starts of positive volume gradient descent on
  all weights of both layers goes from answers that are all off by `shift` to right answers, on all
  questions whose denominator is in a chosen set, and ends in a local minimum of the loss with one
  additive wave and a table of these denominators.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter Topology MeasureTheory
open scoped ComplexConjugate
open Transformer.Landscape.SaddleAvoidance
open Transformer.Grokking.FlatSpectrum.DivisionSum

variable {k l : Type*} [Fintype k] [Fintype l]

/-- A network with one wave and a table whose answers are off by `shift`, with a loss below that of
the network without weights. -/
lemma exists_shifted_start {living : Finset (ZMod 97)ˣ} (nonempty : living.Nonempty)
    (place : living ↪ k) (unit : l) {wave : AddChar (ZMod 97) ℂ}
    {shift : ZMod 97} (forward : 0 < (wave shift).re) {decay : ℝ}
    (decay_lt : 6 * decay * (√97 * (wave shift).re) ^ (1 / 3 : ℝ) <
      √living.card * (97 * (wave shift).re ^ 2)) :
    ∃ first second : Fin 3 → ℂ, ∃ size : ℝ, 0 < size ∧
      strength first second = (size : ℂ) * wave shift ∧
      jointLoss decay (tableNetwork wave place unit first second) < 903264 / 2 := by
  have card_pos : (0 : ℝ) < living.card := Nat.cast_pos.mpr nonempty.card_pos
  set root : ℝ := √living.card with hroot
  have root_pos : 0 < root := Real.sqrt_pos.mpr card_pos
  have root_sq : root ^ 2 = living.card := Real.sq_sqrt card_pos.le
  set size : ℝ := √97 * (wave shift).re with hsize
  have size_pos : 0 < size := by positivity
  set level : ℝ := size ^ (1 / 3 : ℝ) with hlevel
  have level_pos : 0 < level := Real.rpow_pos_of_pos size_pos _
  have level_cube : level ^ 3 = size := by
    rw [hlevel, ← Real.rpow_natCast, ← Real.rpow_mul size_pos.le]
    norm_num
  set radius : ℝ := √(level / root) with hradius
  have radius_sq : radius ^ 2 = level / root := Real.sq_sqrt (by positivity)
  have six : radius ^ 3 * (root * radius) ^ 3 = size := by
    calc _ = (radius ^ 2) ^ 3 * root ^ 3 := by ring
      _ = level ^ 3 := by rw [radius_sq]; field_simp
      _ = size := level_cube
  have product : strength ![(radius : ℂ) * wave shift, radius, radius]
      (fun _ => ((root * radius : ℝ) : ℂ)) = (size : ℂ) * wave shift := by
    rw [← six, strength]
    simp only [Matrix.cons_val]
    push_cast
    ring
  refine ⟨_, _, size, size_pos, product, ?_⟩
  rw [jointLoss_tableNetwork place unit, product, Complex.re_ofReal_mul, norm_mul,
    AddChar.norm_apply, mul_one, Complex.norm_real, Real.norm_eq_abs, sq_abs]
  simp only [Matrix.cons_val, norm_mul, AddChar.norm_apply, mul_one, Complex.norm_real,
    Real.norm_eq_abs, mul_pow, sq_abs]
  have gain : √97 * (size * (wave shift).re) = size ^ 2 := by rw [hsize]; ring
  have square : size ^ 2 = 97 * (wave shift).re ^ 2 := by
    rw [hsize, mul_pow, Real.sq_sqrt (by norm_num)]
  have weights : living.card * (radius ^ 2 + radius ^ 2 + radius ^ 2) +
      (root ^ 2 * radius ^ 2 + root ^ 2 * radius ^ 2 + root ^ 2 * radius ^ 2) =
        6 * (root * level) := by
    rw [← root_sq, radius_sq]
    field_simp
    ring
  rw [weights, gain, ← root_sq]
  have less := mul_lt_mul_of_pos_left decay_lt root_pos
  rw [← square] at less
  nlinarith

/-- **From answers that are all wrong to a table that answers right.** Take any nonempty set
`living` of denominators, any widths with room for it (`living.card` units in the first layer and
one in the second), an additive wave that is not constant, and a `shift` at which its real part is
positive. Let the weight decay be small, by the explicit bound `decay_lt`. Then for every small
rate, constant through the whole run, there is an open set of starts of positive volume from which
gradient descent on all weights of both layers at once does this:

* at the start the network answers `a / b + c + shift` to every question with `b` in `living`, so
  for `shift ≠ 0` all these answers are wrong;
* the run converges to a local minimum of the loss, below the loss of the network without weights;
* there it answers all these questions right, and to questions with other denominators it gives all
  candidates scores below `tolerance`;
* there it is one additive wave with a table of the denominators (`IsOneWaveTable`): each unit of
  the first layer answers to one denominator and has no Dirichlet character.

**What it does not say.** The starts lie near networks that have the wave and the table already,
with a wrong phase; nothing is said about how likely they are for a usual initialization, or that a
wave is found from nothing. The bound on the rate and the size of the set are not computed, and the
set may depend on the rate and on `tolerance`. All questions are in the training data. -/
theorem joint_descent_learns_a_table {living : Finset (ZMod 97)ˣ} (nonempty : living.Nonempty)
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
          jointLoss decay limit < jointLoss decay (0 : AllWeights k l) ∧
          (∀ question, question.1.2 ∈ living → PicksFirst limit question (answer question)) ∧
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
  obtain ⟨radius, radius_pos, first_norm, second_norm, product, -, -, -⟩ :=
    scales_of_critical decay_pos critical middle_low
  have height_pos : 0 < √living.card * radius :=
    mul_pos (Real.sqrt_pos.mpr (Nat.cast_pos.mpr nonempty.card_pos)) radius_pos
  have right : ∀ᶠ weights in 𝓝 (tableNetwork wave place unit last lastSecond),
      ∀ question : Question, question.1.2 ∈ living →
        PicksFirst weights question (answer question) := by
    refine eventually_all.mpr fun question => ?_
    by_cases listed : question.1.2 ∈ living
    · have picks := picksFirst_table (place := place) (unit := unit) wave_ne
        (size := (radius * (√living.card * radius)) ^ 3) (by positivity) (shift := 0)
        (first := last) (second := lastSecond)
        (by rw [product, AddChar.map_zero_eq_one, mul_one]) listed
      rw [add_zero] at picks
      exact (eventually_picksFirst picks).mono fun _ h _ => h
    · exact Eventually.of_forall fun _ h => absurd h listed
  have silent : ∀ᶠ weights in 𝓝 (tableNetwork wave place unit last lastSecond),
      ∀ question : Question, question.1.2 ∉ living → ∀ candidate,
        ‖jointScores weights question candidate‖ < tolerance := by
    refine eventually_all.mpr fun question => ?_
    by_cases listed : question.1.2 ∈ living
    · exact Eventually.of_forall fun _ h => absurd listed h
    · refine (eventually_all.mpr fun candidate => ?_).mono fun _ h _ => h
      refine ((contDiff_jointScores question candidate).continuous.tendsto _).norm
        |>.eventually_lt_const ?_
      rw [jointScores_table_of_notMem _ _ listed, norm_zero]
      exact tolerance_pos
  have lines := eventually_lines (wave := wave) (place := place) (unit := unit) last lastSecond
    (norm_pos_iff.mp ((first_norm 0).symm ▸ radius_pos))
    (norm_pos_iff.mp ((first_norm 1).symm ▸ radius_pos))
    (norm_pos_iff.mp ((second_norm 1).symm ▸ height_pos))
    (norm_pos_iff.mp ((second_norm 2).symm ▸ height_pos)) tolerance_pos
  have room := eventually_le_of_critical wave_ne decay_pos critical middle_low
  obtain ⟨reach, reach_pos, all⟩ := Metric.eventually_nhds_iff_ball.mp
    (((right.and silent).and lines).and room)
  obtain ⟨starts, starts_open, begin_mem, ends⟩ := near reach reach_pos
  have wrong : ∀ᶠ weights in 𝓝 begin, ∀ question : Question, question.1.2 ∈ living →
      PicksFirst weights question (answer question + shift) := by
    refine eventually_all.mpr fun question => ?_
    by_cases listed : question.1.2 ∈ living
    · exact (eventually_picksFirst (picksFirst_table wave_ne size_pos phase listed)).mono
        fun _ h _ => h
    · exact Eventually.of_forall fun _ h => absurd h listed
  obtain ⟨mistaken, mistaken_wrong, mistaken_open, begin_mistaken⟩ :=
    _root_.eventually_nhds_iff.mp wrong
  refine ⟨starts ∩ mistaken, starts_open.inter mistaken_open,
    (starts_open.inter mistaken_open).measure_pos MeasureTheory.volume
      ⟨begin, begin_mem, begin_mistaken⟩,
    fun start member => ⟨mistaken_wrong start member.2, ?_⟩⟩
  obtain ⟨limit, close, value, minimum, tends⟩ := ends start member.1
  obtain ⟨⟨⟨limit_right, limit_silent⟩, limit_lines⟩, limit_room⟩ := all limit close
  have empty : restSquares place unit limit = 0 := by
    rw [value] at limit_room
    have nonneg := restSquares_nonneg place unit limit
    nlinarith
  refine ⟨limit, tends, minimum, by rw [value, jointLoss_zero]; exact middle_low, limit_right,
    limit_silent, place, unit, fun j outside index => ?_, fun u outside index => ?_, limit_lines⟩
  · have h := first_weight_le place unit limit outside index
    rwa [empty, Real.sqrt_zero, norm_le_zero_iff] at h
  · have h := second_weight_le place unit limit outside index
    rwa [empty, Real.sqrt_zero, norm_le_zero_iff] at h

/-- One denominator, one unit in each layer, weight decay `1`, the first wave with the right phase. -/
example := joint_descent_learns_a_table (k := Fin 1) (l := Fin 1) (living := {1})
  (singleton_nonempty _) (by simp) stdAddChar_ne (shift := 0) (by simp) (decay := 1) one_pos (by
    have high : √(97 : ℝ) < 10 := by rw [Real.sqrt_lt' (by norm_num)]; norm_num
    have power : √(97 : ℝ) ^ (1 / 3 : ℝ) ≤ √97 := by
      calc _ ≤ √(97 : ℝ) ^ (1 : ℝ) := Real.rpow_le_rpow_of_exponent_le
            (by rw [Real.one_le_sqrt]; norm_num) (by norm_num)
        _ = _ := Real.rpow_one _
    simp only [AddChar.map_zero_eq_one, Complex.one_re, mul_one, one_pow, card_singleton,
      Nat.cast_one, Real.sqrt_one, one_mul]
    linarith)

end Transformer.TwoBases.SelfFound
