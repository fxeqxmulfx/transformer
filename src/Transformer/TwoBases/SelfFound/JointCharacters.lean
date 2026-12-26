module

public import Transformer.TwoBases.SelfFound.JointBasis
public import Transformer.TwoBases.SelfFound.JointCharacterBasis
public import Transformer.TwoBases.SelfFound.JointEnds

/-!
# With one wave the runs end with a table or with the characters alike

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`.

* `one_wave_ends_with_table_or_characters`: for the same weight decay and the same rate one open set
  of starts ends in local minima with a table of the denominators, and another in local minima with
  one character in each unit. Both answer every question right and have exactly the same loss.

So with one wave right answers do not need the characters, and nothing in the loss speaks against
them. What asks for them is a second wave whose ratio to the first generates the nonzero residues
(`character_of_two_waves` in `JointTwoWaves`), an exact fit with the least number of units
(`two_bases_forced`), or the least weight decay (`two_bases_of_least_decay`,
`two_bases_of_small_decay`). Without such a ratio even `48` waves leave each unit a mixture of two
characters (`EndsMain`).
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter Topology MeasureTheory
open Transformer.Landscape.SaddleAvoidance
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97

variable {k l : Type*} [Fintype k] [Fintype l]

/-- The run from `start` converges to `limit`, a local minimum of the loss with the loss `value` at
which every question is answered right. -/
def EndsRight (decay rate value : ℝ) (start limit : AllWeights k l) : Prop :=
  Tendsto (fun step => (gradientStep (jointLoss decay) rate)^[step] start) atTop (𝓝 limit) ∧
    IsLocalMin (jointLoss decay) limit ∧ jointLoss decay limit = value ∧
    ∀ question, PicksFirst limit question (answer question)

/-- **With one wave a table and the characters end alike.** At any widths of at least `96` and `1`,
for an additive wave that is not constant and a weight decay below an explicit bound, there is one
`value` of the loss, and for every small rate and every `tolerance` there are two open sets of
starts of positive volume. All runs from both converge to local minima of the loss of this very
`value`, at which all `903264` answers are right.

* From the starts in `tables` the first layer ends as a table: each unit that has weights answers to
  one denominator (`IsOneWaveTable`).
* From the starts in `others` it ends with one unit for each of the `96` Dirichlet characters, up to
  the share `tolerance`, and all other units of this layer have no weights.

**What it does not say.** Both sets of starts are near the ends. Which of them, if any, a usual
random start goes to is not said. -/
theorem one_wave_ends_with_table_or_characters (width : 96 ≤ Fintype.card k) [Nonempty l]
    {wave : AddChar (ZMod 97) ℂ} (wave_ne : wave ≠ 1) {decay : ℝ} (decay_pos : 0 < decay)
    (decay_lt : 6 * decay * √97 ^ (1 / 3 : ℝ) < √96 * 97) :
    ∃ value, 446976 ≤ value ∧ value < 451632 ∧
      ∃ largest > 0, ∀ rate, 0 < rate → rate < largest → ∀ tolerance > 0,
      ∃ tables others : Set (AllWeights k l),
        (IsOpen tables ∧ 0 < MeasureTheory.volume tables ∧ ∀ start ∈ tables, ∃ limit,
          EndsRight decay rate value start limit ∧ IsOneWaveTable tolerance univ wave limit) ∧
        (IsOpen others ∧ 0 < MeasureTheory.volume others ∧ ∀ start ∈ others, ∃ limit,
          EndsRight decay rate value start limit ∧ ∃ holder : MulChar (ZMod 97) ℂ ↪ k,
            (∀ character, ∃ scale ≠ 0, ∀ b : (ZMod 97)ˣ, ‖denominators limit (holder character) b -
              scale * character (b : ZMod 97)‖ < tolerance * ‖scale‖) ∧
            ∀ j ∉ Set.range holder, ∀ index, limit (.inl (j, index)) = 0) := by
  obtain ⟨living, full, card, whole⟩ : ∃ living : Finset (ZMod 97)ˣ, (∀ b, b ∈ living) ∧
      living.card = 96 ∧ living = univ := ⟨univ, by simp, by rw [card_univ, card_nonzero], rfl⟩
  have nonempty : living.Nonempty := ⟨1, full 1⟩
  have : Nonempty living := nonempty.to_subtype
  obtain ⟨place⟩ : Nonempty (living ↪ k) :=
    Function.Embedding.nonempty_of_card_le (by rwa [Fintype.card_coe, card])
  obtain ⟨unit⟩ := ‹Nonempty l›
  obtain ⟨first, second, critical, low⟩ := exists_table_at_rest nonempty place unit wave_ne
    decay_pos (by rw [card]; exact_mod_cast decay_lt)
  obtain ⟨character, orthonormal⟩ := exists_basis_of_characters full
  set table := tableNetwork wave place unit first second with htable
  set basis := basisNetwork wave place unit
    (fun i b => ((√96 : ℝ) : ℂ)⁻¹ * character i (b : ZMod 97)) first second with hbasis
  obtain ⟨radius, radius_pos, first_norm, second_norm, product, -, -, -⟩ :=
    scales_of_critical decay_pos critical low
  have height_pos : 0 < √living.card * radius := by rw [card]; positivity
  have first_ne (i) : first i ≠ 0 := norm_pos_iff.mp ((first_norm i).symm ▸ radius_pos)
  have second_ne (i) : second i ≠ 0 := norm_pos_iff.mp ((second_norm i).symm ▸ height_pos)
  have right_table (question : Question) : PicksFirst table question (answer question) := by
    have h := picksFirst_table (place := place) (unit := unit) (first := first) (second := second)
      wave_ne (size := (radius * (√living.card * radius)) ^ 3) (by positivity) (shift := 0)
      (by rw [product, AddChar.map_zero_eq_one, mul_one]) (full question.1.2)
    rwa [add_zero] at h
  have right_basis (question : Question) : PicksFirst basis question (answer question) :=
    fun candidate differs => by
      rw [hbasis, jointScores_basisNetwork wave place unit first second full orthonormal,
        jointScores_basisNetwork wave place unit first second full orthonormal]
      exact right_table question candidate differs
  have equal : jointLoss decay basis = jointLoss decay table :=
    jointLoss_basisNetwork place unit first second full orthonormal wave_ne decay
  have floor : 446976 ≤ jointLoss decay table := by
    have h := le_jointLoss_of_few_second (used := {unit}) decay_pos.le (weights := table)
      fun u outside index => second_table_eq_zero wave place unit first second
        (fun same => outside (mem_singleton.mpr same)) index
    rw [card_singleton] at h
    norm_num at h
    exact h
  obtain ⟨largest, largest_pos, keep⟩ := exists_tendsto_near_isLocalMin
    (analyticOnNhd_jointLoss (k := k) (l := l) decay) (Set.toFinite {table, basis}).isCompact
  refine ⟨jointLoss decay table, floor, by linarith, largest, largest_pos,
    fun rate rate_pos rate_lt tolerance tolerance_pos => ?_⟩
  have ends {bottom : AllWeights k l} (listed : bottom ∈ ({table, basis} : Set (AllWeights k l)))
      (value : jointLoss decay bottom = jointLoss decay table)
      (right : ∀ question, PicksFirst bottom question (answer question))
      (room : ∀ᶠ weights in 𝓝 bottom, jointLoss decay bottom +
        decay / 4 * restSquares place unit weights ≤ jointLoss decay weights)
      {good : AllWeights k l → Prop} (near : ∀ᶠ weights in 𝓝 bottom, good weights) :
      ∃ starts : Set (AllWeights k l), IsOpen starts ∧ 0 < MeasureTheory.volume starts ∧
        ∀ start ∈ starts, ∃ limit, EndsRight decay rate (jointLoss decay table) start limit ∧
          ((∀ j ∉ Set.range place, ∀ index, limit (.inl (j, index)) = 0) ∧
            ∀ u ≠ unit, ∀ index, limit (.inr (u, index)) = 0) ∧ good limit := by
    have least : IsLocalMin (jointLoss decay) bottom := room.mono fun weights h => by
      linarith [mul_nonneg (div_pos decay_pos four_pos).le (restSquares_nonneg place unit weights)]
    obtain ⟨reach, reach_pos, all⟩ := Metric.eventually_nhds_iff_ball.mp
      (((eventually_all.mpr fun question => eventually_picksFirst (right question)).and room).and
        near)
    obtain ⟨starts, inside, starts_open, member⟩ := _root_.eventually_nhds_iff.mp
      (keep rate rate_pos rate_lt bottom listed least reach reach_pos)
    refine ⟨starts, starts_open, starts_open.measure_pos MeasureTheory.volume ⟨_, member⟩,
      fun start here => ?_⟩
    obtain ⟨limit, close, same, minimum, tends⟩ := inside start here
    obtain ⟨⟨answers, spare⟩, kept⟩ := all limit close
    exact ⟨limit, ⟨tends, minimum, same.trans value, answers⟩, idle_of_room decay_pos same spare,
      kept⟩
  obtain ⟨tables, tables_open, tables_pos, tables_end⟩ := ends (by simp) rfl right_table
    (eventually_le_of_critical wave_ne decay_pos critical low)
    (eventually_lines first second (first_ne 0) (first_ne 1) (second_ne 1) (second_ne 2)
      tolerance_pos)
  have root_ne : first 1 * ((√96 : ℝ) : ℂ)⁻¹ ≠ 0 := by
    refine mul_ne_zero (first_ne 1) (inv_ne_zero (Complex.ofReal_ne_zero.mpr ?_))
    positivity
  obtain ⟨others, others_open, others_pos, others_end⟩ := ends (bottom := basis) (by simp) equal
    right_basis (eventually_jointLoss_basis_le place unit first second full orthonormal wave_ne
      decay_pos critical low) (good := fun weights => ∀ i, ∀ b : (ZMod 97)ˣ,
        ‖denominators weights (place i) b - first 1 * ((√96 : ℝ) : ℂ)⁻¹ *
          character i (b : ZMod 97)‖ < tolerance * ‖first 1 * ((√96 : ℝ) : ℂ)⁻¹‖)
    (eventually_all.mpr fun i => eventually_all.mpr fun b => by
      have line : Continuous fun weights : AllWeights k l => denominators weights (place i) b :=
        continuous_weight (.inl (place i, .inr (.inl b)))
      refine ((line.fun_sub (continuous_const (y := first 1 * ((√96 : ℝ) : ℂ)⁻¹ *
        character i (b : ZMod 97)))).norm.tendsto _).eventually_lt_const ?_
      rw [hbasis, denominators_basis, mul_assoc, sub_self, norm_zero]
      exact mul_pos tolerance_pos (norm_pos_iff.mpr root_ne))
  refine ⟨tables, others, ⟨tables_open, tables_pos, fun start here => ?_⟩,
    others_open, others_pos, fun start here => ?_⟩
  · obtain ⟨limit, right, ⟨firstIdle, secondIdle⟩, lines⟩ := tables_end start here
    exact ⟨limit, right, by rw [← whole]; exact ⟨place, unit, firstIdle, secondIdle, lines⟩⟩
  · obtain ⟨limit, right, ⟨firstIdle, -⟩, lines⟩ := others_end start here
    refine ⟨limit, right, character.symm.toEmbedding.trans place, fun held => ?_, fun j outside =>
      firstIdle j fun ⟨i, same⟩ => outside ⟨character i, by simpa using same⟩⟩
    refine ⟨_, root_ne, fun b => ?_⟩
    have h := lines (character.symm held) b
    rwa [Equiv.apply_symm_apply] at h

/-- Widths `97` and `97` and weight decay `1`. -/
example := one_wave_ends_with_table_or_characters (k := Fin 97) (l := Fin 97) (by simp)
  stdAddChar_ne (decay := 1) one_pos (by
    have root : 9 < √(96 : ℝ) := by rw [Real.lt_sqrt (by norm_num)]; norm_num
    have h := decay_one_lt (singleton_nonempty (1 : (ZMod 97)ˣ))
    rw [card_singleton, Nat.cast_one, Real.sqrt_one] at h
    linarith)

/-- One unit in the second layer, `96` units in the first and weight decay `1`: with the characters
the network has the scores of the table, its loss, and is a local minimum. -/
example : ∃ (living : Finset (ZMod 97)ˣ) (character : living ≃ MulChar (ZMod 97) ℂ)
    (first second : Fin 3 → ℂ),
    let table := tableNetwork ZMod.stdAddChar
      (Function.Embedding.refl living) () first second
    let basis := basisNetwork ZMod.stdAddChar (Function.Embedding.refl _) ()
      (fun i b => ((√96 : ℝ) : ℂ)⁻¹ * character i (b : ZMod 97)) first second
    (∀ question candidate, jointScores basis question candidate =
      jointScores table question candidate) ∧
    jointLoss 1 basis = jointLoss 1 table ∧ IsLocalMin (jointLoss 1) basis := by
  obtain ⟨living, full⟩ : ∃ living : Finset (ZMod 97)ˣ, ∀ b, b ∈ living := ⟨univ, by simp⟩
  have nonempty : living.Nonempty := ⟨1, full 1⟩
  have : Nonempty living := nonempty.to_subtype
  obtain ⟨first, second, critical, low⟩ := exists_table_at_rest nonempty
    (Function.Embedding.refl _) () stdAddChar_ne one_pos (decay_one_lt nonempty)
  obtain ⟨character, orthonormal⟩ := exists_basis_of_characters full
  refine ⟨living, character, first, second,
    jointScores_basisNetwork _ _ _ _ _ full orthonormal,
    jointLoss_basisNetwork _ _ _ _ full orthonormal stdAddChar_ne 1,
    (eventually_jointLoss_basis_le _ _ _ _ full orthonormal stdAddChar_ne one_pos critical low).mono
      fun weights h => ?_⟩
  linarith [restSquares_nonneg (Function.Embedding.refl _) () weights]

end Transformer.TwoBases.SelfFound
