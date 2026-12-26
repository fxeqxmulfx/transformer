module

public import Transformer.TwoBases.SelfFound.EndsLead
public import Transformer.TwoBases.SelfFound.EndsRuns

/-!
# With the characters runs end at every number of waves

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`, and the question what the loss of
a run says about its end (`EndsMain`).

* `joint_descent_ends_with_any_waves`: for every nonempty set of waves that are not constant there
  are runs that end with one unit for each of these waves and one unit for each of the `96`
  Dirichlet characters, with all answers right and a loss near `4656` for each wave that is not
  there.

`one_wave_ends_with_table_or_characters` (`JointCharacters`) is about one wave, and
`joint_descent_can_end_in_two_bases` (`JointTwoBases`) about all of them. This lies between them.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter Topology MeasureTheory
open Transformer.Landscape.SaddleAvoidance
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97

variable {k l : Type*} [Fintype k] [Fintype l]

/-- **Runs end at every number of waves.** Take any nonempty set `waves` of nonzero residues, for
the waves `x ↦ ψ (r * x)` with `r` in it, any widths of at least `96` and the number of these waves,
and any weight decay up to `60`. For every small constant rate and every `tolerance` there is an
open set of starts of positive volume from which gradient descent on all weights of both layers
converges to a local minimum of the loss, where the following holds.

* The loss is at least `4656` for each of the `97` waves that is not in `waves`, and at most
  `65 * decay` more for each that is.
* All `903264` questions are answered right.
* The first layer has one unit for each of the `96` Dirichlet characters, up to the share
  `tolerance`, and all other units of this layer have no weights. The second layer has weights in
  the units of `readers` only, as many as there are waves in `waves`.

So with all answers right and the characters in place a run can stop at any of these levels for
good.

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
          (∃ holder : MulChar (ZMod 97) ℂ ↪ k,
            (∀ character, ∃ scale ≠ 0, ∀ b : (ZMod 97)ˣ, ‖denominators limit (holder character) b -
              scale * character (b : ZMod 97)‖ < tolerance * ‖scale‖) ∧
            ∀ j ∉ Set.range holder, ∀ index, limit (.inl (j, index)) = 0) ∧
          ∃ readers : Finset l, readers.card = waves.card ∧
            ∀ u ∉ readers, ∀ index, limit (.inr (u, index)) = 0 := by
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
  obtain ⟨first, first_pos, second, second_pos, floor, ceiling, -, largest, largest_pos, runs⟩ :=
    runs_end_near_sharedNetwork place reader (sharedLines_characters waves) decay_pos root_pos
      root_eq (cost.trans_lt (by
        have := mul_le_mul_of_nonneg_right decay_le count_pos.le
        linarith))
  set bottom := sharedNetwork (k := k) (l := l) place reader
    (fun i b => ((√96 : ℝ) : ℂ)⁻¹ * characterOf i (b : ZMod 97))
    (fun i r => characterOf i (r : ZMod 97)) first second with hbottom
  refine ⟨jointLoss decay bottom, floor, ceiling.trans (by linarith), largest, largest_pos,
    fun rate rate_pos rate_lt tolerance tolerance_pos => ?_⟩
  have scale_ne : (first : ℂ) * ((√96 : ℝ) : ℂ)⁻¹ ≠ 0 := by
    refine mul_ne_zero (Complex.ofReal_ne_zero.mpr first_pos.ne')
      (inv_ne_zero (Complex.ofReal_ne_zero.mpr ?_))
    positivity
  obtain ⟨starts, starts_open, positive, ends⟩ := runs rate rate_pos rate_lt
    (fun weights => ∀ i, ∀ b : (ZMod 97)ˣ, ‖denominators weights (place i) b -
      (first : ℂ) * ((√96 : ℝ) : ℂ)⁻¹ * characterOf i (b : ZMod 97)‖ <
        tolerance * ‖(first : ℂ) * ((√96 : ℝ) : ℂ)⁻¹‖)
    (eventually_all.mpr fun i => eventually_all.mpr fun b => by
      have line : Continuous fun weights : AllWeights k l => denominators weights (place i) b :=
        continuous_weight (.inl (place i, .inr (.inl b)))
      refine ((line.fun_sub (continuous_const (y := (first : ℂ) * ((√96 : ℝ) : ℂ)⁻¹ *
        characterOf i (b : ZMod 97)))).norm.tendsto _).eventually_lt_const ?_
      rw [denominators_shared, mul_assoc, sub_self, norm_zero]
      exact mul_pos tolerance_pos (norm_pos_iff.mpr scale_ne))
  refine ⟨starts, starts_open, positive, fun start member => ?_⟩
  obtain ⟨limit, right, firstIdle, secondIdle, lines⟩ := ends start member
  refine ⟨limit, right, ⟨characterOf.symm.toEmbedding.trans place, fun character => ?_,
    fun j outside => firstIdle j fun ⟨i, same⟩ => outside ⟨characterOf i, by simpa using same⟩⟩,
    univ.map reader, by rw [card_map, card_univ, Fintype.card_coe],
    fun u outside => secondIdle u ((not_congr (mem_map_univ_iff reader u)).mp outside)⟩
  refine ⟨_, scale_ne, fun b => ?_⟩
  have h := lines (characterOf.symm character) b
  rwa [Equiv.apply_symm_apply] at h

/-- The two waves `ψ (x)` and `ψ (-x)`, widths `97` and `97` and weight decay `1`. -/
example := joint_descent_ends_with_any_waves (k := Fin 97) (l := Fin 97) (waves := {1, -1})
  (insert_nonempty _ _) (by simp) (card_le_two.trans (by simp)) one_pos (by norm_num)

end Transformer.TwoBases.SelfFound
