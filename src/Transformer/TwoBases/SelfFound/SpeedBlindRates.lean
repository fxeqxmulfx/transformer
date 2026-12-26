module

public import Transformer.TwoBases.SelfFound.SpeedBlindSecond

/-!
# A rate that fits a unit fits one with a smaller first function

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, here how many steps are needed, for the training of `Main` from `scaledBlindStart`.

* `exists_room`: let a rate fit three squared sizes. Then it also fits two others with a first size
  of `0`, or as small as one likes. The proof takes the least of the three sizes away from all
  three: the sum falls and the differences stay.
* `ratesFit_blindStart`: `blindStart` itself, written with whole numbers, is fitted by all rates
  `1 / (number + 1)` with `number ≥ 100000000`.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter Topology
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

variable {number : (Fin 97 → ℕ) × (Fin 97 → ℕ)} {gain limit : ℝ} {sizes : ℝ × ℝ × ℝ}

/-- The condition `FitsRate` with room to spare, for the three squared sizes and the rate
`1 / limit`. -/
def HasRoom (gain limit : ℝ) (sizes : ℝ × ℝ × ℝ) : Prop :=
  64 * gain * (sizes.1 + sizes.2.1 + sizes.2.2 + 5) ^ 2 < limit ∧
    gain * (sizes.1 + sizes.2.1 + sizes.2.2 + 5) ^ 3 < limit * |sizes.1 - sizes.2.1| ∧
      gain * (sizes.1 + sizes.2.1 + sizes.2.2 + 5) ^ 3 < limit * |sizes.1 - sizes.2.2| ∧
        gain * (sizes.1 + sizes.2.1 + sizes.2.2 + 5) ^ 3 < limit * |sizes.2.1 - sizes.2.2|

lemma HasRoom.eventually (room : HasRoom gain limit sizes) :
    ∀ᶠ near in 𝓝 sizes, HasRoom gain limit near := by
  have less {left right : ℝ × ℝ × ℝ → ℝ} (left_continuous : Continuous left)
      (right_continuous : Continuous right) (now : left sizes < right sizes) :
      ∀ᶠ near in 𝓝 sizes, left near < right near :=
    left_continuous.continuousAt.eventually_lt right_continuous.continuousAt now
  exact (less (by fun_prop) (by fun_prop) room.1).and ((less (by fun_prop) (by fun_prop)
    room.2.1).and ((less (by fun_prop) (by fun_prop) room.2.2.1).and
      (less (by fun_prop) (by fun_prop) room.2.2.2)))

section Unit

variable {A B C : Type*} [Fintype A] [Fintype B] [Fintype C] {one : ℕ} {start : ProductUnit A B C}

/-- The three squared sizes of a unit as a triple. -/
noncomputable def sizesOf (start : ProductUnit A B C) : ℝ × ℝ × ℝ :=
  (roleSize start 0, roleSize start 1, roleSize start 2)

lemma HasRoom.fits (room : HasRoom gain (one + 1) (sizesOf start)) : FitsRate gain 5 one start := by
  obtain ⟨small, first, second, third⟩ := room
  have total : totalSize start = roleSize start 0 + roleSize start 1 + roleSize start 2 := by
    rw [totalSize, Fin.sum_univ_three]
  refine ⟨by rw [total]; exact small.le, fun role other differ => ?_⟩
  rw [total]
  fin_cases role <;> fin_cases other <;> first
    | exact absurd rfl differ
    | assumption
    | (rw [abs_sub_comm]; assumption)

lemma HasRoom.eventually_fits (room : HasRoom gain (one + 1) (sizesOf start)) :
    ∀ᶠ near in 𝓝 start, FitsRate gain 5 one near :=
  (((continuous_roleSize 0).prodMk ((continuous_roleSize 1).prodMk (continuous_roleSize 2))).tendsto
    start).eventually room.eventually |>.mono fun _ h => h.fits

end Unit

/-- **The least squared size can be taken away from all three.** -/
lemma exists_room (gain_pos : 0 < gain) {least second third : ℝ} (least_nonneg : 0 ≤ least)
    (second_ge : least ≤ second) (third_ge : least ≤ third)
    (small : 64 * gain * (least + second + third + 5) ^ 2 ≤ limit)
    (one : gain * (least + second + third + 5) ^ 3 < limit * |least - second|)
    (two : gain * (least + second + third + 5) ^ 3 < limit * |least - third|)
    (three : gain * (least + second + third + 5) ^ 3 < limit * |second - third|) :
    ∃ first middle last : ℝ, 0 < first ∧ 0 < middle ∧ 0 < last ∧ first * middle * last ≤ 1 ∧
      HasRoom gain limit (0, middle, last) ∧ HasRoom gain limit (first, middle, last) := by
  have second_nonneg := least_nonneg.trans second_ge
  have third_nonneg := least_nonneg.trans third_ge
  have cube : gain * ((second - least) + (third - least) + 5) ^ 3 ≤
      gain * (least + second + third + 5) ^ 3 := by gcongr <;> linarith
  have cube_pos : 0 < gain * (least + second + third + 5) ^ 3 := by positivity
  rw [abs_sub_comm, abs_of_nonneg (sub_nonneg.mpr second_ge)] at one
  rw [abs_sub_comm, abs_of_nonneg (sub_nonneg.mpr third_ge)] at two
  have limit_pos : 0 < limit :=
    pos_of_mul_pos_left (cube_pos.trans one) (sub_nonneg.mpr second_ge)
  have second_pos : 0 < second - least := pos_of_mul_pos_right (cube_pos.trans one) limit_pos.le
  have third_pos : 0 < third - least := pos_of_mul_pos_right (cube_pos.trans two) limit_pos.le
  have near : ∀ᶠ share in 𝓝 (1 : ℝ),
      gain * (share * (second - least) + share * (third - least) + 5) ^ 3 <
        limit * (share * (second - least)) ∧
      gain * (share * (second - least) + share * (third - least) + 5) ^ 3 <
        limit * (share * (third - least)) ∧
      gain * (share * (second - least) + share * (third - least) + 5) ^ 3 <
        limit * |share * (second - least) - share * (third - least)| := by
    have less {left right : ℝ → ℝ} (left_continuous : Continuous left)
        (right_continuous : Continuous right) (now : left 1 < right 1) :
        ∀ᶠ share in 𝓝 (1 : ℝ), left share < right share :=
      left_continuous.continuousAt.eventually_lt right_continuous.continuousAt now
    refine (less (by fun_prop) (by fun_prop) ?_).and ((less (by fun_prop) (by fun_prop) ?_).and
      (less (by fun_prop) (by fun_prop) ?_)) <;> simp only [one_mul]
    · exact cube.trans_lt one
    · exact cube.trans_lt two
    · rw [sub_sub_sub_cancel_right]
      exact cube.trans_lt three
  obtain ⟨share, ⟨first_room, second_room, third_room⟩, share_pos, share_lt⟩ :=
    ((near.filter_mono nhdsWithin_le_nhds).and (Ioo_mem_nhdsLT zero_lt_one)).exists
  set middle := share * (second - least)
  set last := share * (third - least)
  have middle_pos : 0 < middle := mul_pos share_pos second_pos
  have last_pos : 0 < last := mul_pos share_pos third_pos
  have middle_lt : middle < second - least := mul_lt_of_lt_one_left second_pos share_lt
  have last_lt : last < third - least := mul_lt_of_lt_one_left third_pos share_lt
  have room : HasRoom gain limit (0, middle, last) := by
    refine ⟨lt_of_lt_of_le ?_ small, ?_, ?_, ?_⟩ <;>
      simp only [zero_add, zero_sub, abs_neg, abs_of_pos middle_pos, abs_of_pos last_pos]
    · exact mul_lt_mul_of_pos_left (pow_lt_pow_left₀ (by linarith) (by positivity) two_ne_zero)
        (by positivity)
    · exact first_room
    · exact second_room
    · exact third_room
  have open_room : ∀ᶠ first in 𝓝 (0 : ℝ), HasRoom gain limit (first, middle, last) :=
    ((by fun_prop : Continuous fun first : ℝ => (first, middle, last)).tendsto 0).eventually
      room.eventually
  have light : ∀ᶠ first in 𝓝 (0 : ℝ), first * middle * last < 1 :=
    (by fun_prop : Continuous fun first : ℝ => first * middle * last).continuousAt
      |>.eventually_lt_const (by simp)
  obtain ⟨first, ⟨own, less⟩, first_pos⟩ :=
    (((open_room.and light).filter_mono nhdsWithin_le_nhds).and self_mem_nhdsWithin).exists
      (f := 𝓝[>] (0 : ℝ))
  exact ⟨first, middle, last, first_pos, middle_pos, last_pos, less.le, room, own⟩

/-- The three squared sizes of the units of `blindStart`. -/
lemma roleSize_blind : roleSize (blindFirst 0) = ![1, 2, 96] ∧
    (∀ j ≠ 0, roleSize (blindFirst j) = ![0, 2, 1]) ∧
      roleSize (blindSecond 0) = ![96, 1, 4] ∧
        ∀ unit ≠ 0, roleSize (blindSecond unit) = ![0, 1, 4] := by
  have one (place : ZMod 97) : size (Pi.single place 1 : ZMod 97 → ℂ) ^ 2 = 1 :=
    (size_single_sq place 1).trans (by simp)
  have two : size (Pi.single 1 2 : ZMod 97 → ℂ) ^ 2 = 4 :=
    (size_single_sq 1 2).trans (by norm_num)
  have none : size (0 : ZMod 97 → ℂ) ^ 2 = 0 := by
    rw [(size_eq_zero_iff _).mpr rfl, zero_pow two_ne_zero]
  refine ⟨?_, fun j j_ne => ?_, ?_, fun unit unit_ne => ?_⟩
  · simp only [roleSize, blindFirst, ite_true, one, size_oddPair, size_offZero]
  · simp only [roleSize, blindFirst, ite_eq_right j_ne, none, one, size_oddPair]
  · simp only [roleSize, blindSecond, ite_true, one, two, size_offZero]
  · simp only [roleSize, blindSecond, ite_eq_right unit_ne, none, one, two]


/-- **`blindStart` is fitted by all rates `1 / (number + 1)` with `number ≥ 100000000`.** -/
theorem ratesFit_blindStart (first_large : ∀ j, 100000000 ≤ number.1 j)
    (second_large : ∀ unit, 100000000 ≤ number.2 unit) : RatesFit number blindStart := by
  obtain ⟨one, two, three, four⟩ := roleSize_blind
  have fits {A B C : Type} [Fintype A] [Fintype B] [Fintype C] {start : ProductUnit A B C}
      {gain first second third : ℝ} {some : ℕ} (large : 100000000 ≤ some)
      (sizes : roleSize start = ![first, second, third])
      (room : ∀ limit > (100000000 : ℝ), HasRoom gain limit (first, second, third)) :
      FitsRate gain 5 some start := by
    refine HasRoom.fits ?_
    rw [sizesOf, sizes]
    have : (100000000 : ℝ) ≤ some := by exact_mod_cast large
    exact room _ (by linarith)
  constructor
  · intro j
    by_cases zero : j = 0
    · subst zero
      exact fits (first_large 0) one fun limit large => by
        refine ⟨?_, ?_, ?_, ?_⟩ <;> norm_num <;> linarith
    · exact fits (first_large j) (two j zero) fun limit large => by
        refine ⟨?_, ?_, ?_, ?_⟩ <;> norm_num <;> linarith
  · intro unit
    by_cases zero : unit = 0
    · subst zero
      exact fits (second_large 0) three fun limit large => by
        refine ⟨?_, ?_, ?_, ?_⟩ <;> norm_num <;> linarith
    · exact fits (second_large unit) (four unit zero) fun limit large => by
        refine ⟨?_, ?_, ?_, ?_⟩ <;> norm_num <;> linarith

/-- One rate for all units, `1 / 100000001`, fits `blindStart`. -/
lemma ratesFit_oneRate : RatesFit (fun _ => 100000000, fun _ => 100000000) blindStart :=
  ratesFit_blindStart (fun _ => le_rfl) fun _ => le_rfl

end Transformer.TwoBases.SelfFound
