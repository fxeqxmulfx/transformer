module

public import Transformer.TwoBases.SelfFedEvenLegs

/-!
# Pulls that go any way let the clock and the table's root mean square both speed up

Source: `experiments/capri_milli_mixed/README.md`, § *What the loss pushes*, on the model of
`SelfFedEven.lean`.

* `exists_both_speed_up`: a clock and two entries that follow `IsBlurred` with pulls above 0, on
  which the log of the clock grows more in the second of two legs, and that of the root mean square
  of the table falls more. The sum of the logs of the entries, of which `IsBlurred.no_speed_up`
  speaks, falls less: a small entry comes up while the large one goes down faster and faster.

So the even law alone does not say that the network's readings are outside the model. That needs
pulls from the loss of each pair's margin, as in `IsBlurred.rootRate_turn`, and a reading at every
moment and not over legs. The examples are instances of the theorems of `SelfFedEvenLegs.lean`, the
first under cross-entropy.
-/

@[expose] public section

namespace Transformer.TwoBases

open Finset Set

/-- The log of the root mean square of two entries. -/
private lemma log_root_two {one two : ℝ} (hone : 0 < one) :
    Real.log √((one ^ 2 + two ^ 2) / 2) = (Real.log (one ^ 2 + two ^ 2) - Real.log 2) / 2 := by
  rw [Real.log_sqrt (by positivity), Real.log_div (by positivity) two_ne_zero]

/-- **Both speed up**: the clock `e^(t + t²)` beside the entries `e^(−t²)` and `e^(2t² − 20)`, from
0 to 1 and from 1 to 2. -/
theorem exists_both_speed_up : ∃ (pull : Bool → ℝ → ℝ) (clock : ℝ → ℝ) (table : Bool → ℝ → ℝ),
    IsBlurred pull (1 / 2) (1 / 2) 7 4 (fun _ => 1) clock table ∧
    (∀ t, 0 < clock t) ∧ (∀ pair t, 0 < table pair t) ∧
    (∀ pair, ∀ t ∈ Icc (0 : ℝ) 2, 0 ≤ pull pair t) ∧
    0 < Real.log (clock 1) - Real.log (clock 0) ∧
    Real.log (clock 1) - Real.log (clock 0) < Real.log (clock 2) - Real.log (clock 1) ∧
    Real.log √((table true 2 ^ 2 + table false 2 ^ 2) / 2) -
        Real.log √((table true 1 ^ 2 + table false 1 ^ 2) / 2) <
      Real.log √((table true 1 ^ 2 + table false 1 ^ 2) / 2) -
        Real.log √((table true 0 ^ 2 + table false 0 ^ 2) / 2) := by
  have hsquare : ∀ t : ℝ, HasDerivAt (fun t : ℝ => t ^ 2) (2 * t) t := fun t => by
    simpa using hasDerivAt_pow 2 t
  refine ⟨fun pair t => if pair then 4 - 2 * t else 4 + 4 * t, fun t => Real.exp (t + t ^ 2),
    fun pair t => if pair then Real.exp (-t ^ 2) else Real.exp (2 * t ^ 2 - 20),
    ⟨fun t _ => ?_, ?_⟩,
    fun t => Real.exp_pos _, ?_, ?_, ?_, ?_, ?_⟩
  · refine ((hasDerivAt_id t).fun_add (hsquare t)).exp.congr_deriv ?_
    simp
    ring
  · intro pair t _
    cases pair
    · refine (((hsquare t).const_mul 2).sub_const 20).exp.congr_deriv ?_
      simp
      ring
    · refine (hsquare t).neg.exp.congr_deriv ?_
      simp
      ring
  · intro pair t
    cases pair <;> exact Real.exp_pos _
  · intro pair t ht
    cases pair <;> simp <;> linarith [ht.1, ht.2]
  · norm_num
  · norm_num
  · simp only [ite_true, Bool.false_eq_true, ite_false]
    rw [log_root_two (Real.exp_pos _), log_root_two (Real.exp_pos _), log_root_two (Real.exp_pos _)]
    simp only [← Real.exp_natCast_mul]
    norm_num
    have hprod : (Real.exp (-8) + Real.exp (-24)) * (1 + Real.exp (-40)) <
        (Real.exp (-2) + Real.exp (-36)) ^ 2 := by
      have hlast : Real.exp (-24) ≤ Real.exp (-8) := Real.exp_le_exp.mpr (by norm_num)
      have hstart : Real.exp (-40) ≤ 1 := Real.exp_le_one_iff.mpr (by norm_num)
      have hfour : 4 * Real.exp (-8) < Real.exp (-2) ^ 2 := by
        have hsplit : Real.exp (-2) ^ 2 = Real.exp 4 * Real.exp (-8) := by
          rw [← Real.exp_natCast_mul, ← Real.exp_add]
          norm_num
        have : (4 : ℝ) + 1 ≤ Real.exp 4 := Real.add_one_le_exp 4
        rw [hsplit]
        nlinarith [Real.exp_pos (-8)]
      nlinarith [Real.exp_pos (-2), Real.exp_pos (-36), Real.exp_pos (-24), Real.exp_pos (-40),
        Real.exp_pos (-8)]
    have hlog := Real.log_lt_log (by positivity) hprod
    rw [Real.log_mul (by positivity) (by positivity), Real.log_pow] at hlog
    push_cast at hlog
    linarith

/-- Two seen pairs of 97 candidates under cross-entropy, from a clock of 1 and entries of 1 and 2,
with a blur of the table that is stronger than any pull: at the start the clock's rate rises, and
that of the root does too. -/
example : ∃ (clock : ℝ → ℝ) (table : Bool → ℝ → ℝ), clock 0 = 1 ∧ table false 0 = 1 ∧
    table true 0 = 2 ∧ ∃ turn, 0 ≤ turn ∧ HasDerivAt (fun t => rootRate
      (fun margin => seenPull 96 margin / 2) 1 1 5 (clock t) fun pair => table pair t) turn 0 := by
  have hrivals : (0 : ℝ) ≤ 96 := by norm_num
  obtain ⟨clock, table, hclock, htable, -, htablePos, hrun⟩ := exists_isBlurred (Pair := Bool)
    (rivals := 96) hrivals 1 1 0 5 (clockStart := 1)
    (tableStart := fun pair => if pair then 2 else 1) one_pos
    (fun pair => by cases pair <;> norm_num)
  have h : IsBlurred (fun pair t => (fun margin => seenPull 96 margin / 2)
      (1 * clock t ^ 2 + 1 * table pair t ^ 2)) 1 1 0 5 (fun _ => 1) clock table := by
    simpa using hrun
  have hpull : ∀ margin, HasDerivAt (fun margin => seenPull 96 margin / 2)
      (-(seenPull 96 margin * (1 - seenPull 96 margin) / 2)) margin := fun margin =>
    ((hasDerivAt_seenPull hrivals margin).div_const 2).congr_deriv (by ring)
  have hbounds := fun margin => And.intro (seenPull_nonneg hrivals margin)
    (seenPull_le_one hrivals margin)
  have hdrop : ∀ margin, 0 ≤ seenPull 96 margin * (1 - seenPull 96 margin) / 2 := fun margin =>
    div_nonneg (mul_nonneg (hbounds margin).1 (sub_nonneg.mpr (hbounds margin).2)) two_pos.le
  have hgrows : ∀ t, 0 ≤ clockRate (fun margin => seenPull 96 margin / 2) 1 1 0 (clock t)
      (fun pair => table pair t) ∧ clockRate (fun margin => seenPull 96 margin / 2) 1 1 0 (clock t)
        (fun pair => table pair t) ≤ 2 := fun t => by
    have htrue := hbounds (1 * clock t ^ 2 + 1 * table true t ^ 2)
    have hfalse := hbounds (1 * clock t ^ 2 + 1 * table false t ^ 2)
    rw [clockRate, Fintype.sum_bool]
    constructor <;> linarith [htrue.1, htrue.2, hfalse.1, hfalse.2]
  refine ⟨clock, table, hclock, htable false, htable true,
    IsBlurred.rootRate_turn (pull := fun margin => seenPull 96 margin / 2) (clockGain := 1)
      (tableGain := 1) (clockBlur := 0) (tableBlur := 5) h hpull hdrop one_pos zero_le_one le_rfl
        one_pos (fun pair => htablePos pair 0 le_rfl) (hgrows 0).1 ?_⟩
  have hturn := ((HasDerivAt.fun_sum fun pair (_ : pair ∈ Finset.univ) =>
    IsBlurred.hasDerivAt_pull (pull := fun margin => seenPull 96 margin / 2) (clockGain := 1)
      (tableGain := 1) (clockBlur := 0) (tableBlur := 5) h le_rfl hpull pair).const_mul
        (2 * (1 : ℝ))).sub_const 0
  refine (?_ : (0 : ℝ) ≤ _).trans_eq hturn.deriv.symm
  refine mul_nonneg (by norm_num) (sum_nonneg fun pair _ => mul_nonneg zero_le_one
    (mul_nonneg_of_nonpos_of_nonpos (neg_nonpos.mpr (hdrop _)) ?_))
  have hentry : 1 ≤ table pair 0 ^ 2 := by
    rw [htable pair]
    cases pair <;> norm_num
  have hrate : entryRate (fun margin => seenPull 96 margin / 2) 1 1 5 (clock 0)
      (table pair 0) ≤ -4 := by
    rw [entryRate]
    linarith [(hbounds (1 * clock 0 ^ 2 + 1 * table pair 0 ^ 2)).2]
  rw [hclock] at hrate ⊢
  have := (hgrows 0).2
  rw [hclock] at this
  nlinarith

/-- Under a pull that stays the same the clock `e^{3t}` and the entries `e^{−t}` go at one rate. -/
example := IsBlurred.logRoot_leg_le (Pair := Fin 2) (pull := fun _ => 1 / 2) (drop := fun _ => 0)
  (clockGain := 2) (tableGain := 2) (clockBlur := 1) (tableBlur := 3) (pace := fun _ => 1)
  (clock := fun t => Real.exp (3 * t)) (table := fun _ t => Real.exp (-t)) (elapsed := id)
  (first := 0) (middle := 1) (last := 2)
  ⟨fun t _ => ((hasDerivAt_const_mul (3 : ℝ)).exp).congr_deriv (by norm_num [mul_comm]),
    fun _ t _ => ((hasDerivAt_neg t).exp).congr_deriv (by norm_num)⟩
  (fun margin => (hasDerivAt_const margin _).congr_deriv neg_zero.symm) (fun _ => le_rfl) two_pos
  two_pos.le le_rfl zero_le_one one_le_two (fun _ _ => one_pos) (fun t _ => hasDerivAt_id t)
  (by norm_num) (fun _ _ _ => Real.exp_pos _) (fun _ _ => by norm_num [clockRate])
  fun _ _ => by simp [clockRate]

end Transformer.TwoBases
