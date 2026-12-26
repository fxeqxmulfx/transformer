module

public import Transformer.TwoBases.SelfFound.JointOneWave

/-!
# What is not in the table is answered wrong

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`.

Near a network with one wave and a table of the denominators in `living` the scores of the other
denominators are small, but the largest of small scores could still be the right one.

* `IsOneWaveTable.exists_wrong`: it is not. For every denominator `b` that is not in the table, and
  every `c`, there is an `a` for which `a / b + c` does not have the strictly largest score. What
  the units of the table give for `b` is made of the waves of `a / b'` for other `b'`, and these
  have no amount of the wave of `a / b`.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97

variable {k l : Type*} [Fintype k] [Fintype l] {living : Finset (ZMod 97)ˣ}
  {wave : AddChar (ZMod 97) ℂ}

/-- **A denominator that is not in the table is answered wrong**: for every `c` there is an `a` for
which the right answer does not have the strictly largest score. A tie counts as wrong here, also
the one of a network that gives all `97` candidates of a question the score `0`. The theorem does
not say for how many `a` this is so. -/
theorem IsOneWaveTable.exists_wrong {tolerance : ℝ} (small : tolerance ≤ 1 / 400)
    (wave_ne : wave ≠ 1) {weights : AllWeights k l}
    (near : IsOneWaveTable tolerance living wave weights) {b : (ZMod 97)ˣ} (unlisted : b ∉ living)
    (c : ZMod 97) : ∃ a, ¬ PicksFirst weights ((a, b), c) (answer ((a, b), c)) := by
  obtain ⟨place, unit, firstIdle, secondIdle, lines, -, out, out_ne, outLine⟩ := near
  by_contra! right
  have scores := jointScores_eq_living (restSquares_eq_zero firstIdle secondIdle)
  choose scale scale_ne numeratorLine using fun other => (lines other).2.2
  set value : ZMod 97 → ℂ := fun a =>
    livingRead place unit weights (a, b) * summands weights unit c * out with hvalue
  set part : living → ℂ := fun other => bond place unit weights other * scale other *
    denominators weights (place other) b * summands weights unit c * out with hpart
  set total : ℝ := ∑ other, ‖part other‖ with htotal
  have tolerance_pos : 0 < tolerance := by
    by_contra h
    have := (norm_nonneg _).trans_lt (outLine 0)
    nlinarith [norm_nonneg out]
  have total_nonneg : 0 ≤ total := sum_nonneg fun _ _ => norm_nonneg _
  have apart (a : ZMod 97) : ‖value a - ∑ other, part other *
      wave (a / ((other : (ZMod 97)ˣ) : ZMod 97))‖ ≤ tolerance * total := by
    simp only [hvalue, livingRead, sum_mul, ← sum_sub_distrib]
    rw [htotal, mul_sum]
    refine (norm_sum_le _ _).trans (sum_le_sum fun other _ => ?_)
    calc _ = ‖bond place unit weights other * denominators weights (place other) b *
          summands weights unit c * out‖ * ‖numerators weights (place other) a -
            scale other * wave (a / ((other : (ZMod 97)ˣ) : ZMod 97))‖ := by
          rw [← norm_mul]
          congr 1
          ring
      _ ≤ ‖bond place unit weights other * denominators weights (place other) b *
          summands weights unit c * out‖ * (tolerance * ‖scale other‖) :=
          mul_le_mul_of_nonneg_left (numeratorLine other a).le (norm_nonneg _)
      _ = _ := by
          simp only [hpart, norm_mul]
          ring
  have amount (other : (ZMod 97)ˣ) : ‖∑ a, value a * conj (wave (a / (other : ZMod 97))) -
      ∑ listed : living, if other = listed then part listed * 97 else 0‖ ≤
        97 * (tolerance * total) := by
    have exact : ∑ a : ZMod 97, (∑ listed : living, part listed *
        wave (a / ((listed : (ZMod 97)ˣ) : ZMod 97))) * conj (wave (a / (other : ZMod 97))) =
          ∑ listed : living, if other = listed then part listed * 97 else 0 := by
      simp only [sum_mul]
      rw [sum_comm]
      refine sum_congr rfl fun listed _ => ?_
      rw [← mul_ite_zero, ← sum_wave_quotients wave_ne other listed, mul_sum]
      exact sum_congr rfl fun a _ => by ring
    rw [← exact, ← sum_sub_distrib]
    refine (norm_sum_le _ _).trans ((sum_le_card_nsmul univ _ (tolerance * total)
      fun a _ => ?_).trans_eq (by rw [card_univ, ZMod.card, nsmul_eq_mul]; norm_num))
    rw [← sub_mul, norm_mul, RCLike.norm_conj, AddChar.norm_apply, mul_one]
    exact apart a
  have lower : 97 * total ≤ 96 * (∑ a, ‖value a‖ + 97 * (tolerance * total)) := by
    have each (listed : living) :
        97 * ‖part listed‖ ≤ ∑ a, ‖value a‖ + 97 * (tolerance * total) := by
      have h := amount listed
      simp only [Subtype.coe_inj, sum_ite_eq, mem_univ, ite_true] at h
      have sizes : ‖∑ a, value a * conj (wave (a / ((listed : (ZMod 97)ˣ) : ZMod 97)))‖ ≤
          ∑ a, ‖value a‖ := (norm_sum_le _ _).trans_eq (sum_congr rfl fun a _ => by
            rw [norm_mul, RCLike.norm_conj, AddChar.norm_apply, mul_one])
      have reverse := norm_sub_norm_le (part listed * 97)
        (∑ a, value a * conj (wave (a / ((listed : (ZMod 97)ˣ) : ZMod 97))))
      rw [norm_sub_rev, norm_mul, Complex.norm_ofNat] at reverse
      linarith
    have card_le : (living.card : ℝ) ≤ 96 := by
      have h := card_le_univ living
      rw [card_nonzero] at h
      exact_mod_cast h
    calc 97 * total = ∑ listed, 97 * ‖part listed‖ := by rw [htotal, mul_sum]
      _ ≤ ∑ _listed : living, (∑ a, ‖value a‖ + 97 * (tolerance * total)) :=
          sum_le_sum fun listed _ => each listed
      _ = living.card * (∑ a, ‖value a‖ + 97 * (tolerance * total)) := by
          rw [sum_const, card_univ, Fintype.card_coe, nsmul_eq_mul]
      _ ≤ _ := mul_le_mul_of_nonneg_right card_le (by positivity)
  have leads (a : ZMod 97) : ‖value a‖ / 2 ≤
      (value a * conj (wave (a / (b : ZMod 97) + c))).re + 2 * (tolerance * ‖value a‖) := by
    have scoreNear (q : ZMod 97) : ‖jointScores weights ((a, b), c) q - value a * conj (wave q)‖ ≤
        tolerance * ‖value a‖ := by
      rw [scores]
      calc _ = ‖livingRead place unit weights (a, b) * summands weights unit c‖ *
            ‖outs weights unit q - out * conj (wave q)‖ := by
            rw [← norm_mul]
            congr 1
            simp only [hvalue]
            ring
        _ ≤ ‖livingRead place unit weights (a, b) * summands weights unit c‖ *
            (tolerance * ‖out‖) := mul_le_mul_of_nonneg_left (outLine q).le (norm_nonneg _)
        _ = _ := by
            simp only [hvalue, norm_mul]
            ring
    refine half_norm_le_of_re_le wave_ne _ fun q => ?_
    have own := (Complex.abs_re_le_norm _).trans (scoreNear q)
    have best := (Complex.abs_re_le_norm _).trans (scoreNear (a / (b : ZMod 97) + c))
    rw [Complex.sub_re, abs_le] at own best
    have order : (jointScores weights ((a, b), c) q).re ≤
        (jointScores weights ((a, b), c) (a / (b : ZMod 97) + c)).re := by
      by_cases same : q = a / (b : ZMod 97) + c
      · rw [same]
      · exact (right a q same).le
    linarith [own.1, best.2]
  have upper : (∑ a, ‖value a‖) / 2 ≤
      97 * (tolerance * total) + 2 * (tolerance * ∑ a, ‖value a‖) := by
    have h := amount b
    rw [sum_eq_zero fun (listed : living) _ => ite_eq_right fun same : b = listed =>
      unlisted (same ▸ listed.2), sub_zero] at h
    have moved : ∑ a, (value a * conj (wave (a / (b : ZMod 97) + c))).re ≤
        97 * (tolerance * total) := by
      rw [← Complex.re_sum]
      refine (Complex.re_le_norm _).trans (le_trans (le_of_eq ?_) h)
      have factor : ∑ a, value a * conj (wave (a / (b : ZMod 97) + c)) =
          (∑ a, value a * conj (wave (a / (b : ZMod 97)))) * conj (wave c) := by
        rw [sum_mul]
        refine sum_congr rfl fun a _ => ?_
        rw [AddChar.map_add_eq_mul, map_mul]
        exact (mul_assoc _ _ _).symm
      rw [factor, norm_mul, RCLike.norm_conj, AddChar.norm_apply, mul_one]
    have summed := sum_le_sum fun a (_ : a ∈ univ) => leads a
    rw [sum_add_distrib, ← sum_div, ← mul_sum, ← mul_sum] at summed
    linarith
  have values_nonneg : 0 ≤ ∑ a, ‖value a‖ := sum_nonneg fun _ _ => norm_nonneg _
  have smallTotal : tolerance * total ≤ 1 / 400 * total :=
    mul_le_mul_of_nonneg_right small total_nonneg
  have smallValues : tolerance * ∑ a, ‖value a‖ ≤ 1 / 400 * ∑ a, ‖value a‖ :=
    mul_le_mul_of_nonneg_right small values_nonneg
  have total_zero : total = 0 := le_antisymm (by linarith) total_nonneg
  have values_zero : ∑ a, ‖value a‖ = 0 := by
    rw [total_zero] at upper
    exact le_antisymm (by linarith) values_nonneg
  have zero : value 0 = 0 :=
    norm_eq_zero.mp ((sum_eq_zero_iff_of_nonneg fun _ _ => norm_nonneg _).mp values_zero 0
      (mem_univ _))
  have silent (q : ZMod 97) : jointScores weights ((0, b), c) q = 0 := by
    rw [scores, (mul_eq_zero.mp zero).resolve_right out_ne, zero_mul]
  have strict := right 0 (answer ((0, b), c) + 1) (by simp)
  rw [silent, silent] at strict
  exact strict.false

/-- One unit in each layer and a table of the denominator `1`: for the denominator `2` some answers
are wrong. -/
example (c : ZMod 97) :=
  IsOneWaveTable.exists_wrong (k := ({1} : Finset (ZMod 97)ˣ)) (l := Unit) (tolerance := 1 / 400)
    le_rfl (living := {1}) stdAddChar_ne
    (weights := tableNetwork ZMod.stdAddChar (Function.Embedding.refl _) () (fun _ => 1) fun _ => 1)
    ⟨Function.Embedding.refl _, (), fun _ outside => first_table_eq_zero _ _ _ _ _ outside,
      fun _ outside => second_table_eq_zero _ _ _ _ _ outside,
      (eventually_lines _ _ one_ne_zero one_ne_zero one_ne_zero one_ne_zero
        (by norm_num)).self_of_nhds⟩
    (b := ZMod.unitOfCoprime 2 (by norm_num)) (by decide) c

end Transformer.TwoBases.SelfFound
