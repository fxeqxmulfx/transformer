module

public import Transformer.TwoBases.SelfFound.ForcedNetwork
public import Transformer.TwoBases.Standstill.Near

/-!
# In two layers of product units no one reading leads out of the standstill

Source: `experiments/capri_milli_convergence/task.md`, hypothesis A: "The standstill is a saddle.
The answer hangs on `a`, `b` and `c` together, so near the start no single one of the network's
parts has a slope to follow." The network is the two layers of product units of `SelfFound.Defs`.

* `lacksJointUse_of_numerators`, `lacksJointUse_of_denominators`: suppose that the first layer does
  not tell the nonzero `a` apart, or does not read `b`. Then the scores never use the three numbers
  together, whatever all the other parts are.
* `single_part_floor`: so if it does neither, a change of any one of the six parts leaves the loss
  above `96 / 97 · log 96`, and not only to first order.
* `exists_both_parts_fit`: and the two readings together can give every answer, with the other four
  parts as they are.
-/

@[expose] public section

namespace Transformer.TwoBases.Standstill

open Transformer.Grokking.FlatSpectrum.DivisionSum (Question answer fact97)
open Transformer.TwoBases.SelfFound (twoLayerScores)

attribute [local instance] fact97

variable {k l channel : Type*} [Fintype k] [Fintype l] [Fintype channel]

/-- **A first layer that does not tell the nonzero `a` apart gives no joint use of the numbers**,
whatever it reads of `b` and whatever the second layer is. -/
theorem lacksJointUse_of_numerators {numerator : k → ZMod 97 → ℂ}
    (alike : ∀ unit first second, first ≠ 0 → second ≠ 0 →
      numerator unit first = numerator unit second) (denominator : k → (ZMod 97)ˣ → ℂ)
    (write : k → channel → ℂ) (read : l → channel → ℂ) (summand out : l → ZMod 97 → ℂ) :
    LacksJointUse fun question candidate =>
      (twoLayerScores numerator denominator write read summand out question candidate).re := by
  refine ⟨0, 0, fun zero divisor other candidate => (twoLayerScores numerator denominator write read
    summand out ((if zero then 0 else 1, divisor), other) candidate).re,
      fun question candidate => ?_⟩
  have same (unit : k) : numerator unit question.1.1 =
      numerator unit (if decide (question.1.1 = 0) then 0 else 1) := by
    by_cases zero : question.1.1 = 0
    · simp [zero]
    · simpa [zero] using alike unit _ _ zero one_ne_zero
  simp [twoLayerScores, same]

/-- **A first layer that does not read `b` gives no joint use of the numbers**, whatever else it
does. -/
theorem lacksJointUse_of_denominators (numerator : k → ZMod 97 → ℂ)
    {denominator : k → (ZMod 97)ˣ → ℂ}
    (alike : ∀ unit first second, denominator unit first = denominator unit second)
    (write : k → channel → ℂ) (read : l → channel → ℂ) (summand out : l → ZMod 97 → ℂ) :
    LacksJointUse fun question candidate =>
      (twoLayerScores numerator denominator write read summand out question candidate).re := by
  refine ⟨0, fun dividend other candidate => (twoLayerScores numerator denominator
    write read summand out ((dividend, 1), other) candidate).re, 0, fun question candidate => ?_⟩
  simp [twoLayerScores, fun unit => alike unit question.1.2 1]

/-- **No one part of the network leads out of the standstill.** Let the first layer tell the nonzero
`a` not apart and not read `b`. Change its reading of `a` in any way, or its reading of `b` in any
way, and with either change the other four parts as well: the loss stays above `96 / 97 · log 96`.
-/
theorem single_part_floor {numerator : k → ZMod 97 → ℂ} {denominator : k → (ZMod 97)ˣ → ℂ}
    (numerators_alike : ∀ unit first second, first ≠ 0 → second ≠ 0 →
      numerator unit first = numerator unit second)
    (denominators_alike : ∀ unit first second, denominator unit first = denominator unit second)
    (write : k → channel → ℂ) (read : l → channel → ℂ) (summand out : l → ZMod 97 → ℂ) :
    (∀ changed : k → ZMod 97 → ℂ, 96 / 97 * Real.log 96 < taskLoss fun question candidate =>
      (twoLayerScores changed denominator write read summand out question candidate).re) ∧
    ∀ changed : k → (ZMod 97)ˣ → ℂ, 96 / 97 * Real.log 96 < taskLoss fun question candidate =>
      (twoLayerScores numerator changed write read summand out question candidate).re :=
  ⟨fun changed => floor_lt_taskLoss
      (lacksJointUse_of_denominators changed denominators_alike write read summand out),
    fun changed => floor_lt_taskLoss
      (lacksJointUse_of_numerators numerators_alike changed write read summand out)⟩

/-- **Either reading alone is worth nothing, and both together give every answer.** There are parts
`write`, `read`, `summand` and `out`, for two layers of 97 units, with which the network that reads
neither `a` nor `b` stays above the loss of the standstill when one of the two readings is changed,
in any way; and with which some two readings together give exactly the labels. -/
theorem exists_both_parts_fit :
    ∃ (write read : Fin 97 → ZMod 97 → ℂ) (summand out : Fin 97 → ZMod 97 → ℂ),
      (∀ changed : Fin 97 → ZMod 97 → ℂ, 96 / 97 * Real.log 96 < taskLoss fun question candidate =>
        (twoLayerScores changed 1 write read summand out question candidate).re) ∧
      (∀ changed : Fin 97 → (ZMod 97)ˣ → ℂ, 96 / 97 * Real.log 96 <
        taskLoss fun question candidate =>
        (twoLayerScores 1 changed write read summand out question candidate).re) ∧
      ∃ numerator denominator, ∀ question candidate,
        (twoLayerScores numerator denominator write read summand out question candidate).re =
          label question candidate := by
  obtain ⟨numerator, denominator, write, read, summand, out, fits⟩ :=
    SelfFound.forall_exists_network (Fintype.card_fin 97) (Fintype.card_fin 97)
  obtain ⟨numerators, denominators⟩ := single_part_floor (numerator := (1 : Fin 97 → ZMod 97 → ℂ))
    (denominator := (1 : Fin 97 → (ZMod 97)ˣ → ℂ)) (fun _ _ _ _ _ => rfl)
    (fun _ _ _ => rfl) write read
    summand out
  refine ⟨write, read, summand, out, numerators, denominators, numerator, denominator,
    fun question candidate => ?_⟩
  rw [fits, label]
  split_ifs <;> simp

example (write : Fin 2 → Fin 3 → ℂ) (read : Fin 4 → Fin 3 → ℂ)
  (summand out : Fin 4 → ZMod 97 → ℂ) :=
  single_part_floor (numerator := fun _ number => if number = 0 then 1 else 0)
    (denominator := fun _ _ => 1) (fun _ _ _ first second => by simp [first, second])
    (fun _ _ _ => rfl) write read summand out

end Transformer.TwoBases.Standstill
