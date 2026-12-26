module

public import Transformer.TwoBases.SelfFound.JointPartner
public import Transformer.TwoBases.SelfFound.SizeCharacters

/-!
# What asks for the characters: units that serve two waves

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself. With a single additive wave right answers do not need the Dirichlet characters
(`joint_descent_finds_right_answers` of `JointMain`), and a table of the denominators and the
characters have the same scores and the same loss (`JointBasis`). This file says what changes with a
second wave.

For one wave every function of the denominators has numerators that suit it perfectly, its
`partner`, and none is better than another (`norm_partner`). For two waves at once:

* `mul_of_two_waves`: if the best numerators of a unit for the wave `x ↦ ψ (ratio * x)` are a
  multiple of those for `ψ`, then its denominators are multiplied by a constant when `b` is
  multiplied by `ratio`.
* `character_of_two_waves`: so if the ratio of the two waves generates the nonzero residues, the
  denominators of the unit are a multiple of one Dirichlet character.
* `partner_character`: every Dirichlet character serves all waves in this way.

This is algebra and says nothing about training. It names one reason for characters: a unit that
serves many waves of the quotient with the same numerators. That trained units do so is not proved.
The ratio has to generate the nonzero residues. For any other ratio all characters with a share in
such a unit agree at it (`agree_of_two_waves` in `EndsAgree`), which can leave several. For the
waves of the `48` squares it leaves two, and some runs end with units that mix them (`EndsMain`).
There are others: an exact fit with the least number of units (`two_bases_forced`), and the least
weight decay (`two_bases_of_least_decay`).
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97

/-- The best numerators for a wave with the frequency multiplied by `ratio` are those of the wave
itself for shifted denominators. -/
lemma partner_mulShift (wave : AddChar (ZMod 97) ℂ) (ratio : (ZMod 97)ˣ)
    (denominator : (ZMod 97)ˣ → ℂ) :
    partner (wave.mulShift ratio) denominator =
      partner wave fun b => denominator (ratio * b) := by
  have moved (a : ZMod 97) : ∑ b : (ZMod 97)ˣ, wave.mulShift ratio (a / (b : ZMod 97)) *
      conj (denominator b) =
        ∑ b : (ZMod 97)ˣ, wave (a / (b : ZMod 97)) * conj (denominator (ratio * b)) := by
    rw [← Equiv.sum_comp (Equiv.mulLeft ratio)]
    refine sum_congr rfl fun b _ => ?_
    rw [Equiv.coe_mulLeft, AddChar.mulShift_apply, Units.val_mul, mul_div_assoc',
      mul_div_mul_left _ _ ratio.ne_zero]
  ext a
  simp only [partner, moved]

/-- **Two waves tie the denominators together.** -/
theorem mul_of_two_waves {wave : AddChar (ZMod 97) ℂ} (wave_ne : wave ≠ 1) {ratio : (ZMod 97)ˣ}
    {denominator : (ZMod 97)ˣ → ℂ} {factor : ℂ}
    (both : partner (wave.mulShift ratio) denominator = conj factor • partner wave denominator)
    (b : (ZMod 97)ˣ) : denominator (ratio * b) = factor * denominator b := by
  have zero : partner wave (fun b => denominator (ratio * b) - factor * denominator b) = 0 := by
    have split : partner wave (fun b => denominator (ratio * b) - factor * denominator b) =
        partner wave (fun b => denominator (ratio * b)) -
          conj factor • partner wave denominator := by
      ext a
      have moved : ∑ b : (ZMod 97)ˣ, wave (a / (b : ZMod 97)) *
          conj (denominator (ratio * b) - factor * denominator b) =
          ∑ b : (ZMod 97)ˣ, wave (a / (b : ZMod 97)) * conj (denominator (ratio * b)) -
            conj factor * ∑ b : (ZMod 97)ˣ, wave (a / (b : ZMod 97)) * conj (denominator b) := by
        rw [mul_sum, ← sum_sub_distrib]
        refine sum_congr rfl fun b _ => ?_
        rw [map_sub, map_mul]
        ring
      simp only [partner, PiLp.sub_apply, PiLp.smul_apply, smul_eq_mul, moved]
      ring
    rw [split, ← both, partner_mulShift, sub_self]
  have size_zero := norm_partner wave_ne fun b => denominator (ratio * b) - factor * denominator b
  rw [zero, norm_zero] at size_zero
  have h := not_not.mp fun nonzero => size_ne_zero.mpr nonzero size_zero.symm
  exact sub_eq_zero.mp (congrFun h b)

/-- **A unit that serves two waves equally well has a Dirichlet character**, when the ratio of the
waves generates the nonzero residues. -/
theorem character_of_two_waves {wave : AddChar (ZMod 97) ℂ} (wave_ne : wave ≠ 1)
    {ratio : (ZMod 97)ˣ} (generates : ∀ b : (ZMod 97)ˣ, b ∈ Submonoid.powers ratio)
    {denominator : (ZMod 97)ˣ → ℂ} (nonzero : denominator ≠ 0) {factor : ℂ}
    (both : partner (wave.mulShift ratio) denominator = conj factor • partner wave denominator) :
    ∃ character : MulChar (ZMod 97) ℂ, ∃ scale ≠ 0, ∀ b : (ZMod 97)ˣ,
      denominator b = scale * character (b : ZMod 97) := by
  have step := mul_of_two_waves wave_ne both
  have power (n : ℕ) : denominator (ratio ^ n) = factor ^ n * denominator 1 := by
    induction n with
    | zero => simp
    | succ n ih => rw [pow_succ', step, ih]; ring
  have product : ∀ x y : Additive (ZMod 97)ˣ, denominator x.toMul * denominator y.toMul =
      denominator (x + y).toMul * denominator 1 := fun x y => by
    obtain ⟨m, hm⟩ := generates x.toMul
    obtain ⟨n, hn⟩ := generates y.toMul
    simp only at hm hn
    rw [toMul_add, ← hm, ← hn, ← pow_add, power, power, power]
    ring
  have same : (fun x : Additive (ZMod 97)ˣ => denominator x.toMul) ≠ 0 := fun h =>
    nonzero (funext fun b => congrFun h (Additive.ofMul b))
  obtain ⟨scale_ne, -, character, values, -⟩ := exists_character_of_mul_eq
    (left := fun x : Additive (ZMod 97)ˣ => denominator x.toMul)
    (right := fun x : Additive (ZMod 97)ˣ => denominator x.toMul)
    (both := fun x => denominator x.toMul * denominator 1) product same same
  refine ⟨fieldCharacter character, _, scale_ne, fun b => ?_⟩
  rw [fieldCharacter_apply]
  exact values (Additive.ofMul b)

/-- **A Dirichlet character serves all waves at once**: the best numerators for every wave
`x ↦ ψ (ratio * x)` are multiples of those for `ψ`. This is the converse of
`character_of_two_waves`, and holds for every `ratio`. -/
theorem partner_character (wave : AddChar (ZMod 97) ℂ) (ratio : (ZMod 97)ˣ)
    (character : MulChar (ZMod 97) ℂ) (scale : ℂ) :
    partner (wave.mulShift ratio) (fun b => scale * character (b : ZMod 97)) =
      conj (character (ratio : ZMod 97)) •
        partner wave fun b => scale * character (b : ZMod 97) := by
  have moved (a : ZMod 97) : ∑ b : (ZMod 97)ˣ, wave (a / (b : ZMod 97)) *
      conj (scale * character ((ratio * b : (ZMod 97)ˣ) : ZMod 97)) =
        conj (character (ratio : ZMod 97)) *
          ∑ b : (ZMod 97)ˣ, wave (a / (b : ZMod 97)) * conj (scale * character (b : ZMod 97)) := by
    rw [mul_sum]
    refine sum_congr rfl fun b _ => ?_
    rw [Units.val_mul, map_mul]
    simp only [map_mul]
    ring
  rw [partner_mulShift]
  ext a
  simp only [partner, PiLp.smul_apply, smul_eq_mul, moved]
  ring

/-- Every Dirichlet character satisfies the hypotheses, for the ratio of a generator. -/
example (character : MulChar (ZMod 97) ℂ) : ∃ ratio : (ZMod 97)ˣ, ∃ other : MulChar (ZMod 97) ℂ,
    ∃ scale ≠ 0, ∀ b : (ZMod 97)ˣ, 1 * character (b : ZMod 97) = scale * other (b : ZMod 97) ∧
      1 * character ((ratio * b : (ZMod 97)ˣ) : ZMod 97) =
        character (ratio : ZMod 97) * (1 * character (b : ZMod 97)) := by
  obtain ⟨ratio, generates⟩ := IsCyclic.exists_monoid_generator (α := (ZMod 97)ˣ)
  have both := partner_character ZMod.stdAddChar ratio character 1
  obtain ⟨other, scale, scale_ne, same⟩ := character_of_two_waves stdAddChar_ne generates
    (fun zero => one_ne_zero (α := ℂ) (by simpa using congrFun zero 1)) both
  exact ⟨ratio, other, scale, scale_ne, fun b => ⟨same b, mul_of_two_waves stdAddChar_ne both b⟩⟩

end Transformer.TwoBases.SelfFound
