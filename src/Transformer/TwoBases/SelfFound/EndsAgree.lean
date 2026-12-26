module

public import Transformer.TwoBases.SelfFound.EndsMixtures
public import Transformer.TwoBases.SelfFound.JointTwoWaves

/-!
# Which characters a unit can mix

Source: the question below which loss a run on `a / b + c` modulo 97 must end with Dirichlet
characters (`EndsMain`). `character_of_two_waves` has the answer for a unit that serves two waves
whose ratio generates the nonzero residues. Here is what holds for every ratio.

* `characters_agree`: if a function of the denominator is only multiplied by a constant when `b` is
  multiplied by `r`, all characters that have a share in it have the same value at `r`.
* `agree_of_two_waves`: so a unit whose numerators suit two waves equally well mixes only characters
  that agree at the ratio of these waves, and hence on all its powers.
* `two_characters_of_squares`: for the waves of the squares these are two at most, a character and
  its product with the Legendre symbol.

This is algebra. That the units of a trained network serve several waves equally well is not proved.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97

lemma character_mul_conj (character : MulChar (ZMod 97) ℂ) (b : (ZMod 97)ˣ) :
    character (b : ZMod 97) * conj (character (b : ZMod 97)) = 1 := by
  rw [conj_character, ← MulChar.mul_apply, mul_inv_cancel, MulChar.one_apply_coe]

/-- A character that has a share in a function turned by `r` has the constant as its value. -/
lemma character_eq_factor {function : (ZMod 97)ˣ → ℂ} {r : (ZMod 97)ˣ} {factor : ℂ}
    (turned : ∀ b, function (r * b) = factor * function b) {character : MulChar (ZMod 97) ℂ}
    (share : ∑ b, function b * conj (character (b : ZMod 97)) ≠ 0) :
    character (r : ZMod 97) = factor := by
  have moved : factor * conj (character (r : ZMod 97)) *
      ∑ b, function b * conj (character (b : ZMod 97)) =
        ∑ b, function b * conj (character (b : ZMod 97)) := by
    rw [mul_sum]
    refine (sum_congr rfl fun b _ => ?_).trans (Equiv.sum_comp (Equiv.mulLeft r) fun b =>
      function b * conj (character (b : ZMod 97)))
    rw [Equiv.coe_mulLeft, turned, Units.val_mul, map_mul, map_mul]
    ring
  have one := mul_right_cancel₀ share (moved.trans (one_mul _).symm)
  linear_combination factor * character_mul_conj character r - character (r : ZMod 97) * one

/-- **Characters in one turned function agree there**: if multiplying `b` by `r` multiplies the
function by a constant, all characters with a share in the function have the same value at `r`. -/
theorem characters_agree {function : (ZMod 97)ˣ → ℂ} {r : (ZMod 97)ˣ}
    (turned : ∃ factor, ∀ b, function (r * b) = factor * function b)
    {character another : MulChar (ZMod 97) ℂ}
    (share : ∑ b, function b * conj (character (b : ZMod 97)) ≠ 0)
    (also : ∑ b, function b * conj (another (b : ZMod 97)) ≠ 0) :
    character (r : ZMod 97) = another (r : ZMod 97) := by
  obtain ⟨factor, turned⟩ := turned
  rw [character_eq_factor turned share, character_eq_factor turned also]

/-- **A unit that serves two waves equally well mixes only characters that agree at their ratio.**
The hypothesis `both` says that its best numerators for the second wave are a multiple of those for
the first. If the ratio generates the nonzero residues, one character is left
(`character_of_two_waves`). -/
theorem agree_of_two_waves {wave : AddChar (ZMod 97) ℂ} (wave_ne : wave ≠ 1) {ratio : (ZMod 97)ˣ}
    {denominator : (ZMod 97)ˣ → ℂ} {factor : ℂ}
    (both : partner (wave.mulShift ratio) denominator = conj factor • partner wave denominator)
    {character another : MulChar (ZMod 97) ℂ}
    (share : ∑ b, denominator b * conj (character (b : ZMod 97)) ≠ 0)
    (also : ∑ b, denominator b * conj (another (b : ZMod 97)) ≠ 0) :
    character (ratio : ZMod 97) = another (ratio : ZMod 97) :=
  characters_agree ⟨factor, mul_of_two_waves wave_ne both⟩ share also

/-- Two characters that agree on the squares are equal or differ by the Legendre symbol. -/
lemma eq_or_mul_legendre {character another : MulChar (ZMod 97) ℂ}
    (agree : ∀ r ∈ squares, character (r : ZMod 97) = another (r : ZMod 97)) :
    another = character ∨ another = character * legendre := by
  by_cases same : another = character
  · exact Or.inl same
  obtain ⟨odd, differs⟩ : ∃ odd : (ZMod 97)ˣ, another (odd : ZMod 97) ≠ character (odd : ZMod 97) :=
    not_forall.mp fun all => same (MulChar.ext all)
  have outside : legendre (odd : ZMod 97) = -1 := (legendre_eq odd).resolve_left fun one =>
    differs (agree odd ((mem_squares odd).mpr one)).symm
  have value (b : (ZMod 97)ˣ) : character (b : ZMod 97) ≠ 0 := fun zero => by
    have h := character_mul_conj character b
    rw [zero, zero_mul] at h
    exact zero_ne_one h
  have square : another (odd : ZMod 97) ^ 2 = character (odd : ZMod 97) ^ 2 := by
    have h := agree (odd * odd) ((mem_squares _).mpr (by
      rw [Units.val_mul, map_mul, outside]; norm_num))
    rw [Units.val_mul, map_mul, map_mul] at h
    rw [sq, sq, h]
  have opposite : another (odd : ZMod 97) = -character (odd : ZMod 97) :=
    (sq_eq_sq_iff_eq_or_eq_neg.mp square).resolve_left differs
  refine Or.inr (MulChar.ext fun b => ?_)
  rw [MulChar.mul_apply]
  rcases legendre_eq b with one | minus
  · rw [one, mul_one, agree b ((mem_squares b).mpr one)]
  · have h := agree (odd * b) ((mem_squares _).mpr (by
      rw [Units.val_mul, map_mul, outside, minus]; norm_num))
    rw [Units.val_mul, map_mul, map_mul, opposite] at h
    rw [minus]
    exact mul_left_cancel₀ (value odd) (by linear_combination h)

/-- **What the waves of the squares leave: two characters at most.** A function of the denominator
that each square turns by a constant is a character times a constant plus its product with the
Legendre symbol times another. The mixtures of `sharedLines_mixed` are such functions, in any real
proportion. -/
theorem two_characters_of_squares {function : (ZMod 97)ˣ → ℂ}
    (turned : ∀ r ∈ squares, ∃ factor, ∀ b, function (r * b) = factor * function b) :
    ∃ character : MulChar (ZMod 97) ℂ, ∃ own other : ℂ, ∀ b, function b =
      own * character (b : ZMod 97) + other * (character * legendre) (b : ZMod 97) := by
  let share (character : MulChar (ZMod 97) ℂ) : ℂ :=
    ∑ b, function b * conj (character (b : ZMod 97))
  have parts (b : (ZMod 97)ˣ) :
      function b = ∑ i, 96⁻¹ * share (characterOf i) * characterOf i (b : ZMod 97) := by
    have complete := (sharedLines_characters univ).complete b
    have term (i b' : (ZMod 97)ˣ) : function b' * (conj (((√96 : ℝ) : ℂ)⁻¹ *
        characterOf i (b' : ZMod 97)) * (((√96 : ℝ) : ℂ)⁻¹ * characterOf i (b : ZMod 97))) =
          96⁻¹ * (function b' * conj (characterOf i (b' : ZMod 97))) *
            characterOf i (b : ZMod 97) := by
      rw [map_mul, map_inv₀, Complex.conj_ofReal, ← inv_root_mul_self]
      ring
    calc function b = ∑ b', function b' * ∑ i, conj (((√96 : ℝ) : ℂ)⁻¹ *
          characterOf i (b' : ZMod 97)) * (((√96 : ℝ) : ℂ)⁻¹ * characterOf i (b : ZMod 97)) := by
          simp only [complete, mul_ite, mul_one, mul_zero, sum_ite_eq, mem_univ, ite_true]
      _ = _ := by
          simp only [mul_sum, share, sum_mul]
          rw [sum_comm]
          exact sum_congr rfl fun i _ => sum_congr rfl fun b' _ => term i b'
  by_cases empty : ∀ character, share character = 0
  · exact ⟨1, 0, 0, fun b => by rw [parts]; simp [empty]⟩
  obtain ⟨character, nonzero⟩ := not_forall.mp empty
  refine ⟨character, 96⁻¹ * share character, 96⁻¹ * share (character * legendre), fun b => ?_⟩
  have two := Fintype.sum_eq_add (f := fun i => 96⁻¹ * share (characterOf i) *
    characterOf i (b : ZMod 97)) (characterOf.symm character)
      (characterOf.symm (character * legendre))
      (characterOf.symm.injective.ne (mul_legendre_ne character).symm) fun i ⟨first, second⟩ => ?_
  · simpa only [← parts, Equiv.apply_symm_apply] using two
  have none : share (characterOf i) = 0 := by
    by_contra some
    rcases eq_or_mul_legendre fun r member => characters_agree (turned r member) nonzero some with
      h | h
    · exact first (characterOf.eq_symm_apply.mpr h)
    · exact second (characterOf.eq_symm_apply.mpr h)
  simp only [none, mul_zero, zero_mul]

/-- The even mixtures are turned by the squares and are such sums. -/
example (i : (ZMod 97)ˣ) := two_characters_of_squares
  (function := mixedLine (fun _ => √(1 / 2)) (fun _ => √(1 / 2)) i)
  fun r member => ⟨_, (sharedLines_mixed proportions_even).turned i r member⟩

/-- An even mixture serves the waves `ψ (x)` and `ψ (u ^ 2 * x)` equally well and has a share of two
characters, which agree at `u ^ 2`. -/
example (i u : (ZMod 97)ˣ) : characterOf i ((u * u : (ZMod 97)ˣ) : ZMod 97) =
    (characterOf i * legendre) ((u * u : (ZMod 97)ˣ) : ZMod 97) := by
  classical
  have member : u * u ∈ squares := (mem_squares _).mpr (by
    rw [Units.val_mul, map_mul, ← MulChar.mul_apply, legendre_mul_self, MulChar.one_apply_coe])
  have whole : (√96 : ℝ) ≠ 0 := by positivity
  have sign : side (characterOf i) ≠ 0 := fun zero => by
    have h := side_mul_self (characterOf i)
    rw [zero, zero_mul] at h
    exact zero_ne_one h
  have differs := mul_legendre_ne (characterOf i)
  refine agree_of_two_waves stdAddChar_ne (ratio := u * u)
    (denominator := mixedLine (fun _ => √(1 / 2)) (fun _ => √(1 / 2)) i)
    (factor := characterOf i ((u * u : (ZMod 97)ˣ) : ZMod 97)) ?_ ?_ ?_
  · rw [partner_mulShift]
    simp only [(sharedLines_mixed proportions_even).turned i _ member]
    ext a
    simp only [partner, PiLp.smul_apply, smul_eq_mul, map_mul, mul_sum]
    exact sum_congr rfl fun b _ => by ring
  · rw [sum_mixedLine_conj]
    simp [differs, whole]
  · rw [sum_mixedLine_conj]
    simp [differs.symm, whole, sign]

end Transformer.TwoBases.SelfFound
