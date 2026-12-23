module

public import Transformer.TwoBases.SelfFound.SizeTwoBases
public import Transformer.TwoBases.SelfFound.SizeQuotientWaves
public import Mathlib.NumberTheory.DirichletCharacter.Bounds

/-!
# How many units the cheapest two layers use

Source: the question whether weight decay makes product units find the two bases of `a / b + c` by
themselves.

* `sum_dirichlet_mul_conj`, `sum_wave_mul_conj`: characters are orthogonal, and so are waves.
* `card_alive_of_even`: in two layers of least weight decay exactly `97` units of each layer are not
  zero, because each of them costs the same.
* `twoLayerScores_eq_sum_first`: the scores as a sum over the units of the first layer.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97

/-- Two different Dirichlet characters are orthogonal over the nonzero residues. -/
lemma sum_dirichlet_mul_conj {first second : MulChar (ZMod 97) ℂ} (different : first ≠ second) :
    ∑ b : (ZMod 97)ˣ, first b * conj (second b) = 0 := by
  obtain ⟨unit, hunit⟩ : ∃ unit : (ZMod 97)ˣ, first unit ≠ second unit := by
    by_contra! h
    exact different (MulChar.ext h)
  have hnorm : second unit * conj (second unit) = 1 := by
    rw [Complex.mul_conj', DirichletCharacter.unit_norm_eq_one second unit]
    norm_num
  have hshift : first unit * conj (second unit) * ∑ b : (ZMod 97)ˣ, first b * conj (second b) =
      ∑ b : (ZMod 97)ˣ, first b * conj (second b) := by
    rw [Finset.mul_sum, ← Equiv.sum_comp (Equiv.mulLeft unit)
      fun b : (ZMod 97)ˣ => first b * conj (second b)]
    refine Finset.sum_congr rfl fun b _ => ?_
    simp only [Equiv.coe_mulLeft, Units.val_mul, map_mul]
    ring
  by_contra hne
  have hone := mul_right_cancel₀ hne (hshift.trans (one_mul _).symm)
  refine hunit ?_
  calc first unit = first unit * (second unit * conj (second unit)) := by rw [hnorm, mul_one]
    _ = first unit * conj (second unit) * second unit := by ring
    _ = second unit := by rw [hone, one_mul]

/-- Two different additive waves are orthogonal over the residues. -/
lemma sum_wave_mul_conj {first second : AddChar (ZMod 97) ℂ} (different : first ≠ second) :
    ∑ c, conj (first c) * second c = 0 := by
  have hterm : ∀ c, conj (first c) * second c = (second - first) c := fun c => by
    rw [AddChar.sub_apply, AddChar.map_neg_eq_conj, mul_comm]
  simp only [hterm]
  exact AddChar.sum_eq_zero_iff_ne_zero.mpr (sub_ne_zero.mpr different.symm)

variable {k l channel : Type*} [Fintype k] [Fintype l] [Fintype channel]
  {numerator : k → ZMod 97 → ℂ} {denominator : k → (ZMod 97)ˣ → ℂ} {write : k → channel → ℂ}
  {read : l → channel → ℂ} {summand out : l → ZMod 97 → ℂ}

open Classical in
/-- A layer whose units are zero or cost `3 · energy` each has `decay / (3 · energy)` units that are
not zero. -/
lemma card_alive_of_even {A B C k : Type*} [Fintype A] [Fintype B] [Fintype C] [Fintype k]
    {left : k → A → ℂ} {right : k → B → ℂ} {out : k → C → ℂ} {energy : ℝ}
    (energy_pos : 0 < energy) (even : ∀ j, EvenlySized left right out energy j)
    (whole : ∀ j, Alive left right out j ∨ (left j = 0 ∧ right j = 0 ∧ out j = 0))
    (decay : weightDecay left right out / 291 = energy) :
    (univ.filter fun j => Alive left right out j).card = 97 := by
  have hterm : ∀ j, size (left j) ^ 2 + size (right j) ^ 2 + size (out j) ^ 2 =
      if Alive left right out j then 3 * energy else 0 := fun j => by
    rcases whole j with alive | ⟨hl, hr, ho⟩
    · rw [(even j).1.resolve_left alive.1, (even j).2.1.resolve_left alive.2.1,
        (even j).2.2.resolve_left alive.2.2, ite_eq_left alive]
      ring
    · rw [ite_eq_right fun alive => alive.1 hl, hl, hr, ho]
      simp [size]
  rw [weightDecay, Finset.sum_congr rfl fun j _ => hterm j, ← Finset.sum_filter, Finset.sum_const,
    nsmul_eq_mul, div_eq_iff (by norm_num)] at decay
  have h : ((univ.filter fun j => Alive left right out j).card : ℝ) = 97 := by
    apply mul_right_cancel₀ (mul_pos three_pos energy_pos).ne'
    linarith
  exact_mod_cast h

/-- The scores, sorted by the units of the first layer. -/
lemma twoLayerScores_eq_sum_first (pair : Pair) (c q : ZMod 97) :
    twoLayerScores numerator denominator write read summand out (pair, c) q =
      ∑ j, numerator j pair.1 * denominator j pair.2 *
        ∑ i, write j i * unitTable summand out read (c, q) i := by
  rw [twoLayerScores_eq_mul, Matrix.mul_apply]
  simp only [Matrix.transpose_apply, Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [unitTable, Matrix.of_apply, Finset.sum_mul]
  exact Finset.sum_congr rfl fun j _ => by ring

end Transformer.TwoBases.SelfFound
