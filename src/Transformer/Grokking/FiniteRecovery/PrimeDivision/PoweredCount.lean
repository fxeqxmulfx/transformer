module

public import Transformer.Grokking.FiniteRecovery.PrimeDivision.Frequency
public import Transformer.Grokking.FiniteRecovery.PrimeDivisionGRH
import Mathlib.GroupTheory.Coset.Basic
import Mathlib.GroupTheory.Index
import Transformer.GRH

/-!
# Prime numerator counts for powered division

For the powered-division task in `FlatSpectrum.FeatureCodes.PoweredDivision`,
each attained answer receives `gcd(k, 96)` unit quotient fibers. Summing
Lee's Corollary 1.1 over these fibers gives the GRH prime-count error.
-/

public section

open Finset
open TauCeti.Real (logIntegral)

namespace Transformer.Grokking.FiniteRecovery

local instance : Fact (Nat.Prime 97) := ⟨by decide⟩

local notation "Units97" => (ZMod 97)ˣ

/-- The count among the prime numerators with nonzero residue, also for exponent zero. -/
@[expose] noncomputable def primePoweredDivisionCount97 (b : Units97) (k : ℕ) (y : Units97)
    (x : ℝ) : ℕ :=
  ((Finset.univ : Finset (primeUnitNumerators97 x)).filter
    (fun a => primeUnitQuotient97 b a ^ k = y)).card

/-- There are `96 / gcd(k, 96)` attainable powered answers on the units. -/
theorem card_powMonoidHom_range97 (k : ℕ) :
    Nat.card (powMonoidHom (α := Units97) k).range = 96 / Nat.gcd k 96 := by
  obtain ⟨g, hgen⟩ := IsCyclic.exists_generator (α := Units97)
  have htop : Subgroup.zpowers g = ⊤ := top_le_iff.mp (fun a _ => hgen a)
  have hcard : Nat.card Units97 = 96 := by rw [Nat.card_eq_fintype_card, ZMod.card_units]
  have horder : orderOf g = 96 := by
    rw [← Nat.card_zpowers, htop, Subgroup.card_top, hcard]
  rw [← Subgroup.map_top, ← htop, MonoidHom.map_zpowers, powMonoidHom_apply,
    Nat.card_zpowers, orderOf_pow, horder, Nat.gcd_comm]

private theorem card_powMonoidHom_ker97 (k : ℕ) :
    Nat.card (powMonoidHom (α := Units97) k).ker = Nat.gcd k 96 := by
  let d := Nat.gcd k 96
  have hd : d ∣ 96 := Nat.gcd_dvd_right k 96
  have hcard : Nat.card Units97 = 96 := by rw [Nat.card_eq_fintype_card, ZMod.card_units]
  have he := Subgroup.card_ker_mul_card_range (powMonoidHom (α := Units97) k)
  rw [card_powMonoidHom_range97, hcard] at he
  have hpos : 0 < 96 / d := Nat.div_pos (Nat.le_of_dvd (by decide) hd)
    (Nat.gcd_pos_of_pos_right k (by decide))
  exact Nat.eq_of_mul_eq_mul_right hpos (he.trans (Nat.mul_div_cancel' hd).symm)

/-- Each attainable powered answer has exactly `gcd(k, 96)` unit preimages. -/
theorem card_poweredDivisionFiber97 (k : ℕ) (y : Units97) (hy : ∃ q : Units97, q ^ k = y) :
    ((Finset.univ : Finset Units97).filter (fun q => q ^ k = y)).card = Nat.gcd k 96 := by
  obtain ⟨q, rfl⟩ := hy
  rw [← Fintype.card_coe, ← Nat.card_eq_fintype_card]
  let f := powMonoidHom (α := Units97) k
  have e : ↑((Finset.univ : Finset Units97).filter (fun a => a ^ k = q ^ k)) ≃
      (f ⁻¹' {f q} : Set Units97) :=
    Equiv.subtypeEquivRight (fun _ => by simp [f])
  exact (Nat.card_congr (e.trans (f.fiberEquivKer q))).trans (card_powMonoidHom_ker97 k)

/-- Counts for powered division are obtained by grouping the original quotient counts. -/
theorem primePoweredDivisionCount97_eq_sum (b : Units97) (k : ℕ) (y : Units97) (x : ℝ) :
    primePoweredDivisionCount97 b k y x =
      ∑ q ∈ (Finset.univ : Finset Units97).filter (fun q => q ^ k = y), primeDivisionCount b q x := by
  have hs := sum_primeUnitQuotient97 b x (fun q => if q ^ k = y then (1 : ℕ) else 0)
  rw [primePoweredDivisionCount97, Finset.card_eq_sum_ones, Finset.sum_filter, hs, Finset.sum_filter]
  apply Finset.sum_congr rfl
  intro q _
  by_cases h : q ^ k = y <;> simp [h]

/-- An answer outside the image of the power map has no unit-prime examples. -/
theorem primePoweredDivisionCount97_eq_zero (b : Units97) (k : ℕ) (y : Units97) (x : ℝ)
    (hy : ¬∃ q : Units97, q ^ k = y) : primePoweredDivisionCount97 b k y x = 0 := by
  rw [primePoweredDivisionCount97, Finset.card_eq_zero, Finset.filter_eq_empty_iff]
  exact fun a _ ha => hy ⟨primeUnitQuotient97 b a, ha⟩

/-- The GRH error for an attained powered answer is at most the prime-count error
times the number of quotient fibers, uniformly in the exponent and denominator. -/
theorem exists_abs_primePoweredDivisionCount97_sub_logIntegral_le_of_grh
    (grh : DirichletLZerosOnLine) :
    ∃ C > 0, ∀ (b : Units97) (k : ℕ) (y : Units97), (∃ q : Units97, q ^ k = y) →
      ∀ x ≥ 2, |(primePoweredDivisionCount97 b k y x : ℝ) -
        (Nat.gcd k 96 : ℝ) * (logIntegral x / 96)| ≤
        (Nat.gcd k 96 : ℝ) * (C * (Real.sqrt x * Real.log x)) := by
  obtain ⟨C, hC, hb⟩ := exists_abs_primeDivisionCount_sub_logIntegral_le_of_grh grh
  refine ⟨C, hC, fun b k y hy x hx => ?_⟩
  let S := (Finset.univ : Finset Units97).filter fun q => q ^ k = y
  have hS : S.card = Nat.gcd k 96 := card_poweredDivisionFiber97 k y hy
  have hmul (r : ℝ) : (∑ _q ∈ S, r) = (Nat.gcd k 96 : ℝ) * r := by
    rw [Finset.sum_const, hS, nsmul_eq_mul]
  have herr (q : Units97) :
      |(primeDivisionCount b q x : ℝ) - logIntegral x / 96| ≤ C * (Real.sqrt x * Real.log x) :=
    hb b q b.ne_zero q.ne_zero x hx
  rw [primePoweredDivisionCount97_eq_sum, Nat.cast_sum, ← hmul (logIntegral x / 96),
    ← Finset.sum_sub_distrib]
  calc
    _ ≤ ∑ q ∈ S, |(primeDivisionCount b q x : ℝ) - logIntegral x / 96| := by
      simpa only [Real.norm_eq_abs] using
        (norm_sum_le S (fun q => (primeDivisionCount b q x : ℝ) - logIntegral x / 96))
    _ ≤ ∑ _q ∈ S, C * (Real.sqrt x * Real.log x) := sum_le_sum (fun q _ => herr q)
    _ = _ := hmul _

example : ((Finset.univ : Finset Units97).filter (fun q => q ^ 2 = 1)).card = 2 := by
  simpa using card_poweredDivisionFiber97 2 1 ⟨1, one_pow 2⟩

example : Nat.card (powMonoidHom (α := Units97) 2).range = 48 := by
  rw [card_powMonoidHom_range97]
  decide

example := exists_abs_primePoweredDivisionCount97_sub_logIntegral_le_of_grh
  Transformer.GRH.LFunction_eq_zero_re

end Transformer.Grokking.FiniteRecovery
