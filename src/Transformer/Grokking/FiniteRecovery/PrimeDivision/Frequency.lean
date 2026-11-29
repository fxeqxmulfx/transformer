module

public import Transformer.Grokking.FiniteRecovery.PrimeDivision

/-!
# Quotient frequencies for prime numerators modulo 97

The empirical distribution counts the primes with nonzero residue, with one
observation per prime. Grouping by quotient converts any function of the
residue into a weighted sum on the 96 units.
-/

public section

open Finset

namespace Transformer.Grokking.FiniteRecovery

local instance : Fact (Nat.Prime 97) := ⟨by decide⟩

local notation "Units97" => (ZMod 97)ˣ

/-- Prime numerators at most `x` with nonzero residue modulo 97. -/
@[expose] noncomputable def primeUnitNumerators97 (x : ℝ) : Finset ℕ :=
  (Nat.primesLE ⌊x⌋₊).filter fun a => (a : ZMod 97) ≠ 0

/-- Among primes, residue zero modulo `97` occurs exactly at the prime `97`. -/
theorem primeUnitNumerators97_eq_erase (x : ℝ) :
    primeUnitNumerators97 x = (Nat.primesLE ⌊x⌋₊).erase 97 := by
  ext a
  rw [primeUnitNumerators97, Finset.mem_filter, Finset.mem_erase]
  calc
    _ ↔ a ∈ Nat.primesLE ⌊x⌋₊ ∧ a ≠ 97 := by
      apply and_congr_right
      intro ha
      exact not_congr ((ZMod.natCast_eq_zero_iff a 97).trans
        ((Nat.prime_dvd_prime_iff_eq (show Nat.Prime 97 from Fact.out)
          (Nat.mem_primesLE.mp ha).2).trans eq_comm))
    _ ↔ _ := and_comm

/-- The unit quotient of an observed prime numerator and a fixed unit denominator. -/
noncomputable def primeUnitQuotient97 (b : Units97) {x : ℝ} (a : primeUnitNumerators97 x) :
    Units97 :=
  Units.mk0 ((a : ℕ) : ZMod 97) (Finset.mem_filter.mp a.property).2 / b

@[simp]
theorem primeUnitQuotient97_val (b : Units97) {x : ℝ} (a : primeUnitNumerators97 x) :
    (primeUnitQuotient97 b a : ZMod 97) = ((a : ℕ) : ZMod 97) / (b : ZMod 97) := by
  rw [primeUnitQuotient97, Units.val_div_eq_div_val, Units.val_mk0]

theorem primeUnitNumerators97_card_pos {x : ℝ} (hx : 2 ≤ x) :
    0 < (primeUnitNumerators97 x).card := by
  apply Finset.card_pos.mpr
  refine ⟨2, Finset.mem_filter.mpr ⟨Nat.mem_primesLE.mpr ⟨?_, Nat.prime_two⟩, by decide⟩⟩
  exact (Nat.le_floor_iff' (by decide : (2 : ℕ) ≠ 0)).mpr (by exact_mod_cast hx)

/-- The quotient fiber has cardinality equal to the corresponding prime count. -/
theorem card_primeUnitQuotient97_fiber (b q : Units97) (x : ℝ) :
    Fintype.card {a : primeUnitNumerators97 x // primeUnitQuotient97 b a = q} =
      primeDivisionCount b q x := by
  classical
  let s := (Nat.primesLE ⌊x⌋₊).filter fun (a : ℕ) =>
    (a : ZMod 97) / (b : ZMod 97) = (q : ZMod 97)
  let e : {a : primeUnitNumerators97 x // primeUnitQuotient97 b a = q} ≃ s :=
    { toFun := fun a => ⟨a.val.val, Finset.mem_filter.mpr
        ⟨(Finset.mem_filter.mp a.val.property).1, by
          simpa only [primeUnitQuotient97_val] using congrArg Units.val a.property⟩⟩
      invFun := fun a =>
        have ha := Finset.mem_filter.mp a.property
        have hn : (a.val : ZMod 97) ≠ 0 := by
          intro hz
          exact q.ne_zero (by simpa only [hz, zero_div] using ha.2.symm)
        ⟨⟨a.val, Finset.mem_filter.mpr ⟨ha.1, hn⟩⟩, Units.ext
          (by simpa only [primeUnitQuotient97_val] using ha.2)⟩
      left_inv := fun _ => Subtype.ext (Subtype.ext rfl)
      right_inv := fun _ => Subtype.ext rfl }
  rw [Fintype.card_congr e, Fintype.card_coe, primeDivisionCount_def]

/-- Grouping the observations by quotient uses the prime counts as multiplicities. -/
theorem sum_primeUnitQuotient97 {M : Type*} [AddCommMonoid M]
    (b : Units97) (x : ℝ) (f : Units97 → M) :
    ∑ a : primeUnitNumerators97 x, f (primeUnitQuotient97 b a) =
      ∑ q : Units97, primeDivisionCount b q x • f q := by
  classical
  rw [← Fintype.sum_fiberwise' (primeUnitQuotient97 b) f]
  apply Finset.sum_congr rfl
  intro q _
  simp only [Finset.sum_const, Finset.card_univ]
  rw [card_primeUnitQuotient97_fiber b q x]

/-- The sum of the reduced quotient counts is exactly the number of unit observations. -/
theorem sum_primeDivisionCount_eq_card97 (b : Units97) (x : ℝ) :
    ∑ q : Units97, primeDivisionCount b q x = (primeUnitNumerators97 x).card := by
  simpa using (sum_primeUnitQuotient97 b x (fun _ => (1 : ℕ))).symm

/-- Empirical frequency of a quotient among the unit prime numerators. The
field division convention gives zero when the sample is empty. -/
@[expose] noncomputable def primeDivisionFrequency97 (b q : Units97) (x : ℝ) : ℝ :=
  (primeDivisionCount b q x : ℝ) / (primeUnitNumerators97 x).card

theorem sum_primeDivisionFrequency97 (b : Units97) {x : ℝ} (hx : 2 ≤ x) :
    ∑ q : Units97, primeDivisionFrequency97 b q x = 1 := by
  simp only [primeDivisionFrequency97, ← Finset.sum_div, ← Nat.cast_sum,
    sum_primeDivisionCount_eq_card97]
  exact div_self (Nat.cast_ne_zero.mpr (primeUnitNumerators97_card_pos hx).ne')

/-- Maximum deviation of the normalized class counts from one. -/
@[expose] noncomputable def primeDivisionRelativeError97 (b : Units97) (x : ℝ) : ℝ :=
  Finset.univ.sup' Finset.univ_nonempty fun q => |96 * primeDivisionFrequency97 b q x - 1|

theorem abs_primeDivisionFrequency97_le (b q : Units97) (x : ℝ) :
    |96 * primeDivisionFrequency97 b q x - 1| ≤ primeDivisionRelativeError97 b x :=
  Finset.le_sup' (f := fun q => |96 * primeDivisionFrequency97 b q x - 1|) (Finset.mem_univ q)

/-- The empirical loss on prime numerators, expressed as a sum over the reduced quotients. -/
@[expose] noncomputable def primeDivisionLoss97 (b : Units97) (x : ℝ) (loss : Units97 → ℝ) : ℝ :=
  ∑ q, primeDivisionFrequency97 b q x * loss q

theorem primeDivisionLoss97_eq_average (b : Units97) (x : ℝ) (loss : Units97 → ℝ) :
    primeDivisionLoss97 b x loss =
      (∑ a : primeUnitNumerators97 x, loss (primeUnitQuotient97 b a)) /
        (primeUnitNumerators97 x).card := by
  rw [primeDivisionLoss97, sum_primeUnitQuotient97, Finset.sum_div]
  apply Finset.sum_congr rfl
  intro q _
  simp only [primeDivisionFrequency97, nsmul_eq_mul, div_mul_eq_mul_div]

/-- Relative frequency error transfers any nonnegative loss between the prime
sample and the uniform distribution on the units. -/
theorem primeDivisionLoss97_bounds (b : Units97) (x : ℝ) (loss : Units97 → ℝ)
    (hloss : ∀ q, 0 ≤ loss q) :
    (1 - primeDivisionRelativeError97 b x) * ((∑ q, loss q) / 96) ≤
        primeDivisionLoss97 b x loss ∧
      primeDivisionLoss97 b x loss ≤
        (1 + primeDivisionRelativeError97 b x) * ((∑ q, loss q) / 96) := by
  have hq (q : Units97) : (1 - primeDivisionRelativeError97 b x) / 96 ≤
      primeDivisionFrequency97 b q x ∧ primeDivisionFrequency97 b q x ≤
        (1 + primeDivisionRelativeError97 b x) / 96 := by
    obtain ⟨hlo, hhi⟩ := abs_le.mp (abs_primeDivisionFrequency97_le b q x)
    constructor
    · apply (div_le_iff₀ (by norm_num : (0 : ℝ) < 96)).mpr
      linarith
    · apply (le_div_iff₀ (by norm_num : (0 : ℝ) < 96)).mpr
      linarith
  have he (a : ℝ) : a * ((∑ q, loss q) / 96) = ∑ q, (a / 96) * loss q := by
    rw [← Finset.mul_sum]
    ring
  rw [he, he, primeDivisionLoss97]
  exact ⟨Finset.sum_le_sum (fun q _ => mul_le_mul_of_nonneg_right (hq q).1 (hloss q)),
    Finset.sum_le_sum (fun q _ => mul_le_mul_of_nonneg_right (hq q).2 (hloss q))⟩

example := primeUnitNumerators97_card_pos (x := 2) le_rfl
example := sum_primeDivisionFrequency97 1 (x := 2) le_rfl
example := primeDivisionLoss97_eq_average 1 10 (fun _ => 1)
example := primeDivisionLoss97_bounds 1 10 (fun _ => 1) (fun _ => zero_le_one)

end Transformer.Grokking.FiniteRecovery
