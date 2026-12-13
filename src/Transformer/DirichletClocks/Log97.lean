module

public import Mathlib.FieldTheory.Finite.Basic
public import Mathlib.GroupTheory.SpecificGroups.Cyclic

/-!
# The discrete logarithm modulo 97

Source: Field Notes, *Capri-Micro divides with Dirichlet clocks*, § *Is there a logarithm for
remainders?* (`experiments/rotate90_analytic/blog/src/dirichlet-clocks.ts`): "The powers of 2
return to 1 after 48 steps, and so do the powers of 3 …; the powers of 4 return after 24. A
number whose powers visit every nonzero remainder is called a primitive root, and 5 is the
smallest primitive root modulo 97." Then "log(ab) = log a + log b, where the sum is counted
modulo 96", with the worked values log 25 = 2, log 28 = 3 and, for the hidden cell of § *What does
division do to the arrows?*, log 68 = 61, log 52 = 93, log 61 = 64.

* The orders of `2`, `3`, `4`, `5` are `48`, `48`, `24`, `96` (`orderOf_two` …), so `5` is the least
  primitive root (`five_least_primitive_root`).
* `logEquiv` is the isomorphism `(ZMod 97)ˣ ≃* Multiplicative (ZMod 96)` sending `5` to `1`; `log a`
  is its value at `a ≠ 0` (and `0` at `a = 0`). It turns products into sums and quotients into
  differences (`log_mul`, `log_div`), and `log a = n ↔ 5 ^ n = a` (`log_eq_iff`).
-/

@[expose] public section

namespace Transformer.DirichletClocks

local instance fact97 : Fact (Nat.Prime 97) := ⟨by decide⟩

lemma prime_eq_two_or_three {p a b : ℕ} (hp : p.Prime) (h : p ∣ 2 ^ a * 3 ^ b) :
    p = 2 ∨ p = 3 := by
  rcases hp.dvd_mul.mp h with h | h
  · exact Or.inl ((Nat.prime_dvd_prime_iff_eq hp Nat.prime_two).mp (hp.dvd_of_dvd_pow h))
  · exact Or.inr ((Nat.prime_dvd_prime_iff_eq hp Nat.prime_three).mp (hp.dvd_of_dvd_pow h))

/-- The order of `x` is `2^a 3^b` when `x` to that power is `1` and to its half and third is not. -/
lemma orderOf_eq_of_tests {M : Type*} [Monoid M] {x : M} {a b : ℕ} (h : x ^ (2 ^ a * 3 ^ b) = 1)
    (h2 : x ^ (2 ^ a * 3 ^ b / 2) ≠ 1) (h3 : x ^ (2 ^ a * 3 ^ b / 3) ≠ 1) :
    orderOf x = 2 ^ a * 3 ^ b :=
  orderOf_eq_of_pow_and_pow_div_prime h fun p hp hd => by
    rcases prime_eq_two_or_three hp hd with rfl | rfl <;> assumption

theorem orderOf_two : orderOf (2 : ZMod 97) = 48 :=
  orderOf_eq_of_tests (a := 4) (b := 1) (by decide) (by decide) (by decide)

theorem orderOf_three : orderOf (3 : ZMod 97) = 48 :=
  orderOf_eq_of_tests (a := 4) (b := 1) (by decide) (by decide) (by decide)

theorem orderOf_four : orderOf (4 : ZMod 97) = 24 :=
  orderOf_eq_of_tests (a := 3) (b := 1) (by decide) (by decide) (by decide)

theorem orderOf_five : orderOf (5 : ZMod 97) = 96 :=
  orderOf_eq_of_tests (a := 5) (b := 1) (by decide) (by decide) (by decide)

/-- **5 is the least primitive root modulo 97**: its order is 96, and no remainder from 1 to 4
has order 96. -/
theorem five_least_primitive_root :
    orderOf (5 : ZMod 97) = 96 ∧ ∀ g : ZMod 97, 0 < g.val → g.val < 5 → orderOf g ≠ 96 := by
  refine ⟨orderOf_five, fun g h0 h5 => ?_⟩
  rw [← ZMod.natCast_zmod_val g]
  interval_cases g.val
  · simp
  · rw [Nat.cast_ofNat, orderOf_two]; decide
  · rw [Nat.cast_ofNat, orderOf_three]; decide
  · rw [Nat.cast_ofNat, orderOf_four]; decide

/-- The generator `5` as a unit. -/
def five : (ZMod 97)ˣ := Units.mk0 5 (by decide)

lemma orderOf_five_unit : orderOf five = 96 := by
  rw [← orderOf_injective (Units.coeHom (ZMod 97)) Units.coeHom_injective five]
  exact orderOf_five

/-- An element whose order is the size of a finite group generates it. -/
lemma mem_zpowers_of_orderOf {G : Type*} [Group G] [Finite G] {g : G}
    (h : orderOf g = Nat.card G) (x : G) : x ∈ Subgroup.zpowers g := by
  have ht : Subgroup.zpowers g = ⊤ :=
    (Subgroup.zpowers g).eq_top_of_card_eq ((Nat.card_zpowers g).trans h)
  rw [ht]
  exact Subgroup.mem_top x

lemma orderOf_ofAdd_one : orderOf (Multiplicative.ofAdd (1 : ZMod 96)) = 96 :=
  (orderOf_ofAdd_eq_addOrderOf _).trans (ZMod.addOrderOf_one _)

lemma five_generates (x : (ZMod 97)ˣ) : x ∈ Subgroup.zpowers five :=
  mem_zpowers_of_orderOf (by rw [orderOf_five_unit, Nat.card_eq_fintype_card, ZMod.card_units]) x

lemma one_generates (x : Multiplicative (ZMod 96)) :
    x ∈ Subgroup.zpowers (Multiplicative.ofAdd (1 : ZMod 96)) :=
  mem_zpowers_of_orderOf (by rw [orderOf_ofAdd_one, Nat.card_eq_fintype_card]; rfl) x

/-- The discrete logarithm to the base 5, as an isomorphism with `5 ↦ 1`. -/
noncomputable def logEquiv : (ZMod 97)ˣ ≃* Multiplicative (ZMod 96) :=
  mulEquivOfOrderOfEq five_generates one_generates (orderOf_five_unit.trans orderOf_ofAdd_one.symm)

/-- The discrete logarithm of a unit. -/
noncomputable def dlog (u : (ZMod 97)ˣ) : ZMod 96 := Multiplicative.toAdd (logEquiv u)

theorem dlog_mul (u v : (ZMod 97)ˣ) : dlog (u * v) = dlog u + dlog v := by
  simp [dlog, map_mul, toAdd_mul]

theorem dlog_five : dlog five = 1 := by
  simp [dlog, logEquiv]

theorem dlog_bijective : Function.Bijective dlog :=
  Multiplicative.toAdd.bijective.comp logEquiv.bijective

theorem dlog_pow (u : (ZMod 97)ˣ) (n : ℕ) : dlog (u ^ n) = n * dlog u := by
  simp [dlog, map_pow, toAdd_pow, nsmul_eq_mul]

/-- `log a = n` exactly when `5 ^ n = a`. -/
theorem dlog_eq_iff (u : (ZMod 97)ˣ) (n : ℕ) : dlog u = n ↔ five ^ n = u := by
  have h : dlog (five ^ n) = n := by rw [dlog_pow, dlog_five, mul_one]
  rw [← h]
  exact ⟨fun e => (dlog_bijective.1 e).symm, fun e => e ▸ rfl⟩

/-- The logarithm of a remainder, `0` at `0`, which has none. -/
noncomputable def log (a : ZMod 97) : ZMod 96 :=
  if h : a = 0 then 0 else dlog (Units.mk0 a h)

lemma log_of_ne {a : ZMod 97} (h : a ≠ 0) : log a = dlog (Units.mk0 a h) := by
  simp [log, h]

/-- **The logarithm turns products into sums modulo 96.** -/
theorem log_mul {a b : ZMod 97} (ha : a ≠ 0) (hb : b ≠ 0) : log (a * b) = log a + log b := by
  rw [log_of_ne ha, log_of_ne hb, log_of_ne (mul_ne_zero ha hb), ← dlog_mul]
  exact congrArg dlog (Units.ext rfl)

/-- **Division is turning back**: `log (a / b) = log a − log b`. -/
theorem log_div {a b : ZMod 97} (ha : a ≠ 0) (hb : b ≠ 0) : log (a / b) = log a - log b := by
  have hq : a / b ≠ 0 := div_ne_zero ha hb
  rw [eq_sub_iff_add_eq, ← log_mul hq hb, div_mul_cancel₀ a hb]

/-- `log a = n` exactly when `5 ^ n = a`, for `a ≠ 0`. -/
theorem log_eq_iff {a : ZMod 97} (ha : a ≠ 0) (n : ℕ) : log a = n ↔ (5 : ZMod 97) ^ n = a := by
  rw [log_of_ne ha, dlog_eq_iff, Units.ext_iff, Units.val_pow_eq_pow_val]
  rfl

/-- Every nonzero remainder is `5` to its logarithm. -/
theorem five_pow_log {a : ZMod 97} (ha : a ≠ 0) : (5 : ZMod 97) ^ (log a).val = a :=
  (log_eq_iff ha _).mp (ZMod.natCast_zmod_val _).symm

/-- The note's worked values: `log 1 = 0`, `log 5 = 1`, `log 25 = 2`, `log 28 = 3`, and
for the hidden cell `(68, 52)`, `log 68 = 61`, `log 52 = 93` and `log 61 = 64`,
with `68 / 52 = 61`. -/
theorem log_values :
    log 1 = 0 ∧ log 5 = 1 ∧ log 25 = 2 ∧ log 28 = 3 ∧ log 68 = 61 ∧ log 52 = 93 ∧ log 61 = 64 ∧
      (68 / 52 : ZMod 97) = 61 := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · exact_mod_cast (log_eq_iff (by decide) 0).mpr (by decide)
  · exact_mod_cast (log_eq_iff (by decide) 1).mpr (by decide)
  · exact_mod_cast (log_eq_iff (by decide) 2).mpr (by decide)
  · exact_mod_cast (log_eq_iff (by decide) 3).mpr (by decide)
  · exact_mod_cast (log_eq_iff (by decide) 61).mpr (by decide)
  · exact_mod_cast (log_eq_iff (by decide) 93).mpr (by decide)
  · exact_mod_cast (log_eq_iff (by decide) 64).mpr (by decide)
  · rw [div_eq_iff (by decide)]
    decide

example := log_mul (a := 5) (b := 25) (by decide) (by decide)

example := log_div (a := 28) (b := 5) (by decide) (by decide)

example := five_pow_log (a := 68) (by decide)

example := log_eq_iff (a := 28) (by decide) 3

example := log_of_ne (a := 52) (by decide)

example := prime_eq_two_or_three (a := 5) (b := 1) Nat.prime_three (by decide)

example := orderOf_eq_of_tests (x := (5 : ZMod 97)) (a := 5) (b := 1) (by decide) (by decide)
  (by decide)

example := mem_zpowers_of_orderOf (g := Multiplicative.ofAdd (1 : ZMod 96))
  (by rw [orderOf_ofAdd_one, Nat.card_eq_fintype_card]; rfl) (Multiplicative.ofAdd 7)

end Transformer.DirichletClocks
