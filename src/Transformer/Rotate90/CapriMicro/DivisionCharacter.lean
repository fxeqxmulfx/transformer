module

public import Transformer.Grokking.FlatSpectrum.ReadoutChoice

/-!
# The prescribed division character modulo 97

Source: `review/flat_spectrum.md`, *Minibatch AdamW on the same split*.
The residue 5 generates the units. The multiplicative logarithm to
base 5 followed by the circle character gives the specified phase
on 5, and extension by zero is injective on the whole field.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

local instance : Fact (Nat.Prime 97) := ⟨by decide⟩

/-- The experiment's generator has order 96. Excluding the two
prime-divisor tests suffices. -/
theorem orderOf_five_mod97 : orderOf (5 : ZMod 97) = 96 := by
  apply orderOf_eq_of_pow_and_pow_div_prime (by decide)
  intro p hp hd
  have hp2 := hp.two_le
  have hd' : p ∣ 2 ^ 5 * 3 := hd
  rcases hp.dvd_mul.mp hd' with h | h
  · have ho := Nat.le_of_dvd (by decide : 0 < 2) (hp.dvd_of_dvd_pow h)
    have he : p = 2 := by omega
    subst p
    decide
  · have ho := Nat.le_of_dvd (by decide : 0 < 3) h
    have he : p = 3 := by
      have hn : p ≠ 2 := fun he => by subst p; exact (by decide : ¬ 2 ∣ 3) h
      omega
    subst p
    decide

private theorem gen_of_order_eq_card {G : Type*} [Group G] [Finite G] (g : G)
    (h : orderOf g = Nat.card G) : ∀ x : G, x ∈ Subgroup.zpowers g := by
  have ht : Subgroup.zpowers g = ⊤ :=
    (Subgroup.zpowers g).eq_top_of_card_eq ((Nat.card_zpowers g).trans h)
  intro x
  rw [ht]
  exact Subgroup.mem_top x

/-- Every nonzero residue has a representative power of 5 with exponent below 96. -/
theorem division_nonzero_eq_five_pow {x : ZMod 97} (hx : x ≠ 0) :
    ∃ k : Fin 96, (5 : ZMod 97) ^ k.val = x := by
  let g : (ZMod 97)ˣ := Units.mk0 5 (by decide)
  have hg : orderOf g = 96 := by
    rw [← orderOf_injective (Units.coeHom (ZMod 97)) Units.coeHom_injective g]
    exact orderOf_five_mod97
  have hgen := gen_of_order_eq_card g (by
    rw [hg, Nat.card_eq_fintype_card, ZMod.card_units])
  obtain ⟨z, hz⟩ := Subgroup.mem_zpowers_iff.mp (hgen (Units.mk0 x hx))
  let k := (z % 96).toNat
  have hk : (k : ℤ) = z % 96 := Int.toNat_of_nonneg (Int.emod_nonneg z (by decide))
  have hlt : k < 96 := by
    have hz' := Int.emod_lt_of_pos z (show (0 : ℤ) < 96 by decide)
    omega
  have he : g ^ k = Units.mk0 x hx := by
    rw [← zpow_natCast, hk, ← show (orderOf g : ℤ) = 96 by exact_mod_cast hg,
      zpow_mod_orderOf, hz]
  exact ⟨⟨k, hlt⟩, congrArg Units.val he⟩

example : ∃ k : Fin 96, (5 : ZMod 97) ^ k.val = 1 :=
  division_nonzero_eq_five_pow (by decide)

/-- The injective probe specified by the exact division AdamW statements
exists with the prescribed value at 5. -/
theorem exists_divisionCharacter : ∃ χ : MulChar (ZMod 97) ℂ,
    Function.Injective χ ∧ χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I) := by
  let g : (ZMod 97)ˣ := Units.mk0 5 (by decide)
  let u := Multiplicative.ofAdd (1 : ZMod 96)
  have hg : orderOf g = 96 := by
    rw [← orderOf_injective (Units.coeHom (ZMod 97)) Units.coeHom_injective g]
    exact orderOf_five_mod97
  have hu : orderOf u = 96 := (orderOf_ofAdd_eq_addOrderOf _).trans (ZMod.addOrderOf_one _)
  have hgen := gen_of_order_eq_card g (by
    rw [hg, Nat.card_eq_fintype_card, ZMod.card_units])
  have hgen' := gen_of_order_eq_card u (by
    rw [hu, Nat.card_eq_fintype_card]
    exact (ZMod.card 96).symm)
  let e := mulEquivOfOrderOfEq hgen hgen' (hg.trans hu.symm)
  let f : (ZMod 97)ˣ →* ℂˣ := Circle.toUnits.comp
    ((ZMod.toCircle (N := 96)).toMonoidHom.comp e.toMonoidHom)
  have hcircle : Function.Injective Circle.toUnits := fun x y h =>
    Circle.coe_injective (by simpa [Circle.toUnits_apply] using congrArg Units.val h)
  have hchar : Function.Injective (ZMod.toCircle (N := 96)).toMonoidHom :=
    fun a b h => Multiplicative.toAdd.injective (ZMod.injective_toCircle (by simpa using h))
  have hf : Function.Injective f := hcircle.comp (hchar.comp e.injective)
  refine ⟨MulChar.ofUnitHom f, ?_, ?_⟩
  · intro x y hxy
    by_cases hx : x = 0
    · subst x
      by_contra hy
      exact (Grokking.FlatSpectrum.mulChar_ne_zero_iff _ y).mpr
        (fun h => hy h.symm) (by rw [← hxy, MulChar.map_zero])
    · have hy : y ≠ 0 := by
        rintro rfl
        exact (Grokking.FlatSpectrum.mulChar_ne_zero_iff _ x).mpr hx (by rw [hxy, MulChar.map_zero])
      have hfe : f (Units.mk0 x hx) = f (Units.mk0 y hy) := by
        apply Units.ext
        simpa only [← MulChar.ofUnitHom_coe, Units.val_mk0] using hxy
      exact congrArg Units.val (hf hfe)
  · have hval := MulChar.ofUnitHom_coe f g
    change (MulChar.ofUnitHom f) 5 = _
    rw [show (5 : ZMod 97) = ↑g from rfl, hval]
    have heg : e g = u := mulEquivOfOrderOfEq_apply_gen hgen hgen' (hg.trans hu.symm)
    simp only [f, MonoidHom.comp_apply, MulEquiv.coe_toMonoidHom, heg, Circle.toUnits_apply]
    change ((ZMod.toCircle (1 : ZMod 96) : Circle) : ℂ) = _
    rw [ZMod.toCircle_apply, show (1 : ZMod 96).val = (1 : ℕ) by decide]
    congr 1
    push_cast
    ring

/-- The nontrivial phase codes sum to zero across the 97 division tokens. -/
theorem division_character_sum_zero (χ : MulChar (ZMod 97) ℂ) (hχ : χ ≠ 1) :
    ∑ q : Fin 97, χ (q.val : ZMod 97) = 0 := by
  let e : Fin 97 ≃ ZMod 97 :=
    { toFun := fun q => (q.val : ZMod 97)
      invFun := fun z => ⟨z.val, ZMod.val_lt z⟩
      left_inv := fun q => Fin.ext (ZMod.val_natCast_of_lt q.isLt)
      right_inv := ZMod.natCast_zmod_val }
  exact (Fintype.sum_equiv e _ χ (fun _ => rfl)).trans (MulChar.sum_eq_zero_of_ne_one hχ)

end Transformer.Rotate90.CapriMicro
