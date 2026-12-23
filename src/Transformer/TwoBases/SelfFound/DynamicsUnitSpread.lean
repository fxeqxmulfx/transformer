module

public import Transformer.TwoBases.SelfFound.DynamicsUnitCritical

/-!
# A critical unit spreads evenly over a set of characters

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the loss `unitLoss` of one unit on the plain labels.

`unit_critical_spread`: let the three functions of a critical unit be nonzero. Then there is a set
of characters such that each function is a sum over this set, with coefficients of one size, and the
product of the three coefficients is the same positive number for every character of the set. If the
set has two characters or more, the unit is a strict saddle. `unit_critical_spread_named` says the
same when the characters have names of another kind, for the waves and the Dirichlet characters.

The other critical points have a function that is zero. With weight decay only the empty unit is of
this kind (`eq_zero_of_silent`), and without decay every other one is a strict saddle too
(`isStrictSaddle_of_silent`).
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open Transformer.Landscape.SaddleAvoidance

variable {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G]

/-- **A critical unit with three nonzero functions spreads evenly over a set of characters**, and it
is a strict saddle when the set has two characters or more. -/
theorem unit_critical_spread (turn : G ≃+ G) {decay : ℝ} (decay_nonneg : 0 ≤ decay)
    {weights : RoleWeights G} (critical : gradient (unitLoss turn decay) weights = 0)
    (writes : ∀ role, ∃ element, weights (role, element) ≠ 0) :
    ∃ characters : Finset (AddChar G ℂ), characters.Nonempty ∧
      ∃ (scale : Fin 3 → AddChar G ℂ → ℂ) (height : Fin 3 → ℝ) (amount : ℝ), 0 < amount ∧
        (∀ role element, weights (role, element) =
          ∑ character ∈ characters, scale role character * character (roleTurn turn role element)) ∧
        (∀ role, 0 < height role ∧
          ∀ character ∈ characters, ‖scale role character‖ = height role) ∧
        (∀ character ∈ characters,
          scale 0 character * scale 1 character * scale 2 character = amount) ∧
        (2 ≤ characters.card → IsStrictSaddle (unitLoss turn decay) weights) := by
  have hsame := unitLoss_eq_modeLoss turn decay
  have hcritical := (gradient_rotation_eq_zero_iff (differentiable_modeLoss _ decay) hsame
    weights).1 critical
  rw [amountsEquiv_apply] at hcritical
  have hroot := sqrt_card_pos (G := G)
  have hsize : ∀ role, 0 < roleSquare (amounts turn weights) role := fun role => by
    rw [roleSquare_amounts]
    obtain ⟨element, helement⟩ := writes role
    exact (pow_pos (norm_pos_iff.2 helement) 2).trans_le
      (sq_norm_le_roleSquare weights role element)
  have halive : ∃ character, modeProduct (amounts turn weights) character ≠ 0 := by
    by_contra h
    push Not at h
    refine (hsize 0).ne' ((roleSquare_eq_zero_iff _ 0).2 fun character => ?_)
    have h1 := (critical_product hroot hcritical 0 character).2
    rw [h character, Complex.zero_re, mul_zero] at h1
    have h2 : 0 < roleRate decay (amounts turn weights) 0 :=
      add_pos_of_pos_of_nonneg (mul_pos (hsize _) (hsize _)) decay_nonneg
    simpa [h2.ne'] using h1
  obtain ⟨amount, hamount, height, hheight, hall⟩ :=
    critical_spread hroot decay_nonneg hcritical halive
  set root := √(Fintype.card G : ℝ) with hrootdef
  have hroot' : (root : ℂ) ≠ 0 := by exact_mod_cast hroot.ne'
  have hmember : ∀ character, character ∈ univ.filter
      (fun character => modeProduct (amounts turn weights) character ≠ 0) ↔
        modeProduct (amounts turn weights) character ≠ 0 := by simp
  have hinside : ∀ character, modeProduct (amounts turn weights) character ≠ 0 →
      modeProduct (amounts turn weights) character = amount ∧
        ∀ role, ‖amounts turn weights (role, character)‖ = height role := fun character h =>
    (hall character).resolve_right fun hzero => h (by simp [modeProduct, hzero])
  refine ⟨univ.filter fun character => modeProduct (amounts turn weights) character ≠ 0, ?_,
    fun role character => (root : ℂ)⁻¹ * amounts turn weights (role, character),
    fun role => root⁻¹ * height role, root⁻¹ ^ 3 * amount, by positivity, fun role element => ?_,
    fun role => ⟨mul_pos (inv_pos.2 hroot) (hheight role), fun character h => ?_⟩,
    fun character h => ?_, fun h => ?_⟩
  · obtain ⟨character, h⟩ := halive
    exact ⟨character, (hmember character).2 h⟩
  · rw [eq_sum_amounts turn weights role element, Finset.mul_sum]
    refine (Finset.sum_subset_zero_on_sdiff (Finset.filter_subset _ _) (fun character h => ?_)
      fun character _ => by ring).symm
    have hzero : modeProduct (amounts turn weights) character = 0 := by
      by_contra hne
      exact (Finset.mem_sdiff.1 h).2 ((hmember character).2 hne)
    rcases hall character with hone | hone
    · rw [hzero] at hone
      exact absurd hone.1 (by exact_mod_cast hamount.ne)
    · rw [hone role, mul_zero, mul_zero]
  · rw [norm_mul, norm_inv, Complex.norm_real, Real.norm_eq_abs, abs_of_pos hroot,
      (hinside character ((hmember character).1 h)).2 role]
  · have h1 := (hinside character ((hmember character).1 h)).1
    rw [modeProduct] at h1
    push_cast
    linear_combination (root : ℂ)⁻¹ ^ 3 * h1
  · obtain ⟨first, hfirst, second, hsecond, hdifferent⟩ := Finset.one_lt_card.1 h
    exact isStrictSaddle_rotation (analyticOnNhd_modeLoss _ decay).contDiff hsame
      (isStrictSaddle_of_two hroot decay_nonneg hcritical hdifferent
        ((hmember first).1 hfirst) ((hmember second).1 hsecond))

example := unit_critical_spread (AddEquiv.refl (ZMod 97)) le_rfl
  (weights := characterUnit (AddEquiv.refl (ZMod 97)) 1 ![1 / Fintype.card (ZMod 97), 1, 1])
  (by rw [gradient, ((carries_plain (AddEquiv.refl (ZMod 97)) 1).isLocalMin
    le_rfl).fderiv_eq_zero, map_zero])
  fun role => ⟨0, by
    rw [(carries_plain (AddEquiv.refl (ZMod 97)) 1).eq_mul role 0]
    fin_cases role <;> simp⟩

/-- `unit_critical_spread` for characters that are listed by names, such as the frequencies of the
waves. -/
theorem unit_critical_spread_named {label : Type*} (name : label ≃ AddChar G ℂ) (turn : G ≃+ G)
    {decay : ℝ} (decay_nonneg : 0 ≤ decay) {weights : RoleWeights G}
    (critical : gradient (unitLoss turn decay) weights = 0)
    (writes : ∀ role, ∃ element, weights (role, element) ≠ 0) :
    ∃ labels : Finset label, labels.Nonempty ∧
      ∃ (scale : Fin 3 → label → ℂ) (height : Fin 3 → ℝ) (amount : ℝ), 0 < amount ∧
        (∀ role element, weights (role, element) =
          ∑ label ∈ labels, scale role label * name label (roleTurn turn role element)) ∧
        (∀ role, 0 < height role ∧ ∀ label ∈ labels, ‖scale role label‖ = height role) ∧
        (∀ label ∈ labels, scale 0 label * scale 1 label * scale 2 label = amount) ∧
        (2 ≤ labels.card → IsStrictSaddle (unitLoss turn decay) weights) := by
  obtain ⟨characters, ⟨character, hcharacter⟩, scale, height, amount, hamount, hsum, hheight,
    hproduct, hsaddle⟩ := unit_critical_spread turn decay_nonneg critical writes
  have hmember : ∀ label, label ∈ characters.map name.symm.toEmbedding ↔
      name label ∈ characters := fun label => by simp [Finset.mem_map_equiv]
  refine ⟨characters.map name.symm.toEmbedding,
    ⟨name.symm character, (hmember _).2 (by simpa using hcharacter)⟩,
    fun role label => scale role (name label), height, amount, hamount, fun role element => ?_,
    fun role => ⟨(hheight role).1, fun label h => (hheight role).2 _ ((hmember label).1 h)⟩,
    fun label h => hproduct _ ((hmember label).1 h), fun h => hsaddle (by simpa using h)⟩
  rw [hsum role element, Finset.sum_map]
  simp

example := unit_critical_spread_named (Equiv.refl _) (AddEquiv.refl (ZMod 97)) le_rfl
  (weights := characterUnit (AddEquiv.refl (ZMod 97)) 1 ![1 / Fintype.card (ZMod 97), 1, 1])
  (by rw [gradient, ((carries_plain (AddEquiv.refl (ZMod 97)) 1).isLocalMin
    le_rfl).fderiv_eq_zero, map_zero])
  fun role => ⟨0, by
    rw [(carries_plain (AddEquiv.refl (ZMod 97)) 1).eq_mul role 0]
    fin_cases role <;> simp⟩

end Transformer.TwoBases.SelfFound
