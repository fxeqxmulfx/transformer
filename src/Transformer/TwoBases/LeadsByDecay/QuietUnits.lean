module

public import Transformer.TwoBases.LeadsByDecay.Hidden

/-!
# Quiet units are dear

Source: `experiments/capri_milli_mixed/README.md`, § *Weight decay and the hidden pairs*, for leads with pairs hidden.
`HiddenPairs.Margin` has a bound with pairs hidden for the sum over the units of the product of their three sizes, in
place of the weight decay. A unit whose product is `t` has a weight decay of at least `3 t ^ (2/3)`, that is `3 t ^
(-1/3)` for each part of this product. So a bound for the weight decay follows when no unit is too loud.

* `price_le_of_loudest`: when no unit has a larger product than `loudest`, the weight decay is at least
  `3 / loudest ^ (1/3)` times the sum of the products.
* `le_decay_of_balanced`: **then a layer that leads by `1` at the seen pairs has a weight decay of at least
  `3 √|G| (|G| - 1) / loudest ^ (1/3)`**, if these pairs carry weights as in `HiddenPairs`.
* `exists_quiet_clock`: the clock of all waves but the constant one, all equally loud, has units with the product
  `√|G|` and attains it.

`QuietRecorded` has this for the hidden pairs of the recorded runs.

**What it does not say.** Anything of layers with louder units, and the cheapest ones have them: few loud waves cost
less than many quiet ones (`LeastClock`).
-/

@[expose] public section

namespace Transformer.TwoBases.LeadsByDecay

open Finset
open scoped ComplexConjugate
open Transformer.TwoBases.HiddenPairs
open Transformer.TwoBases.SelfFound
open Transformer.TwoBases.TablePrice

/-- **Quiet units are dear**: what a layer pays for the sum of the products of its sizes. -/
theorem price_le_of_loudest {G : Type*} [Fintype G] {layer : Layer G} {loudest : ℝ} (nonneg : 0 ≤ loudest)
    (quiet : ∀ unit, layer.unitPrice unit ≤ loudest) :
    3 * layer.price ≤ loudest ^ (1 / 3 : ℝ) * layer.decay := by
  have unit (unit : Fin layer.width) :
      layer.unitPrice unit ≤ loudest ^ (1 / 3 : ℝ) * layer.unitPrice unit ^ (2 / 3 : ℝ) := by
    have positive := layer.unitPrice_nonneg unit
    calc layer.unitPrice unit = layer.unitPrice unit ^ (1 / 3 : ℝ) * layer.unitPrice unit ^ (2 / 3 : ℝ) := by
          rw [← Real.rpow_add_of_nonneg positive (by norm_num) (by norm_num)]
          norm_num
      _ ≤ _ := by gcongr; exact quiet unit
  have total : layer.price ≤ loudest ^ (1 / 3 : ℝ) * layer.rootSum := by
    rw [Layer.rootSum, mul_sum]
    exact sum_le_sum fun j _ => unit j
  have root : 0 ≤ loudest ^ (1 / 3 : ℝ) := Real.rpow_nonneg nonneg _
  linarith [mul_le_mul_of_nonneg_left layer.rootSum_le_decay root]

/-- Leads in the words of `HiddenPairs.Margin`. -/
lemma one_le_lead {G : Type*} [AddCommGroup G] {seen : Finset (G × G)} {layer : Layer G} (leads : layer.Leads seen)
    (x c : G) (member : (x, c) ∈ seen) (q : G) (wrong : q ≠ x + c) :
    1 ≤ lead layer.left layer.right layer.out x c q := by
  rw [lead, Complex.sub_re]
  have h := leads (x, c) member q wrong
  simp only [Layer.scores] at h
  linarith

/-- **The clock of all waves but the constant one**, all as loud as each other. -/
theorem exists_quiet_clock (G : Type*) [AddCommGroup G] [Fintype G] [DecidableEq G] : ∃ clock : Layer G,
    clock.IsClock ∧ clock.Leads univ ∧ (∀ unit, clock.unitPrice unit = √(Fintype.card G : ℝ)) ∧
      clock.decay = 3 * (Fintype.card G - 1) * (Fintype.card G : ℝ) ^ (1 / 3 : ℝ) := by
  classical
  have card_pos : (0 : ℝ) < Fintype.card G := Nat.cast_pos.mpr Fintype.card_pos
  set factor : ℝ := ((Fintype.card G : ℝ) ^ (1 / 3 : ℝ))⁻¹ with factor_def
  have factor_nonneg : 0 ≤ factor := by positivity
  have cube : factor ^ 3 = (Fintype.card G : ℝ)⁻¹ := by rw [factor_def, inv_pow, rpow_third_cube card_pos.le]
  set clock : Layer G := .ofUnits (k := {wave : AddChar G ℂ // wave ≠ 0}) (fun wave x => (factor : ℂ) * conj (wave.1 x))
    (fun wave c => (factor : ℂ) * conj (wave.1 c)) fun wave q => (factor : ℂ) * wave.1 q with clock_def
  have value (x c q : G) : clock.scores x c q =
      (if q - x - c = 0 then 1 else 0) - ((Fintype.card G : ℝ)⁻¹ : ℝ) := by
    have all := AddChar.sum_apply_eq_ite (q - x - c)
    rw [← Fintype.sum_subtype_add_sum_subtype (· ≠ (0 : AddChar G ℂ))] at all
    have constant : ∑ wave : {wave : AddChar G ℂ // ¬ wave ≠ 0}, wave.1 (q - x - c) = 1 := by
      rw [Fintype.sum_eq_single ⟨0, not_not.mpr rfl⟩ fun wave other =>
        absurd (Subtype.ext (not_not.mp wave.2)) other, AddChar.zero_apply]
    have unit (wave : {wave : AddChar G ℂ // wave ≠ 0}) : (factor : ℂ) * conj (wave.1 x) *
        ((factor : ℂ) * conj (wave.1 c)) * ((factor : ℂ) * wave.1 q) =
          ((factor ^ 3 : ℝ) : ℂ) * wave.1 (q - x - c) := by
      rw [sub_eq_add_neg, sub_eq_add_neg, AddChar.map_add_eq_mul, AddChar.map_add_eq_mul,
        AddChar.map_neg_eq_conj, AddChar.map_neg_eq_conj]
      push_cast
      ring
    have card_ne : (Fintype.card G : ℂ) ≠ 0 := by exact_mod_cast card_pos.ne'
    rw [clock_def, Layer.scores_ofUnits, sum_congr rfl fun wave _ => unit wave, ← mul_sum,
      eq_sub_of_add_eq all, constant, cube]
    push_cast
    split_ifs <;> field_simp
    ring
  have wave_size (wave : AddChar G ℂ) : size (fun x => (factor : ℂ) * wave x) = factor * √(Fintype.card G : ℝ) ∧
      size (fun x => (factor : ℂ) * conj (wave x)) = factor * √(Fintype.card G : ℝ) := by
    rw [Layer.smul_size _ factor_nonneg, Layer.smul_size _ factor_nonneg]
    simp [size]
  have square := Real.sq_sqrt card_pos.le
  refine ⟨clock, ⟨fun distance => (if distance = 0 then 1 else 0) - ((Fintype.card G : ℝ)⁻¹ : ℝ), value⟩,
    fun pair _ answer wrong => ?_, fun unit => ?_, ?_⟩
  · rw [value, value, ite_eq_right fun zero => wrong (sub_sub_eq_zero.mp zero),
      ite_eq_left (sub_sub_eq_zero.mpr rfl), Complex.sub_re, Complex.sub_re, Complex.zero_re, Complex.one_re]
    linarith
  · refine Eq.trans (congrArg₂ (· * ·) (congrArg₂ (· * ·) (wave_size _).2 (wave_size _).2) (wave_size _).1) ?_
    calc _ = factor ^ 3 * √(Fintype.card G : ℝ) ^ 2 * √(Fintype.card G : ℝ) := by ring
      _ = _ := by rw [cube, square, inv_mul_cancel₀ card_pos.ne', one_mul]
  · rw [clock_def, Layer.decay_ofUnits, weightDecay]
    simp only [wave_size, sum_const, card_univ, nsmul_eq_mul, mul_pow, square]
    have count : Fintype.card {wave : AddChar G ℂ // wave ≠ 0} = Fintype.card G - 1 := by
      rw [Fintype.card_subtype_compl, Fintype.card_subtype_eq, AddChar.card_eq]
    have power : factor ^ 2 * Fintype.card G = (Fintype.card G : ℝ) ^ (1 / 3 : ℝ) := by
      have root : 0 < (Fintype.card G : ℝ) ^ (1 / 3 : ℝ) := by positivity
      nth_rw 1 [← rpow_third_cube card_pos.le]
      rw [factor_def]
      field_simp
    rw [count, Nat.cast_sub Fintype.card_pos, Nat.cast_one, power]
    ring

/-- **What leads at the seen pairs cost if no unit is louder than `loudest`**, by the product of its three sizes. The
seen pairs carry weights that are balanced, steady and not negative. The weights of the layer are complex, and its
width is any. -/
theorem le_decay_of_balanced {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G] {seen : Finset (G × G)}
    {weight : G → G → ℝ} {spread : ℝ} (balanced : Balanced seen weight) (nonneg : ∀ x c, 0 ≤ weight x c)
    (spread_nonneg : 0 ≤ spread) (small : spread ^ 2 + 2 * spread ≤ 1) (steady : Steady spread weight)
    {layer : Layer G} (leads : layer.Leads seen) {loudest : ℝ} (loudest_nonneg : 0 ≤ loudest)
    (quiet : ∀ unit, layer.unitPrice unit ≤ loudest) :
    3 * (√(Fintype.card G) * (Fintype.card G - 1)) ≤ loudest ^ (1 / 3 : ℝ) * layer.decay := by
  have cost := margin_mul_le_cost (margin := 1) balanced nonneg spread_nonneg small steady (one_le_lead leads)
  rw [one_mul] at cost
  exact (mul_le_mul_of_nonneg_left cost (by norm_num)).trans (price_le_of_loudest loudest_nonneg quiet)

/-- With every pair modulo 5 seen the clock of the four waves attains the bound. -/
example : ∃ clock : Layer (ZMod 5), 3 * (√(Fintype.card (ZMod 5)) * (Fintype.card (ZMod 5) - 1)) ≤
    √(Fintype.card (ZMod 5) : ℝ) ^ (1 / 3 : ℝ) * clock.decay ∧
      3 * clock.price ≤ √(Fintype.card (ZMod 5) : ℝ) ^ (1 / 3 : ℝ) * clock.decay := by
  obtain ⟨clock, -, leads, price, -⟩ := exists_quiet_clock (ZMod 5)
  exact ⟨clock, le_decay_of_balanced balanced_one (fun _ _ => zero_le_one) le_rfl (by norm_num) steady_one leads
    (Real.sqrt_nonneg _) fun unit => (price unit).le,
    price_le_of_loudest (Real.sqrt_nonneg _) fun unit => (price unit).le⟩

end Transformer.TwoBases.LeadsByDecay
