module

public import Transformer.TwoBases.Roads
public import Transformer.TwoBases.TablePrice.Decay
public import Transformer.TwoBases.TablePrice.Transform

/-!
# A layer taken apart into its waves

Source: `experiments/capri_milli_mixed/README.md`, § *Weight decay and the hidden pairs*. The runs are
trained on leads, by the cross-entropy, and the question is which layer of product units has the least
weight decay then. This file has the one step that answers it when every pair is seen.

Write each of the three functions of a unit as a sum of waves, the characters of `G`. Then make a unit of
its own for each wave: it has the part of the first function at this wave, that of the second and that of
the third. The products of parts at different waves are left out.

* `decay_byWaves`: **the weight decay stays what it was**, by Parseval's identity.
* `scores_byWaves`: **the scores become their mean over all moves** `(x, c, q) ↦ (x + i, c + j, q + i + j)`,
  that is the clock part of `Roads`, which is a function of `q - x - c`.

So every layer has a clock beside it with the same weight decay, whose score at each distance from the answer
is the mean of the scores of the layer at this distance, over all pairs. `AllSeen` has what follows.

The weights are complex and the new layer has `|G|` times as many units. With real weights the parts at a
wave are not real, and the step is not available.
-/

@[expose] public section

namespace Transformer.TwoBases.LeadsByDecay

open Finset
open scoped ComplexConjugate
open Transformer.TwoBases.SelfFound
open Transformer.TwoBases.TablePrice

variable {G : Type*} [AddCommGroup G] [Fintype G]

/-- The transform of a function that is moved. -/
lemma transform_add_right (function : G → ℂ) (shift : G) (character : AddChar G ℂ) :
    transform (fun x => function (x + shift)) character =
      conj (character shift) * transform function character := by
  rw [transform, transform, mul_sum, ← Equiv.sum_comp (Equiv.addRight shift) fun x =>
    conj (character shift) * (function x * character x)]
  refine sum_congr rfl fun x _ => ?_
  have one : conj (character shift) * character shift = 1 := by
    rw [Complex.conj_mul', AddChar.norm_apply, Complex.ofReal_one, one_pow]
  rw [Equiv.coe_addRight, AddChar.map_add_eq_mul]
  linear_combination -(function (x + shift) * character x) * one

/-- **A unit summed over all pairs, at one distance from the answer**, is a sum of waves of this
distance. -/
lemma sum_unit_at_distance (left right out : G → ℂ) (distance : G) :
    Fintype.card G * ∑ x, ∑ c, left x * right c * out (distance + x + c) =
      ∑ character : AddChar G ℂ, transform left character * transform right character *
        transform out (-character) * character distance := by
  have h := card_mul_weighedPairing_one left right fun q => out (q + distance)
  simp only [transform_add_right, AddChar.neg_apply, AddChar.map_neg_eq_conj, Complex.conj_conj] at h
  calc _ = (Fintype.card G : ℂ) *
        weighedPairing (fun _ => 1) left right fun q => out (q + distance) := by
        rw [weighedPairing, Fintype.sum_prod_type]
        congr 1
        refine sum_congr rfl fun x _ => sum_congr rfl fun c _ => ?_
        rw [show distance + x + c = x + c + distance by abel]
        push_cast
        ring
    _ = _ := h.trans (sum_congr rfl fun character _ => by ring)

/-- **The layer taken apart into its waves**: a unit for each unit and each character. -/
noncomputable def byWaves (layer : Layer G) : Layer G :=
  .ofUnits (k := Fin layer.width × AddChar G ℂ)
    (fun part x => (Fintype.card G : ℂ)⁻¹ * transform (layer.left part.1) part.2 * conj (part.2 x))
    (fun part c => (Fintype.card G : ℂ)⁻¹ * transform (layer.right part.1) part.2 * conj (part.2 c))
    fun part q => (Fintype.card G : ℂ)⁻¹ * transform (layer.out part.1) (-part.2) * part.2 q

omit [AddCommGroup G] in
/-- The square of the size of a multiple of a wave. -/
lemma size_sq_of_norm_one {wave : G → ℂ} (one : ∀ x, ‖wave x‖ = 1) (factor : ℂ) :
    size (fun x => factor * wave x) ^ 2 = Fintype.card G * ‖factor‖ ^ 2 := by
  simp [size_sq_eq_sum, one]

/-- **Taken apart into its waves a layer keeps its weight decay.** -/
theorem decay_byWaves (layer : Layer G) : (byWaves layer).decay = layer.decay := by
  have card_ne : (Fintype.card G : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  have parts (function : G → ℂ) :
      ∑ character : AddChar G ℂ, (Fintype.card G : ℝ) *
        ‖(Fintype.card G : ℂ)⁻¹ * transform function character‖ ^ 2 = size function ^ 2 := by
    simp only [norm_mul, norm_inv, Complex.norm_natCast, mul_pow, ← mul_sum, sum_norm_sq_transform]
    field_simp
  have turned (function : G → ℂ) :
      ∑ character : AddChar G ℂ, (Fintype.card G : ℝ) *
        ‖(Fintype.card G : ℂ)⁻¹ * transform function (-character)‖ ^ 2 = size function ^ 2 := by
    rw [← parts function]
    exact Equiv.sum_comp (Equiv.neg (AddChar G ℂ)) fun character => (Fintype.card G : ℝ) *
      ‖(Fintype.card G : ℂ)⁻¹ * transform function character‖ ^ 2
  rw [byWaves, Layer.decay_ofUnits, weightDecay, Fintype.sum_prod_type, Layer.decay, weightDecay]
  refine sum_congr rfl fun j _ => ?_
  simp only [size_sq_of_norm_one (fun x => (RCLike.norm_conj _).trans (AddChar.norm_apply _ x)),
    size_sq_of_norm_one (AddChar.norm_apply _), sum_add_distrib, parts, turned]

/-- **Taken apart into its waves a layer has as score the mean over all pairs**, at each distance of the
candidate from the answer. -/
theorem scores_byWaves (layer : Layer G) (x c q : G) : (byWaves layer).scores x c q =
    (∑ i, ∑ j, layer.scores i j (q - x - c + i + j)) / (Fintype.card G : ℂ) ^ 2 := by
  have card_ne : (Fintype.card G : ℂ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  have waves (unit : Fin layer.width) : ∑ character : AddChar G ℂ,
      (Fintype.card G : ℂ)⁻¹ * transform (layer.left unit) character * conj (character x) *
        ((Fintype.card G : ℂ)⁻¹ * transform (layer.right unit) character * conj (character c)) *
        ((Fintype.card G : ℂ)⁻¹ * transform (layer.out unit) (-character) * character q) =
      (∑ i, ∑ j, layer.left unit i * layer.right unit j * layer.out unit (q - x - c + i + j)) /
        (Fintype.card G : ℂ) ^ 2 := by
    have h := sum_unit_at_distance (layer.left unit) (layer.right unit) (layer.out unit) (q - x - c)
    rw [eq_div_iff (pow_ne_zero 2 card_ne), sum_mul]
    refine mul_left_cancel₀ card_ne (Eq.trans ?_ h.symm)
    rw [mul_sum]
    refine sum_congr rfl fun character _ => ?_
    rw [sub_eq_add_neg, sub_eq_add_neg, AddChar.map_add_eq_mul, AddChar.map_add_eq_mul,
      AddChar.map_neg_eq_conj, AddChar.map_neg_eq_conj]
    field_simp
  rw [byWaves, Layer.scores_ofUnits, Fintype.sum_prod_type]
  simp only [waves, ← sum_div]
  congr 1
  simp only [Layer.scores, unitScores]
  rw [sum_comm]
  refine sum_congr rfl fun i _ => ?_
  rw [sum_comm]

/-- What it becomes is a clock. -/
theorem isClock_byWaves (layer : Layer G) : (byWaves layer).IsClock :=
  ⟨fun distance => (∑ i, ∑ j, layer.scores i j (distance + i + j)) / (Fintype.card G : ℂ) ^ 2,
    scores_byWaves layer⟩

/-- The real parts of its scores are the clock part of those of the layer. -/
theorem re_scores_byWaves (layer : Layer G) (x c q : G) : ((byWaves layer).scores x c q).re =
    clockPart (fun x c q => (layer.scores x c q).re) x c q := by
  rw [scores_byWaves, clockPart_eq, ← Complex.ofReal_natCast, ← Complex.ofReal_pow,
    Complex.div_ofReal_re, Complex.re_sum]
  simp only [Complex.re_sum]

/-- The table of all pairs, one unit for each: taken apart it is the clock of all waves, with the weight
decay of the table. -/
example : (byWaves (tableLayer (univ : Finset (ZMod 5 × ZMod 5)))).IsClock ∧
    (byWaves (tableLayer (univ : Finset (ZMod 5 × ZMod 5)))).decay =
      (tableLayer (univ : Finset (ZMod 5 × ZMod 5))).decay :=
  ⟨isClock_byWaves _, decay_byWaves _⟩

end Transformer.TwoBases.LeadsByDecay
