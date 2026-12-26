module

public import Transformer.TwoBases.TablePrice.LeastRoom
public import Transformer.TwoBases.TablePrice.RecordedReal

/-!
# The recorded splits with real weights: leading at the seen pairs costs almost a clock

Source: `experiments/capri_milli_convergence/task.md`, hypothesis E. `RecordedReal.lean` gives a
hidden pair the weight `-9 / 20`, and so puts layers above the clock that do not lift the hidden
answers. Of a layer about which nothing is known at the hidden pairs, such weights prove less than
the weight `0` there. This file mixes the weights that the kernel has checked with even ones until
the hidden pairs have the weight `0`, up to `1 / 10000`. What is left of the extra weights is
`0.6722` of them.

* `IsFaint.times`: extra weights are seen less by a unit when they are made smaller.
* `recorded_real_least`: whatever a layer does at the hidden pairs, if its weights are real and it
  leads by `1` at the seen pairs of a recorded split, it costs more than `0.994` clocks.

Weights on the pairs alone cannot prove a whole clock (`PairWeightsLimit.lean`). Whether some layer
with real weights leads at the seen pairs for less than one clock is open.
-/

@[expose] public section

namespace Transformer.TwoBases.TablePrice

open Finset
open Transformer.TwoBases.SelfFound
open Transformer.TwoBases.TablePrice.Splits

section Scaled

variable {G : Type*} [AddCommGroup G] [Fintype G] {extra : G × G → ℝ} {norm wave overlap : ℝ}

/-- Balanced weights times a number are balanced. -/
lemma IsBalanced.times (balanced : IsBalanced extra) (factor : ℝ) :
    IsBalanced fun pair => factor * extra pair :=
  ⟨fun c => by rw [← mul_sum, balanced.1, mul_zero], fun x => by
    rw [← mul_sum, balanced.2.1, mul_zero], fun answer => by
      rw [← mul_sum, balanced.2.2, mul_zero]⟩

/-- Extra weights that a unit hardly sees are seen less when they are made smaller. -/
lemma IsFaint.times (faint : IsFaint extra norm wave overlap) {factor : ℝ} (nonneg : 0 ≤ factor) :
    IsFaint (fun pair => factor * extra pair) (factor * norm) (factor * wave)
      (factor * overlap) := by
  have pairing : ∀ left right out : G → ℂ,
      weighedPairing (fun pair => factor * extra pair) left right out =
        factor * weighedPairing extra left right out := fun left right out => by
    simp only [weighedPairing, mul_sum]
    exact sum_congr rfl fun pair _ => by push_cast; ring
  have met : ∀ left right : G → ℂ, meeting (fun pair => factor * extra pair) left right =
      fun answer => (factor : ℂ) * meeting extra left right answer := fun left right => by
    funext answer
    simp only [meeting, mul_sum]
    exact sum_congr rfl fun x _ => by push_cast; ring
  have resized : ∀ function : G → ℂ,
      size (fun x => (factor : ℂ) * function x) = factor * size function := 
    size_mul_of_norm nonneg fun _ => by rw [Complex.norm_real, Real.norm_of_nonneg nonneg]
  have scaled : ∀ {value most : ℝ}, value ≤ most → factor * value ≤ factor * most :=
    fun less => mul_le_mul_of_nonneg_left less nonneg
  refine ⟨fun left right => ?_, fun left => ?_, fun right => ?_, fun character nontrivial => ?_,
    fun character nontrivial => ?_, fun character nontrivial => ?_, fun left right => ?_⟩
  · rw [pairing, norm_mul, Complex.norm_real, Real.norm_of_nonneg nonneg, mul_assoc]
    exact scaled (faint.pairs left right)
  · rw [met, resized, mul_assoc]
    exact scaled (faint.left left)
  · rw [met, resized, mul_assoc]
    exact scaled (faint.right right)
  · rw [mul_assoc]
    refine (congrArg size (funext fun c => ?_)).trans_le ((resized _).trans_le
      (scaled (faint.left_wave character nontrivial)))
    rw [mul_sum]
    exact sum_congr rfl fun x _ => by push_cast; ring
  · rw [mul_assoc]
    refine (congrArg size (funext fun x => ?_)).trans_le ((resized _).trans_le
      (scaled (faint.right_wave character nontrivial)))
    rw [mul_sum]
    exact sum_congr rfl fun c _ => by push_cast; ring
  · rw [met, resized, mul_assoc]
    exact scaled (faint.answer_wave character nontrivial)
  · rw [met, resized, mul_assoc]
    exact scaled (faint.both left right)

end Scaled

variable {seed : Fin 10} {layer : Layer (ZMod 97)}

/-- The bound for the weights of any split that the kernel has checked, mixed with even ones. -/
lemma Certified.least {rows share : ℕ} {lists : Lists} (certified : Certified rows lists share)
    (few : share ≤ 2560) {seen : Finset (ZMod 97 × ZMod 97)} (split : seen = (hiddenOf rows)ᶜ)
    (count : #seenᶜ = 500) (leads : layer.Leads seen) (real : layer.IsReal) :
    8594 ≤ 6465 / 1000 * layer.price := by
  have : Nontrivial (ZMod 97) := ⟨0, 1, by decide⟩
  have balanced := isBalanced_extraWeight certified
  obtain ⟨-, -, -, root_lt, -⟩ := table_numbers
  have total : ∑ pair, (8684 / 9409 - 0.6722 * extraWeight rows lists pair) = 8684 := by
    have none : ∑ pair, extraWeight rows lists pair = 0 := by
      rw [Fintype.sum_prod_type]
      exact sum_eq_zero fun x _ => balanced.2.1 x
    rw [sum_sub_distrib, ← mul_sum, none, sum_const, card_univ, Fintype.card_prod, ZMod.card,
      nsmul_eq_mul]
    norm_num
  have units : ∑ pair, (8684 / 9409 - 0.6722 * extraWeight rows lists pair) * layer.lift pair ≤
      6.464 * layer.price := by
    rw [← sum_re_weighedPairing, Layer.price, mul_sum]
    exact sum_le_sum fun j _ => re_pairing_real_le odd_card (balanced.times 0.6722)
      ((isFaint_extraWeight certified few).times (factor := 0.6722) (by norm_num)) (by norm_num)
      (by norm_num) (by norm_num) (by norm_num) (by rw [cast_card_97]; norm_num) (by norm_num)
      (by rw [cast_card_97]; exact hasRoom_least) (fun x => (real j x).1) (fun c => (real j c).2.1)
      (layer.out j)
  have near := leads.weight_le_price_add (sunk := 0) (error := 1 / 10000) (by norm_num)
    (fun pair member => by linarith [weight_seen certified split member])
    (fun pair outside => by
      have h := abs_le.mp (weight_hidden certified split outside)
      rw [abs_le]
      constructor <;> linarith [h.1, h.2]) units
  rw [cast_card_97, total, count] at near
  have first := mul_le_mul_of_nonneg_right root_lt.le layer.price_nonneg
  norm_num at near
  linarith

/-- **Leading at the seen pairs alone costs almost a clock**: more than `0.994` clocks with real
weights, on each recorded split and whatever the layer does at the hidden pairs. Whether some layer
does it for less than one clock is not said, and weights on the pairs alone cannot exclude it
(`pair_weights_below_clock`). -/
theorem recorded_real_least (leads : layer.Leads (recordedSeen seed)) (real : layer.IsReal) :
    994 / 1000 * (realClockLayer (ZMod 97)).price < layer.price := by
  obtain ⟨rows, share, lists, split, few, certified⟩ := exists_weights seed
  linarith [certified.least few split (recorded_spread seed).1 leads real, price_realClock_lt]

/-- The witness: the clock with real weights. -/
example := recorded_real_least (leads_realClockLayer (recordedSeen 4)) isReal_realClockLayer

end Transformer.TwoBases.TablePrice
