module

public import Transformer.TwoBases.LeadsByDecay.LeastLayer
public import Transformer.TwoBases.LeadsByDecay.Seven

/-!
# A layer that is cheaper than every clock, and wrong at the hidden pair

Source: `experiments/capri_milli_mixed/README.md`, § *Weight decay and the hidden pairs*. The runs have real
weights, are asked for leads, and pay for their weights. Is a clock the cheapest that they can do, so that the
hidden pairs come out right?

Not modulo 7. `sevenWrong` is a layer of six units with real weights, numbers with the denominator 500. Unit `k`
is `reading (k x) · reading (k c) · writing (k q)`: the same three functions, stretched by `k = 1, …, 6`.

* `leads_sevenWrong`: it leads by `1` at every pair modulo 7 but `(0, 0)`.
* `sevenWrong_wrong`: at `(0, 0)` **every wrong answer leads the right one** by more than `1`.
* `decay_sevenWrong`: its weight decay is `49.545312`.
* `real_clock_beaten`: **every clock with real weights that leads at some pair has more**, by `Seven` at least
  `49.66`. The hidden pair may be any, for the layer can be moved (`movedTo`).
* `exists_least_real_not_clock`: so a layer of least weight decay among the layers with real weights that lead at
  the 48 seen pairs, and there is one, is not a clock.

Where it comes from: the search of `experiments/capri_milli_convergence/leads_by_decay` for the least weight
decay with real weights ends at `49.472804`, at a layer of this shape, and the numbers here are rounded.

**What it does not say.** That the layer of least weight decay is itself wrong at the hidden pair, or that the one
here has less than every layer that is right there. It is compared with clocks only. In the search the layers that
were asked not to be wrong at `(0, 0)` had no less than the `49.66` of the clock, and no proof is given. Nor does it
say that something like this happens modulo 97. At the orders 11, 13, 17, 19, 23 and 31, with a twentieth of the
pairs hidden at random, the cheapest layers with real weights that the search found were clocks. Modulo 97 its
starts at random real weights did not come to rest, so they say nothing of the cheapest layer. With complex weights
and this pair hidden it found none cheaper than the clock modulo 7 either; with 12 pairs hidden there is one
(`OtherGroup`). And nothing is said of where training ends.
-/

@[expose] public section

namespace Transformer.TwoBases.LeadsByDecay

open Finset
open Transformer.TwoBases.SelfFound
open Transformer.TwoBases.TablePrice

/-- What the units read, in five hundredths. -/
def reading : ZMod 7 → ℤ := ![320, 387, 358, 59, -284, -413, -231]

/-- What they write, in five hundredths. -/
def writing : ZMod 7 → ℤ := ![-254, 125, 411, 387, 72, -297, -442]

/-- The stretch of a unit. -/
def stretch (unit : Fin 6) : ZMod 7 := (unit : ℕ) + 1

/-- The scores, in units of `500 ^ (-3)`. -/
def sevenScore (x c q : ZMod 7) : ℤ :=
  ∑ unit, reading (stretch unit * x) * reading (stretch unit * c) * writing (stretch unit * q)

/-- **A layer of six units with real weights**, wrong at `(0, 0)`. -/
noncomputable def sevenWrong : Layer (ZMod 7) where
  width := 6
  left unit x := ((reading (stretch unit * x) / 500 : ℝ) : ℂ)
  right unit c := ((reading (stretch unit * c) / 500 : ℝ) : ℂ)
  out unit q := ((writing (stretch unit * q) / 500 : ℝ) : ℂ)

lemma isReal_sevenWrong : sevenWrong.IsReal := fun _ _ =>
  ⟨Complex.ofReal_im _, Complex.ofReal_im _, Complex.ofReal_im _⟩

lemma scores_sevenWrong (x c q : ZMod 7) :
    (sevenWrong.scores x c q).re = (sevenScore x c q : ℝ) / 500 ^ 3 := by
  have value : sevenWrong.scores x c q = (((sevenScore x c q : ℝ) / 500 ^ 3 : ℝ) : ℂ) := by
    rw [Layer.scores, unitScores, sevenScore]
    push_cast
    rw [sum_div]
    refine sum_congr rfl fun unit _ => ?_
    simp only [sevenWrong]
    push_cast
    ring
  rw [value, Complex.ofReal_re]

/-- The leads, in integers. -/
lemma sevenScore_leads : ∀ x c q : ZMod 7, (x, c) ≠ (0, 0) → q ≠ x + c →
    sevenScore x c q + 500 ^ 3 ≤ sevenScore x c (x + c) := by
  decide +kernel

/-- **It leads by `1` at every pair but one.** -/
theorem leads_sevenWrong : sevenWrong.Leads {(0, 0)}ᶜ := fun pair seen answer wrong => by
  have h := sevenScore_leads pair.1 pair.2 answer (by simpa using seen) wrong
  have cast : (sevenScore pair.1 pair.2 answer : ℝ) + 500 ^ 3 ≤ sevenScore pair.1 pair.2 (pair.1 + pair.2) := by
    exact_mod_cast h
  rw [scores_sevenWrong, scores_sevenWrong, div_add_one (by norm_num)]
  exact div_le_div_of_nonneg_right cast (by norm_num)

/-- **At the hidden pair every wrong answer leads the right one** by more than `1`. -/
theorem sevenWrong_wrong : ∀ answer : ZMod 7, answer ≠ 0 →
    (sevenWrong.scores 0 0 0).re + 1 < (sevenWrong.scores 0 0 answer).re := by
  have table : ∀ answer : ZMod 7, answer ≠ 0 → sevenScore 0 0 0 + 500 ^ 3 < sevenScore 0 0 answer := by
    decide +kernel
  intro answer wrong
  have cast : (sevenScore 0 0 0 : ℝ) + 500 ^ 3 < sevenScore 0 0 answer := by exact_mod_cast table answer wrong
  rw [scores_sevenWrong, scores_sevenWrong, div_add_one (by norm_num)]
  exact div_lt_div_of_pos_right cast (by norm_num)

/-- What it costs. -/
theorem decay_sevenWrong : sevenWrong.decay = 49.545312 := by
  have squares : ∀ unit : Fin 6, ∑ x : ZMod 7, reading (stretch unit * x) ^ 2 = 688400 ∧
      ∑ x : ZMod 7, writing (stretch unit * x) ^ 2 = 687588 := by decide +kernel
  have part (function : ZMod 7 → ℤ) (unit : Fin 6) (total : ℤ)
      (sum : ∑ x : ZMod 7, function (stretch unit * x) ^ 2 = total) :
      ∑ x : ZMod 7, ‖((function (stretch unit * x) / 500 : ℝ) : ℂ)‖ ^ 2 = total / 250000 := by
    rw [← sum, Int.cast_sum, sum_div]
    refine sum_congr rfl fun x _ => ?_
    rw [Complex.norm_real, Real.norm_eq_abs, sq_abs]
    push_cast
    ring
  have unit_decay (unit : Fin 6) := And.intro (part reading unit _ (squares unit).1)
    (part writing unit _ (squares unit).2)
  simp only [Layer.decay, weightDecay, size_sq_eq_sum]
  change ∑ unit : Fin 6, (∑ x : ZMod 7, ‖((reading (stretch unit * x) / 500 : ℝ) : ℂ)‖ ^ 2 +
    ∑ x : ZMod 7, ‖((reading (stretch unit * x) / 500 : ℝ) : ℂ)‖ ^ 2 +
    ∑ x : ZMod 7, ‖((writing (stretch unit * x) / 500 : ℝ) : ℂ)‖ ^ 2) = _
  rw [sum_congr rfl fun unit _ => by rw [(unit_decay unit).1, (unit_decay unit).2], sum_const, card_univ,
    Fintype.card_fin]
  norm_num

section Moved

variable {G : Type*} [AddCommGroup G]

/-- The layer with its pairs moved: what it did at `(0, 0)` it does at `pair`. -/
def movedTo (layer : Layer G) (pair : G × G) : Layer G where
  width := layer.width
  left unit x := layer.left unit (x - pair.1)
  right unit c := layer.right unit (c - pair.2)
  out unit q := layer.out unit (q - pair.1 - pair.2)

lemma scores_movedTo (layer : Layer G) (pair : G × G) (x c q : G) : (movedTo layer pair).scores x c q =
    layer.scores (x - pair.1) (c - pair.2) (q - pair.1 - pair.2) := rfl

lemma decay_movedTo [Fintype G] (layer : Layer G) (pair : G × G) :
    (movedTo layer pair).decay = layer.decay := by
  have moved (function : G → ℂ) (shift : G) : size (fun x => function (x - shift)) = size function := by
    rw [size, size, ← (Equiv.subRight shift).sum_comp fun x => ‖function x‖ ^ 2]
    rfl
  simp only [Layer.decay, weightDecay, movedTo, sub_sub, moved]
  rfl

end Moved

variable (pair : ZMod 7 × ZMod 7)

lemma isReal_movedTo_sevenWrong : (movedTo sevenWrong pair).IsReal := fun unit _ =>
  ⟨(isReal_sevenWrong unit _).1, (isReal_sevenWrong unit _).2.1, (isReal_sevenWrong unit _).2.2⟩

/-- Moved to any pair it leads by `1` at every other one. -/
lemma leads_movedTo_sevenWrong : (movedTo sevenWrong pair).Leads {pair}ᶜ := fun other seen answer wrong => by
  have h := leads_sevenWrong (other.1 - pair.1, other.2 - pair.2) (by
    simp only [mem_compl, mem_singleton, Prod.mk.injEq, sub_eq_zero] at seen ⊢
    exact fun both => seen (Prod.ext both.1 both.2)) (answer - pair.1 - pair.2) fun same => wrong (by
      linear_combination same)
  rwa [scores_movedTo, scores_movedTo, show other.1 + other.2 - pair.1 - pair.2 =
    other.1 - pair.1 + (other.2 - pair.2) by ring]

/-- And there every wrong answer leads the right one by more than `1`. -/
lemma movedTo_sevenWrong_wrong {answer : ZMod 7} (wrong : answer ≠ pair.1 + pair.2) :
    ((movedTo sevenWrong pair).scores pair.1 pair.2 (pair.1 + pair.2)).re + 1 <
      ((movedTo sevenWrong pair).scores pair.1 pair.2 answer).re := by
  have h := sevenWrong_wrong (answer - pair.1 - pair.2) fun zero => wrong (by linear_combination zero)
  rwa [scores_movedTo, scores_movedTo, show pair.1 + pair.2 - pair.1 - pair.2 = 0 by ring, sub_self, sub_self]

/-- **No clock is the cheapest.** Modulo 7 with one pair hidden, whichever it is, there is a layer with real
weights that leads by `1` at all 48 seen pairs, has less weight decay than every clock with real weights that
does, and answers wrongly at the hidden pair. It is compared with clocks only: that it has less than every
layer that is right at the hidden pair, or that the layer of least weight decay is wrong there, is not said. -/
theorem real_clock_beaten : ∃ layer : Layer (ZMod 7), layer.IsReal ∧ layer.Leads {pair}ᶜ ∧
    (∀ clock : Layer (ZMod 7), clock.IsReal → clock.IsClock → clock.Leads {pair}ᶜ → layer.decay < clock.decay) ∧
    ∀ answer, answer ≠ pair.1 + pair.2 →
      (layer.scores pair.1 pair.2 (pair.1 + pair.2)).re + 1 < (layer.scores pair.1 pair.2 answer).re := by
  refine ⟨movedTo sevenWrong pair, isReal_movedTo_sevenWrong pair, leads_movedTo_sevenWrong pair,
    fun clock real is_clock leads => ?_, fun answer => movedTo_sevenWrong_wrong pair⟩
  have some_pair : ({pair}ᶜ : Finset (ZMod 7 × ZMod 7)).Nonempty := by
    rw [← card_pos, card_compl, card_singleton, Fintype.card_prod, ZMod.card]
    norm_num
  refine lt_of_lt_of_le ?_ ((isLeast_real_clock_decay_seven some_pair).2 ⟨clock, ⟨leads, is_clock, real⟩, rfl⟩)
  rw [decay_movedTo, decay_sevenWrong]
  refine lt_of_pow_lt_pow_left₀ 3 (by positivity) ?_
  rw [mul_pow, rpow_third_cube (by norm_num)]
  norm_num

/-- **The layer of least weight decay is no clock**, with real weights and one pair hidden modulo 7. That it exists is
part of the claim. What it answers at the hidden pair is not said. -/
theorem exists_least_real_not_clock : ∃ layer : Layer (ZMod 7), layer.IsReal ∧ layer.Leads {pair}ᶜ ∧
    (∀ other : Layer (ZMod 7), other.IsReal → other.Leads {pair}ᶜ → layer.decay ≤ other.decay) ∧
    ¬ layer.IsClock := by
  obtain ⟨least, real, leads, least_le⟩ := exists_least_real_layer ({pair}ᶜ : Finset (ZMod 7 × ZMod 7))
  obtain ⟨cheaper, cheaper_real, cheaper_leads, below, -⟩ := real_clock_beaten pair
  exact ⟨least, real, leads, least_le, fun clock =>
    (below least real clock leads).not_ge (least_le cheaper cheaper_real cheaper_leads)⟩

end Transformer.TwoBases.LeadsByDecay
