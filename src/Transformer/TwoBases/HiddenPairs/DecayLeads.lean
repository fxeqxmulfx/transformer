module

public import Transformer.TwoBases.TablePrice.EightWaves
public import Transformer.TwoBases.TablePrice.SameScores

/-!
# The bound of the weight decay is for labels, not for leads

Source: `experiments/capri_milli_mixed/README.md`, § *Weight decay and the hidden pairs*. The runs are
trained with the cross-entropy, which asks that the right answer leads and not that the scores are `1` and
`0`. `DecayLeast` is about scores that are the labels: at most `3 · 97 ^ (4/3)` of weight decay, that of the
clock with all `97` waves, and the hidden pairs are right.

`exists_leads_wrong`: **with this much weight decay a layer can lead by `1` at every pair that is not hidden
and be wrong at the hidden ones**, for any set of at most `100` hidden pairs modulo 97. There every other
candidate beats the right answer. `DecayLeadsRecorded` has this for the recorded hidden sets, and the witness.

The reason is that a lead of `1` is cheaper than the labels. The eight waves `8 ^ i mod 97` give it at every
pair for little more than half of `3 · 97 ^ (4/3)` (`TablePrice.EightWaves`), and the rest pays for one unit
at each hidden pair that turns its answer round.

**What it does not say.** That the layer of least weight decay among those that lead at the seen pairs is
wrong at a hidden one. This layer has more than the least: the theorem says so too, by a clock that leads
everywhere with less. With every pair seen some clock is the least for leads (`LeadsByDecay.LeastClock`). With
pairs hidden the least layer is not known, and what it does at them is open modulo 97.
-/

@[expose] public section

namespace Transformer.TwoBases.HiddenPairs

open Finset
open scoped ComplexConjugate
open Transformer.TwoBases.SelfFound
open Transformer.TwoBases.TablePrice

/-- The clock of the eight waves, each at the volume `1 / 6.207`. -/
noncomputable def eightWaveLayer : Layer (ZMod 97) :=
  .ofUnits (k := Fin 8) (fun i x => conj (eightWaves i x)) (fun i c => conj (eightWaves i c))
    fun i q => (((6207 / 1000 : ℝ)⁻¹ : ℝ) : ℂ) * eightWaves i q

/-- One unit for each hidden pair: it reads the pair and writes `13/5` for its answer. -/
noncomputable def answerLayer (hidden : Finset (ZMod 97 × ZMod 97)) : Layer (ZMod 97) :=
  .ofUnits (k := hidden) (fun pair => Pi.single pair.1.1 1) (fun pair => Pi.single pair.1.2 1)
    fun pair q => ((13 / 5 : ℝ) : ℂ) * (Pi.single (pair.1.1 + pair.1.2) 1 : ZMod 97 → ℂ) q

lemma scores_eightWaveLayer (x c q : ZMod 97) : eightWaveLayer.scores x c q =
    (((6207 / 1000 : ℝ)⁻¹ : ℝ) : ℂ) * ∑ i, eightWaves i (q - x - c) := by
  rw [eightWaveLayer, Layer.scores_ofUnits, mul_sum]
  refine sum_congr rfl fun i _ => ?_
  rw [sub_eq_add_neg, sub_eq_add_neg, AddChar.map_add_eq_mul, AddChar.map_add_eq_mul,
    AddChar.map_neg_eq_conj, AddChar.map_neg_eq_conj]
  ring

lemma re_scores_eightWaveLayer (x c q : ZMod 97) : (eightWaveLayer.scores x c q).re =
    (6207 / 1000 : ℝ)⁻¹ * ∑ i, (eightWaves i (q - x - c)).re := by
  rw [scores_eightWaveLayer, Complex.re_ofReal_mul, Complex.re_sum]

lemma scores_answerLayer (hidden : Finset (ZMod 97 × ZMod 97)) (x c q : ZMod 97) :
    (answerLayer hidden).scores x c q =
      if (x, c) ∈ hidden ∧ q = x + c then ((13 / 5 : ℝ) : ℂ) else 0 := by
  have unit (pair : hidden) : (Pi.single pair.1.1 1 : ZMod 97 → ℂ) x *
      (Pi.single pair.1.2 1 : ZMod 97 → ℂ) c *
        (((13 / 5 : ℝ) : ℂ) * (Pi.single (pair.1.1 + pair.1.2) 1 : ZMod 97 → ℂ) q) =
      if pair.1 = (x, c) then (if q = x + c then ((13 / 5 : ℝ) : ℂ) else 0) else 0 := by
    obtain ⟨⟨first, second⟩, _⟩ := pair
    simp only [Pi.single_apply, Prod.mk.injEq]
    by_cases same : x = first <;> by_cases other : c = second
    · simp [same, other]
    · simp [other, Ne.symm other]
    · simp [same, Ne.symm same]
    · simp [same, Ne.symm same]
  rw [answerLayer, Layer.scores_ofUnits, sum_congr rfl fun pair _ => unit pair]
  by_cases mem : (x, c) ∈ hidden
  · rw [Fintype.sum_eq_single ⟨_, mem⟩ fun pair different =>
      ite_eq_right fun same => different (Subtype.ext same)]
    simp [mem]
  · rw [sum_eq_zero fun pair _ => ite_eq_right fun same : pair.1 = (x, c) => mem (same ▸ pair.2)]
    simp [mem]

/-- What the eight waves cost: a little more than half of the clock of the labels. -/
lemma rootSum_eightWaveLayer : eightWaveLayer.rootSum ≤ 8 * (2873 / 100) := by
  have unit (i : Fin 8) : size (fun x => conj (eightWaves i x)) * size (fun c => conj (eightWaves i c)) *
      size (fun q => (((6207 / 1000 : ℝ)⁻¹ : ℝ) : ℂ) * eightWaves i q) =
        √(97 : ℝ) ^ 3 / (6207 / 1000) := by
    have plain : size (fun x => conj (eightWaves i x)) = √(97 : ℝ) := by simp [size, ZMod.card]
    have written : size (fun q => (((6207 / 1000 : ℝ)⁻¹ : ℝ) : ℂ) * eightWaves i q) =
        (6207 / 1000 : ℝ)⁻¹ * √(97 : ℝ) := by
      rw [Layer.smul_size _ (by norm_num)]
      simp [size, ZMod.card]
    rw [plain, written]
    ring
  have cube : (√(97 : ℝ) ^ 3 / (6207 / 1000)) ^ (2 / 3 : ℝ) ≤ 2873 / 100 := by
    refine le_of_pow_le_pow_left₀ three_ne_zero (by norm_num) ?_
    rw [rpow_two_thirds_cube (by positivity), div_pow, ← pow_mul, mul_comm 3, pow_mul,
      Real.sq_sqrt (by norm_num)]
    norm_num
  rw [eightWaveLayer, Layer.rootSum_ofUnits, sum_congr rfl fun i _ => by rw [unit i], sum_const,
    card_univ, Fintype.card_fin, nsmul_eq_mul]
  push_cast
  linarith

lemma rootSum_answerLayer (hidden : Finset (ZMod 97 × ZMod 97)) :
    (answerLayer hidden).rootSum ≤ #hidden * (1891 / 1000) := by
  have cube : (13 / 5 : ℝ) ^ (2 / 3 : ℝ) ≤ 1891 / 1000 := by
    refine le_of_pow_le_pow_left₀ three_ne_zero (by norm_num) ?_
    rw [rpow_two_thirds_cube (by norm_num)]
    norm_num
  rw [answerLayer, Layer.rootSum_ofUnits]
  simp only [Layer.smul_size _ (show (0 : ℝ) ≤ 13 / 5 by norm_num), size_single, one_mul, mul_one,
    sum_const, card_univ, Fintype.card_coe, nsmul_eq_mul]
  exact mul_le_mul_of_nonneg_left cube (Nat.cast_nonneg _)

lemma le_power_ninetySeven : (4456 / 10 : ℝ) ≤ (97 : ℝ) ^ (4 / 3 : ℝ) := by
  have root : (4594 / 1000 : ℝ) ≤ (97 : ℝ) ^ (1 / 3 : ℝ) := by
    refine le_of_pow_le_pow_left₀ three_ne_zero (by positivity) ?_
    rw [rpow_third_cube (by norm_num)]
    norm_num
  rw [rpow_four_thirds (by norm_num)]
  linarith

lemma rootSum_answerLayer_pos {hidden : Finset (ZMod 97 × ZMod 97)} (nonempty : hidden.Nonempty) :
    0 < (answerLayer hidden).rootSum := by
  rw [answerLayer, Layer.rootSum_ofUnits]
  simp only [Layer.smul_size _ (show (0 : ℝ) ≤ 13 / 5 by norm_num), size_single, one_mul, mul_one,
    sum_const, card_univ, Fintype.card_coe, nsmul_eq_mul]
  have count : (0 : ℝ) < #hidden := Nat.cast_pos.mpr nonempty.card_pos
  positivity

/-- The eight waves as a clock that leads by `1` at every pair, with three times the sum of the roots. -/
lemma exists_clock_of_eightWaves : ∃ clock : Layer (ZMod 97), clock.IsClock ∧ clock.Leads univ ∧
    clock.decay = 3 * eightWaveLayer.rootSum := by
  obtain ⟨clock, same, -, -, decay⟩ := eightWaveLayer.exists_balanced
  refine ⟨clock, ⟨fun distance => (((6207 / 1000 : ℝ)⁻¹ : ℝ) : ℂ) * ∑ i, eightWaves i distance,
    fun x c q => (same x c q).trans (scores_eightWaveLayer x c q)⟩, ?_, decay⟩
  exact leads_of_waves (by norm_num) eightWaves_gap fun x c q => by rw [same, re_scores_eightWaveLayer]

/-- **With the weight decay of the clock of the labels a layer can lead at the seen pairs and be wrong at the
hidden ones.** At most `100` pairs modulo 97 are hidden. The layer leads by `1` at all others with less weight
decay than `3 · 97 ^ (4/3)`, and at each hidden pair every other candidate has a larger score than the right
answer. It is not the least for leads: when some pair is hidden, a clock that leads by `1` at every pair,
hidden or not, has less weight decay. The number `100` is what this construction gives and not the largest. -/
theorem exists_leads_wrong {seen : Finset (ZMod 97 × ZMod 97)} (few : #seenᶜ ≤ 100) :
    ∃ layer : Layer (ZMod 97), layer.Leads seen ∧ layer.decay < 3 * (97 : ℝ) ^ (4 / 3 : ℝ) ∧
      (∀ pair ∉ seen, ∀ answer, answer ≠ pair.1 + pair.2 →
        (layer.scores pair.1 pair.2 (pair.1 + pair.2)).re < (layer.scores pair.1 pair.2 answer).re) ∧
      (seenᶜ.Nonempty → ∃ clock : Layer (ZMod 97), clock.IsClock ∧ clock.Leads univ ∧
        clock.decay < layer.decay) := by
  obtain ⟨layer, same, -, -, decay⟩ := (eightWaveLayer.less (answerLayer seenᶜ)).exists_balanced
  have value (x c q : ZMod 97) : (layer.scores x c q).re = (eightWaveLayer.scores x c q).re -
      if (x, c) ∉ seen ∧ q = x + c then 13 / 5 else 0 := by
    rw [same, Layer.scores_less, Complex.sub_re, scores_answerLayer]
    simp only [mem_compl]
    split_ifs <;> simp
  refine ⟨layer, fun pair mem answer wrong => ?_, ?_, fun pair outside answer wrong => ?_, fun some_pair => ?_⟩
  · rw [value, value, ite_eq_right fun both => both.1 mem, ite_eq_right fun both => both.1 mem,
      sub_zero, sub_zero]
    exact leads_of_waves (by norm_num) eightWaves_gap re_scores_eightWaveLayer pair (by simp) answer wrong
  · have count : (#seenᶜ : ℝ) ≤ 100 := by exact_mod_cast few
    have waves := rootSum_eightWaveLayer
    have answers := rootSum_answerLayer seenᶜ
    have labels := le_power_ninetySeven
    rw [decay, Layer.rootSum_less]
    generalize (97 : ℝ) ^ (4 / 3 : ℝ) = power at labels ⊢
    generalize eightWaveLayer.rootSum = first at waves ⊢
    generalize (answerLayer seenᶜ).rootSum = second at answers ⊢
    linarith
  · rw [value, value, ite_eq_left ⟨outside, rfl⟩, ite_eq_right fun both => wrong both.2, sub_zero,
      re_scores_eightWaveLayer, re_scores_eightWaveLayer]
    have low (i : Fin 8) : -1 ≤ (eightWaves i (answer - pair.1 - pair.2)).re :=
      neg_le_of_abs_le ((Complex.abs_re_le_norm _).trans_eq (AddChar.norm_apply _ _))
    have total := card_nsmul_le_sum univ _ _ fun i _ => low i
    have top : ∑ i, (eightWaves i (pair.1 + pair.2 - pair.1 - pair.2)).re = 8 := by simp
    rw [top]
    simp only [card_univ, Fintype.card_fin, nsmul_eq_mul] at total
    norm_num at total ⊢
    linarith
  · obtain ⟨clock, is_clock, leads, clock_decay⟩ := exists_clock_of_eightWaves
    refine ⟨clock, is_clock, leads, ?_⟩
    rw [clock_decay, decay, Layer.rootSum_less]
    linarith [rootSum_answerLayer_pos some_pair]

end Transformer.TwoBases.HiddenPairs
