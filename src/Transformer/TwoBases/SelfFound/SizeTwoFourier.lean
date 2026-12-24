module

public import Transformer.TwoBases.SelfFound.SizeQuotientWaves
public import Transformer.TwoBases.SelfFound.SizeTwoBases
public import Transformer.TwoBases.SelfFound.SizeWiden

/-!
# The least weight decay for `a / b + c` is attained

Source: the question whether weight decay makes product units find the two bases of `a / b + c` by
themselves.

* `exists_least_decay_two_layers`: with at least `97` units in each layer and at least `97`
  channels, some two layers reproduce the labels of `a / b + c` with weight decay
  `6 · 97 · (97 · 96) ^ (1/6)`. With `least_decay_two_layers` this is the least weight decay of a
  fit, so `two_bases_of_least_decay` speaks about networks that exist.

The first layer has one unit for each `quotientWave`, the second one for each additive wave, and
each channel carries one additive wave of the quotient. All weights of one function have the same
squared sum `(97 · 96) ^ (1/6)`.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97

/-- What a unit of the first layer writes into the channel of an additive wave: the amplitude of the
wave in its function of the quotient. -/
noncomputable def writeWave (wave : Option UnitCharacter) (channel : AddChar (ZMod 97) ℂ) : ℂ :=
  ((√97 : ℝ) : ℂ)⁻¹ * ∑ quotient, conj (quotientWave wave quotient) * channel quotient

lemma size_writeWave (wave : Option UnitCharacter) : size (writeWave wave) ^ 2 = 1 := by
  have h := sum_norm_sq_character_sum fun quotient => conj (quotientWave wave quotient)
  rw [size_sq_conj, size_quotientWave, ZMod.card] at h
  rw [show writeWave wave = fun channel : AddChar (ZMod 97) ℂ => ((√97 : ℝ) : ℂ)⁻¹ *
    ∑ quotient, conj (quotientWave wave quotient) * channel quotient from rfl, size_sq_mul,
    norm_sq_inv_sqrt (by norm_num), size_sq_eq_sum, h]
  norm_num

/-- The first layer turns a pair into the additive waves of its quotient. -/
lemma sum_writeWave (a : ZMod 97) (b : (ZMod 97)ˣ) (channel : AddChar (ZMod 97) ℂ) :
    ∑ wave, quotientWave wave a * denominatorWave wave b * writeWave wave channel =
      ((√97 : ℝ) : ℂ)⁻¹ * ((√96 : ℝ) : ℂ)⁻¹ * channel (a / (b : ZMod 97)) := by
  calc _ = ((√97 : ℝ) : ℂ)⁻¹ * ∑ quotient, (∑ wave, quotientWave wave a * denominatorWave wave b *
        conj (quotientWave wave quotient)) * channel quotient := by
        simp only [writeWave, Finset.mul_sum, Finset.sum_mul]
        rw [Finset.sum_comm]
        exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring
    _ = _ := by
        simp only [sum_quotientWave, ite_mul, zero_mul, Finset.sum_ite_eq', Finset.mem_univ,
          ite_true]
        ring

/-- **The least weight decay is attained**, with one unit for each wave. -/
lemma exists_least_decay_waves :
    ∃ (numerator : Option UnitCharacter → ZMod 97 → ℂ)
      (denominator : Option UnitCharacter → (ZMod 97)ˣ → ℂ)
      (write : Option UnitCharacter → AddChar (ZMod 97) ℂ → ℂ)
      (read : AddChar (ZMod 97) ℂ → AddChar (ZMod 97) ℂ → ℂ)
      (summand out : AddChar (ZMod 97) ℂ → ZMod 97 → ℂ),
      FitsQuotientSum numerator denominator write read summand out ∧
      weightDecay numerator denominator write + weightDecay read summand out =
        6 * 97 * (97 * 96 : ℝ) ^ (1 / 6 : ℝ) := by
  classical
  have hsix := root_six
  have hpositive : 0 < (97 * 96 : ℝ) ^ (1 / 6 : ℝ) := by positivity
  generalize (97 * 96 : ℝ) ^ (1 / 6 : ℝ) = energy at hsix hpositive ⊢
  have hsquare : √energy ^ 2 = energy := Real.sq_sqrt hpositive.le
  have hproduct : √energy ^ 6 = √97 * √96 := by
    rw [← Real.sqrt_mul (by norm_num), show (97 * 96 : ℝ) = (energy ^ 3) ^ 2 by
      rw [← pow_mul, hsix]; norm_num, Real.sqrt_sq (by positivity)]
    calc √energy ^ 6 = (√energy ^ 2) ^ 3 := by ring
      _ = energy ^ 3 := by rw [hsquare]
  have hproduct' : ((√energy : ℝ) : ℂ) ^ 6 = ((√97 : ℝ) : ℂ) * ((√96 : ℝ) : ℂ) := by
    exact_mod_cast hproduct
  have hseven : ((√97 : ℝ) : ℂ) ^ 2 = 97 := by
    rw [← Complex.ofReal_pow, Real.sq_sqrt (by norm_num)]
    norm_num
  have hseven_ne : ((√97 : ℝ) : ℂ) ≠ 0 := by exact_mod_cast (Real.sqrt_pos.mpr (by norm_num)).ne'
  have hsix_ne : ((√96 : ℝ) : ℂ) ≠ 0 := by exact_mod_cast (Real.sqrt_pos.mpr (by norm_num)).ne'
  have hamplitude : ‖((√energy : ℝ) : ℂ)‖ ^ 2 = energy := by
    rw [Complex.norm_real, Real.norm_eq_abs, sq_abs, hsquare]
  generalize ((√energy : ℝ) : ℂ) = amplitude at hproduct' hamplitude
  refine ⟨fun wave a => amplitude * quotientWave wave a,
    fun wave b => amplitude * denominatorWave wave b,
    fun wave channel => amplitude * writeWave wave channel,
    fun wave channel => amplitude * if wave = channel then 1 else 0,
    fun wave c => amplitude * (((√97 : ℝ) : ℂ)⁻¹ * wave c),
    fun wave q => amplitude * (((√97 : ℝ) : ℂ)⁻¹ * conj (wave q)), ?_, ?_⟩
  · rintro ⟨⟨a, b⟩, c⟩ q
    have hread : ∀ wave : AddChar (ZMod 97) ℂ,
        ∑ channel, amplitude * (if wave = channel then 1 else 0) *
          ∑ j, amplitude * quotientWave j a * (amplitude * denominatorWave j b) *
            (amplitude * writeWave j channel) =
        amplitude ^ 4 * (((√97 : ℝ) : ℂ)⁻¹ * ((√96 : ℝ) : ℂ)⁻¹ * wave (a / (b : ZMod 97))) := by
      intro wave
      rw [← sum_writeWave, Finset.sum_eq_single wave (fun channel _ hne => by simp [hne.symm])
        (by simp), Finset.mul_sum, Finset.mul_sum]
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [ite_eq_left rfl]
      ring
    have hlabel := sum_character_labels (a / (b : ZMod 97)) c q
    calc twoLayerScores _ _ _ _ _ _ ((a, b), c) q
        = amplitude ^ 6 * (((√97 : ℝ) : ℂ)⁻¹ ^ 3 * ((√96 : ℝ) : ℂ)⁻¹) *
          ∑ wave : AddChar (ZMod 97) ℂ, wave (a / (b : ZMod 97)) * wave c * conj (wave q) := by
          rw [twoLayerScores, Finset.mul_sum]
          refine Finset.sum_congr rfl fun wave _ => ?_
          rw [hread]
          ring
      _ = if q = a / (b : ZMod 97) + c then 1 else 0 := by
          rw [hlabel, hproduct', ZMod.card]
          split_ifs
          · push_cast
            rw [← hseven]
            field_simp
          · rw [mul_zero]
  · have hwave : ∀ wave : AddChar (ZMod 97) ℂ, size wave ^ 2 = 97 := fun wave => by
      rw [size_sq_of_norm fun x => AddChar.norm_apply wave x, ZMod.card]
      norm_num
    have hread : ∀ wave : AddChar (ZMod 97) ℂ,
        size (fun channel : AddChar (ZMod 97) ℂ => if wave = channel then (1 : ℂ) else 0) ^ 2 = 1 :=
      fun wave => by simp [size_sq_eq_sum, apply_ite]
    have hroot := norm_sq_inv_sqrt (count := 97) (by norm_num)
    have hcard : Fintype.card (AddChar (ZMod 97) ℂ) = 97 := by rw [AddChar.card_eq, ZMod.card]
    simp only [weightDecay, size_sq_mul, size_sq_conj, size_quotientWave, size_denominatorWave,
      size_writeWave, hread, hwave, hamplitude, hroot, Finset.sum_const, Finset.card_univ,
      card_quotientWave, hcard, nsmul_eq_mul]
    norm_num
    ring

/-- **With at least `97` units in each layer and at least `97` channels, some two layers reproduce
the labels of `a / b + c` with weight decay `6 · 97 · (97 · 96) ^ (1/6)`**, the least one by
`least_decay_two_layers`. -/
theorem exists_least_decay_two_layers {k l channel : Type*} [Fintype k] [Fintype l]
    [Fintype channel] (firstWidth : 97 ≤ Fintype.card k) (secondWidth : 97 ≤ Fintype.card l)
    (channels : 97 ≤ Fintype.card channel) :
    ∃ (numerator : k → ZMod 97 → ℂ) (denominator : k → (ZMod 97)ˣ → ℂ) (write : k → channel → ℂ)
      (read : l → channel → ℂ) (summand out : l → ZMod 97 → ℂ),
      FitsQuotientSum numerator denominator write read summand out ∧
      weightDecay numerator denominator write + weightDecay read summand out =
        6 * 97 * (97 * 96 : ℝ) ^ (1 / 6 : ℝ) := by
  have hcard : Fintype.card (AddChar (ZMod 97) ℂ) = 97 := by rw [AddChar.card_eq, ZMod.card]
  obtain ⟨numerator, denominator, write, read, summand, out, fits, attained⟩ :=
    exists_least_decay_waves
  obtain ⟨numerator', denominator', write', read', summand', out', fits', hsame⟩ :=
    exists_wider fits (card_quotientWave.trans_le firstWidth) (hcard.trans_le secondWidth)
      (hcard.trans_le channels)
  exact ⟨numerator', denominator', write', read', summand', out', fits', hsame.trans attained⟩

/-- The network with one unit for each wave gives one with `200` units and `300` channels. -/
example : ∃ (numerator : Fin 200 → ZMod 97 → ℂ) (denominator : Fin 200 → (ZMod 97)ˣ → ℂ)
    (write read : Fin 200 → Fin 300 → ℂ) (summand out : Fin 200 → ZMod 97 → ℂ),
    FitsQuotientSum numerator denominator write read summand out :=
  let ⟨_, _, _, _, _, _, fits, _⟩ := exists_least_decay_waves
  let ⟨_, _, _, _, _, _, wider, _⟩ := exists_wider (K := Fin 200) (L := Fin 200) (D := Fin 300) fits
    (card_quotientWave.trans_le (by simp)) (by rw [AddChar.card_eq, ZMod.card]; simp)
    (by rw [AddChar.card_eq, ZMod.card]; simp)
  ⟨_, _, _, _, _, _, wider⟩

/-- With `128` units in each layer and `100` channels there is a network of least weight decay, and
each of its units has one character or one wave. -/
example : ∃ (numerator : Fin 128 → ZMod 97 → ℂ) (denominator : Fin 128 → (ZMod 97)ˣ → ℂ)
    (write : Fin 128 → Fin 100 → ℂ) (read : Fin 128 → Fin 100 → ℂ)
    (summand out : Fin 128 → ZMod 97 → ℂ),
    FitsQuotientSum numerator denominator write read summand out ∧
    ∀ u, (read u = 0 ∧ summand u = 0 ∧ out u = 0) ∨ ∃ wave : AddChar (ZMod 97) ℂ,
      (∃ scale ≠ 0, ∀ c, summand u c = scale * wave c) ∧
      ∃ scale ≠ 0, ∀ q, out u q = scale * conj (wave q) :=
  let ⟨numerator, denominator, write, read, summand, out, fits, attained⟩ :=
    exists_least_decay_two_layers (k := Fin 128) (l := Fin 128) (channel := Fin 100) (by simp)
      (by simp) (by simp)
  ⟨numerator, denominator, write, read, summand, out, fits,
    (two_bases_of_least_decay fits attained).2⟩

end Transformer.TwoBases.SelfFound
