module

public import Transformer.CapriMilli.V3.ExistsNorm

/-!
# Weights that answer: numbers in named channels

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`: a row of the stream is a
vector of `d` channels. The construction of `Exists.lean` names a few of them. `spread` places a
number into each named channel and leaves the other channels zero. It respects the addition of a
write (`spread_add_smul`), products run over the named channels only (`sum_spread_mul`), and RMSNorm
keeps a row with one nonzero channel in that channel (`rmsNorm_single`).
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Landscape.Neural (meanSquare rmsNorm)

variable {index : Type*} [Fintype index]

variable {place : Type*}

/-- The row with the number `values p` in the channel `channels p` and zero elsewhere. -/
noncomputable def spread (channels : place ↪ index) (values : place → ℝ) : index → ℝ :=
  Function.extend channels values 0

omit [Fintype index] in
@[simp] theorem spread_apply (channels : place ↪ index) (values : place → ℝ) (name : place) :
    spread channels values (channels name) = values name :=
  channels.injective.extend_apply _ _ _

omit [Fintype index] in
@[simp] theorem spread_zero (channels : place ↪ index) :
    spread channels (0 : place → ℝ) = 0 := by
  funext channel
  by_cases named : ∃ name, channels name = channel
  · obtain ⟨name, rfl⟩ := named
    simp
  · exact Function.extend_apply' _ _ _ named

omit [Fintype index] in
/-- Placing numbers into channels respects the addition of a write with the factor `γ`. -/
theorem spread_add_smul (channels : place ↪ index) (values others : place → ℝ) (factor : ℝ) :
    spread channels (values + factor • others) =
      fun channel => spread channels values channel + factor * spread channels others channel := by
  funext channel
  by_cases named : ∃ name, channels name = channel
  · obtain ⟨name, rfl⟩ := named
    simp
  · simp [spread, Function.extend_apply' _ _ _ named]

omit [Fintype index] in
theorem continuous_spread (channels : place ↪ index) :
    Continuous (spread channels : (place → ℝ) → index → ℝ) := by
  refine continuous_pi fun channel => ?_
  by_cases named : ∃ name, channels name = channel
  · obtain ⟨name, rfl⟩ := named
    simpa only [spread_apply] using continuous_apply name
  · simpa only [spread, Function.extend_apply' _ _ _ named] using continuous_const

theorem unnormalize_spread (epsilon : ℝ) (channels : place ↪ index) (values : place → ℝ) :
    unnormalize epsilon (spread channels values) = spread channels
      (√(epsilon / (1 - meanSquare (spread channels values))) • values) := by
  have scaled := spread_add_smul channels 0 values
    √(epsilon / (1 - meanSquare (spread channels values)))
  rw [zero_add, spread_zero] at scaled
  rw [scaled]
  funext channel
  rw [Pi.zero_apply, zero_add, unnormalize]

omit [Fintype index] in
theorem spread_single_of_ne [DecidableEq place] (channels : place ↪ index) {only : place}
    (value : ℝ) {channel : index} (distinct : channel ≠ channels only) :
    spread channels (Pi.single only value) channel = 0 := by
  by_cases named : ∃ name, channels name = channel
  · obtain ⟨name, rfl⟩ := named
    rw [spread_apply, Pi.single_eq_of_ne fun same => distinct (congrArg channels same)]
  · exact Function.extend_apply' _ _ _ named

variable [Fintype place]

/-- A sum against a spread row runs over the named channels. -/
theorem sum_spread_mul (channels : place ↪ index) (values : place → ℝ) (row : index → ℝ) :
    ∑ channel, spread channels values channel * row channel =
      ∑ name, values name * row (channels name) := by
  classical
  rw [← Finset.sum_subset (Finset.subset_univ (Finset.univ.map channels))
    fun channel _ outside => ?_]
  · rw [Finset.sum_map]
    exact Finset.sum_congr rfl fun name _ => by rw [spread_apply]
  · have unnamed : ¬ ∃ name, channels name = channel := by
      simpa using outside
    rw [spread, Function.extend_apply' _ _ _ unnamed, Pi.zero_apply, zero_mul]

theorem meanSquare_spread (channels : place ↪ index) (values : place → ℝ) :
    meanSquare (spread channels values) = (∑ name, values name ^ 2) / Fintype.card index := by
  simp only [meanSquare, pow_two, sum_spread_mul, spread_apply]

theorem meanSquare_spread_single [DecidableEq place] (channels : place ↪ index) (only : place)
    (value : ℝ) : meanSquare (spread channels (Pi.single only value)) =
      value ^ 2 / Fintype.card index := by
  rw [meanSquare_spread, Finset.sum_eq_single only (fun other _ distinct => by
    rw [Pi.single_eq_of_ne distinct, zero_pow two_ne_zero]) (by simp), Pi.single_eq_same]

/-- **A row with one nonzero channel after RMSNorm.** -/
theorem rmsNorm_single [DecidableEq place] (epsilon : ℝ) (channels : place ↪ index) (only : place)
    (value : ℝ) : rmsNorm epsilon (spread channels (Pi.single only value)) =
      spread channels (Pi.single only (squash epsilon (Fintype.card index) value)) := by
  funext channel
  rw [rmsNorm, meanSquare_spread_single]
  by_cases same : channel = channels only
  · rw [same, spread_apply, spread_apply, Pi.single_eq_same, Pi.single_eq_same, squash]
  · rw [spread_single_of_ne channels _ same, spread_single_of_ne channels _ same, zero_div]

/-! The witness: one named channel of two. -/

example : spread (⟨fun _ => 0, fun _ _ _ => Subsingleton.elim _ _⟩ : Fin 1 ↪ Fin 2)
    (Pi.single 0 5) 1 = 0 :=
  spread_single_of_ne _ 5 (by decide)

end Transformer.CapriMilli.V3
