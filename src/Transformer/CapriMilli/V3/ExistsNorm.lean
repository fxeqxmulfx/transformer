module

public import Transformer.CapriMilli.V3.Basic

/-!
# Weights that answer: what RMSNorm can be made to write

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`, the RMSNorm of the
table's rows and of every write. For the existence of right weights (`Exists.lean`) the norm is no
obstacle, for two reasons.

* RMSNorm with a positive `ε` is onto the vectors of mean square below `1`: `unnormalize` gives a
  vector whose normalized form is the given one (`rmsNorm_unnormalize`). So a finite table of
  desired writes can be asked for after the norm.
* A vector with one nonzero channel `s` becomes `squash s = s / √(ε + s² / d)` in that channel
  (`rmsNorm_single`), a strictly increasing function of `s` (`squash_strictMono`). The norm moves
  the values of a reading but keeps their order.

`spread` places finitely many named numbers into channels of a wider row and leaves the other
channels zero.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Landscape.Neural (meanSquare meanSquare_nonneg rmsNorm rmsNorm_radicand_pos)

variable {index : Type*} [Fintype index]

/-- A vector whose normalized form is `vector`, when the mean square of `vector` is below `1`. -/
noncomputable def unnormalize (epsilon : ℝ) (vector : index → ℝ) : index → ℝ :=
  fun channel => √(epsilon / (1 - meanSquare vector)) * vector channel

/-- **RMSNorm reaches every vector of mean square below `1`.** By `meanSquare_rmsNorm_lt` it
reaches no other. -/
theorem rmsNorm_unnormalize {epsilon : ℝ} (epsilon_pos : 0 < epsilon) {vector : index → ℝ}
    (below : meanSquare vector < 1) : rmsNorm epsilon (unnormalize epsilon vector) = vector := by
  have room : 0 < 1 - meanSquare vector := sub_pos.2 below
  have ratio_pos : 0 < epsilon / (1 - meanSquare vector) := div_pos epsilon_pos room
  have square : meanSquare (unnormalize epsilon vector) =
      epsilon / (1 - meanSquare vector) * meanSquare vector := by
    rw [meanSquare]
    simp only [unnormalize, mul_pow, ← Finset.mul_sum, mul_div_assoc]
    rw [Real.sq_sqrt ratio_pos.le, meanSquare]
  have radicand : epsilon + meanSquare (unnormalize epsilon vector) =
      epsilon / (1 - meanSquare vector) := by
    rw [square]
    field_simp
    ring
  funext channel
  rw [rmsNorm, radicand, unnormalize, mul_div_cancel_left₀ _ (Real.sqrt_pos.2 ratio_pos).ne']

@[simp] theorem unnormalize_zero (epsilon : ℝ) :
    unnormalize epsilon (0 : index → ℝ) = 0 := by
  funext channel
  simp [unnormalize]

@[simp] theorem rmsNorm_zero (epsilon : ℝ) : rmsNorm epsilon (0 : index → ℝ) = 0 := by
  funext channel
  simp [rmsNorm]

/-- RMSNorm with a positive `ε` is continuous. -/
theorem continuous_rmsNorm {epsilon : ℝ} (epsilon_pos : 0 < epsilon) :
    Continuous (rmsNorm epsilon : (index → ℝ) → index → ℝ) := by
  refine continuous_pi fun channel => (continuous_apply channel).div ?_ fun vector =>
    (Real.sqrt_pos.2 (rmsNorm_radicand_pos epsilon_pos vector)).ne'
  unfold meanSquare
  fun_prop

/-- What RMSNorm makes of the only nonzero channel of a vector of `width` channels. -/
noncomputable def squash (epsilon width value : ℝ) : ℝ := value / √(epsilon + value ^ 2 / width)

/-- **The norm keeps the order of a single reading.** -/
theorem squash_strictMono {epsilon width : ℝ} (epsilon_pos : 0 < epsilon) (width_pos : 0 < width) :
    StrictMono (squash epsilon width) := by
  have root_pos (value : ℝ) : 0 < √(epsilon + value ^ 2 / width) := by positivity
  have onNonneg {small large : ℝ} (nonneg : 0 ≤ small) (less : small < large) :
      squash epsilon width small < squash epsilon width large := by
    have large_pos : 0 < large := nonneg.trans_lt less
    rw [squash, squash, div_lt_div_iff₀ (root_pos _) (root_pos _)]
    refine lt_of_pow_lt_pow_left₀ 2 (by positivity) ?_
    rw [mul_pow, mul_pow, Real.sq_sqrt (by positivity), Real.sq_sqrt (by positivity)]
    have squares : epsilon * small ^ 2 < epsilon * large ^ 2 :=
      mul_lt_mul_of_pos_left (pow_lt_pow_left₀ less nonneg two_ne_zero) epsilon_pos
    calc small ^ 2 * (epsilon + large ^ 2 / width)
        = epsilon * small ^ 2 + small ^ 2 * large ^ 2 / width := by ring
      _ < epsilon * large ^ 2 + small ^ 2 * large ^ 2 / width := by linarith
      _ = large ^ 2 * (epsilon + small ^ 2 / width) := by ring
  have odd (value : ℝ) : squash epsilon width (-value) = -squash epsilon width value := by
    rw [squash, squash, neg_sq, neg_div]
  intro small large less
  rcases le_or_gt 0 small with nonneg | negative
  · exact onNonneg nonneg less
  rcases le_or_gt large 0 with nonpos | positive
  · have flipped := onNonneg (neg_nonneg.2 nonpos) (neg_lt_neg less)
    rwa [odd, odd, neg_lt_neg_iff] at flipped
  · calc squash epsilon width small < 0 := div_neg_of_neg_of_pos negative (root_pos _)
      _ < squash epsilon width large := div_pos positive (root_pos _)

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
  rw [← Finset.sum_subset (Finset.subset_univ (Finset.univ.map channels)) fun channel _ outside => ?_]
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

/-! The witnesses. -/

example : rmsNorm (1 / 100000) (unnormalize (1 / 100000) fun _ : Fin 2 => (1 / 2 : ℝ)) =
    fun _ => 1 / 2 :=
  rmsNorm_unnormalize (by norm_num) (by norm_num [meanSquare])

example : squash 1 2 0 < squash 1 2 1 := squash_strictMono one_pos two_pos one_pos

example := continuous_rmsNorm (index := Fin 2) (epsilon := 1) one_pos

end Transformer.CapriMilli.V3
