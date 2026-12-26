module

public import Transformer.CapriMilli.V3.ExistsSpread

/-!
# Blocks of Capri-Milli v3 that can be computed by hand

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`. The matrices here are
placed into named channels by `spread` (`ExistsSpread`).

* `visit_idle`: a block whose output matrices are `0` changes nothing.
* `mixedValues_mean`: with queries and keys `0` an attention takes the plain mean of its values.
* `attentionWrite_copy`: if its values read one channel and write one, so does the attention, and
  RMSNorm turns the mean of what it read into `squash`.
* `feedForwardWrite_named`: a feed-forward network of named units, each with a reading and a write.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Finset
open Capri (Channel Inner Layer Row rowEps)
open Landscape.Neural (dense rmsNorm)

variable {shape : Shape} {weights : Weights shape} {block : Layer shape.toShape}

/-- A block whose output matrices are `0` changes nothing. -/
lemma visit_idle (activationBound : ℝ) {length : ℕ}
    (out_zero : ∀ input output, weights (.out block input output) = 0)
    (down_zero : ∀ input output, weights (.down block input output) = 0)
    (rows : Fin length → Row shape.toShape ℝ) :
    visit activationBound weights block rows = rows := by
  have silent (values : Row shape.toShape ℝ) :
      rmsNorm rowEps (dense (fun input output => weights (.out block input output)) values) =
        0 := by
    funext channel
    simp [rmsNorm, dense, out_zero]
  funext position channel
  simp only [visit, afterAttention, addScaled, attentionWrite, silent, feedForwardWrite]
  simp [rmsNorm, dense, down_zero]

/-- With queries and keys `0` an attention takes the mean of its values. -/
lemma mixedValues_mean
    (silent : ∀ role : Fin 3, role ≠ 2 → ∀ input output,
      weights (.projection block role input output) = 0) (position : ℕ)
    (visible : Fin (position + 1) → Row shape.toShape ℝ) :
    mixedValues weights block position visible = fun channel =>
      (∑ key, projected weights block 2 (visible key) channel) / (position + 1) := by
  have level (key : Fin (position + 1)) (head : Capri.Head shape.toShape) :
      score weights block head position visible key = 0 := by
    have nothing (channel : Capri.HeadChannel shape.toShape) : turnedHead weights block 0 head
        position (visible (Fin.last position)) channel = 0 := by
      simp [turnedHead, projected, dense, rmsNorm, silent 0 (by decide)]
    simp [score, nothing]
  funext channel
  simp only [mixedValues, attentionWeight, level, Real.exp_zero, sum_const, card_univ,
    Fintype.card_fin, nsmul_eq_mul, mul_one, ← mul_sum]
  push_cast
  ring

variable {place : Type*} [Fintype place] [DecidableEq place]
  (names : place ↪ Channel shape.toShape)

/-- A product with one named channel reads that channel. -/
lemma sum_mul_spread_single (row : Row shape.toShape ℝ) (name : place) (value : ℝ) :
    ∑ channel, row channel * spread names (Pi.single name value) channel =
      row (names name) * value := by
  simp only [mul_comm (row _), sum_spread_mul]
  rw [sum_eq_single name (fun other _ distinct => by rw [Pi.single_eq_of_ne distinct, zero_mul])
    (by simp), Pi.single_eq_same]

omit [Fintype place] in
/-- A number times one named channel. -/
lemma mul_spread_single (factor value : ℝ) (name : place) (channel : Channel shape.toShape) :
    factor * spread names (Pi.single name value) channel =
      spread names (Pi.single name (factor * value)) channel := by
  have scaled := congrFun (spread_add_smul names 0 (Pi.single name value) factor) channel
  rw [zero_add, spread_zero, Pi.zero_apply, zero_add, ← Pi.single_smul] at scaled
  exact scaled.symm

/-- **An attention that copies one channel to another**: it writes the mean of what it read, after
RMSNorm. -/
lemma attentionWrite_copy (read write : place) (factor : ℝ)
    (values : ∀ role input output, weights (.projection block role input output) = if role = 2 then
      spread names (Pi.single read factor) input * spread names (Pi.single write 1) output else 0)
    (out : ∀ input output, weights (.out block input output) =
      spread names (Pi.single write 1) input * spread names (Pi.single write 1) output)
    (position : ℕ) (visible : Fin (position + 1) → Row shape.toShape ℝ) :
    attentionWrite weights block position visible = spread names (Pi.single write
      (squash rowEps (Fintype.card (Channel shape.toShape))
        ((∑ key, visible key (names read) * factor) / (position + 1)))) := by
  have mixed : mixedValues weights block position visible = spread names (Pi.single write
      ((∑ key, visible key (names read) * factor) / (position + 1))) := by
    rw [mixedValues_mean fun role other input output => by rw [values, ite_eq_right other]]
    funext channel
    simp only [projected, dense, values, ite_true, ← mul_assoc, ← sum_mul, sum_mul_spread_single]
    rw [mul_div_right_comm, mul_spread_single, mul_one]
  rw [attentionWrite, mixed, ← rmsNorm_single]
  congr 1
  funext output
  simp only [dense, out, ← mul_assoc, ← sum_mul, sum_mul_spread_single, spread_apply,
    Pi.single_eq_same, mul_one]
  rw [mul_spread_single, mul_one]

variable {unit : Type*} [Fintype unit] (units : unit ↪ Inner shape.toShape)

omit [DecidableEq place] in
/-- **A feed-forward network of named units**: the unit `name` reads the row with the factors
`reads name` and writes its activation times `writes name`. -/
lemma feedForwardWrite_named (activationBound : ℝ) (reads writes : unit → place → ℝ)
    (up : ∀ input name, weights (.up block input (units name)) = spread names (reads name) input)
    (down : ∀ inner output, weights (.down block inner output) =
      spread units (fun name => spread names (writes name) output) inner)
    (row : Row shape.toShape ℝ) :
    feedForwardWrite activationBound weights block row = rmsNorm rowEps (spread names fun here =>
      ∑ name, boundedSilu activationBound (∑ there, reads name there * row (names there)) *
        writes name here) := by
  rw [feedForwardWrite]
  congr 1
  funext output
  have reading (name : unit) : dense (fun input output => weights (.up block input output)) row
      (units name) = ∑ there, reads name there * row (names there) := by
    simp only [dense, up, mul_comm (row _), sum_spread_mul]
  change ∑ inner, boundedSilu activationBound (dense (fun input output =>
    weights (.up block input output)) row inner) * weights (.down block inner output) = _
  simp only [down, mul_comm (boundedSilu _ _), sum_spread_mul, reading]
  by_cases named : ∃ name, names name = output
  · obtain ⟨name, rfl⟩ := named
    simp only [spread_apply]
  · simp [spread, Function.extend_apply' _ _ _ named]

end Transformer.CapriMilli.V3
