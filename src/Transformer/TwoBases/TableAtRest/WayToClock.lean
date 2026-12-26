module

public import Transformer.TwoBases.TableAtRest.Rotations
public import Transformer.TwoBases.TableAtRest.WavesLeft

/-!
# With every pair seen the units of the plain table can be exchanged for waves

Source: `experiments/capri_milli_convergence/task.md`, *What is known*, 2 and 3: from which share of
the clock on does loss plus decay fall all the way to the clock? With every pair seen the scores of
the table are a clock's from the start (`TablePrice.isClock_tableLayer_univ`), and only its units are
not. They can be exchanged for waves on a way on which loss plus decay is never above its start. The
plain table of all pairs has a unit for each. Turn its units by the two rotations of `crossLayer`
until their rows are the real waves. On that way neither the scores nor the squares of the weights
change. Then all units but `2 |G|` read nothing of `c`, and shrinking them lowers the squares.

* `HoldsWaves`: each unit reads and writes one wave, or nothing.
* `way_to_clock`: the way, for any finite abelian group of two elements or more.
* `way_to_clock_97`: modulo 97 it ends with 194 of the 9,409 units and with less than 35 percent of
  the weight decay.

The scores are the same on the whole way, so it is no switch from a table to a clock in the sense of
the experiment, where hidden answers come right. With hidden pairs the rotations are not at hand, and
nothing is said.
-/

@[expose] public section

namespace Transformer.TwoBases.TableAtRest

open Finset Filter Topology

variable {G : Type*} [AddCommGroup G] [Fintype G]

/-- **Each unit holds one wave**: it reads a multiple of a real wave of the first number, reads of the
second a mixture of the cosine and the sine of the same character, and writes a multiple of the wave
or of the opposite one. A unit without weights does so too. -/
def HoldsWaves {k : Type*} (weights : Weights k G) : Prop :=
  ∀ unit, ∃ (character : AddChar G ℂ) (left cosine sine out : ℝ),
    weights.1 unit = left • realWave character ∧
    (weights.2.1 unit = fun c => cosine * (character c).re + sine * (character c).im) ∧
    (weights.2.2 unit = out • realWave character ∨ weights.2.2 unit = out • realWave (-character))

variable [DecidableEq G]

/-- What is left of the turned table holds waves. -/
lemma holdsWaves_faded {names : G ≃ AddChar G ℂ} {matrix : Matrix G G ℝ}
    (waves : IsSignedWaves names matrix) (inner outer : ℝ) :
    HoldsWaves (faded names matrix inner outer 0) := fun unit => by
  obtain ⟨-, sign, value⟩ := waves
  by_cases member : unit ∈ kept names
  · refine ⟨names unit.1, inner * sign unit.1 / √(Fintype.card G),
      inner * ∑ y, matrix (unit.1 + unit.2) y * (sign unit.1 / √(Fintype.card G) *
        ((names unit.1 y).re + (names unit.1 y).im)),
      inner * ∑ y, matrix (unit.1 + unit.2) y * (sign unit.1 / √(Fintype.card G) *
        ((names unit.1 y).im - (names unit.1 y).re)),
      outer * sign (unit.1 + unit.2) / √(Fintype.card G), ?_, ?_, ?_⟩
    · ext x
      simp only [faded, crossLayer, ite_eq_left member, one_mul, value, waveMatrix, Matrix.of_apply,
        Pi.smul_apply, smul_eq_mul]
      ring
    · ext c
      simp only [faded, crossLayer, ite_eq_left member, one_mul]
      rw [mul_assoc, mul_assoc, ← mul_add, sum_mul, sum_mul, ← sum_add_distrib]
      refine congrArg _ (sum_congr rfl fun y _ => ?_)
      rw [value unit.1, waveMatrix, Matrix.of_apply, realWave, sub_eq_add_neg,
        AddChar.map_add_eq_mul, AddChar.map_neg_eq_conj]
      simp only [Complex.mul_re, Complex.mul_im, Complex.conj_re, Complex.conj_im]
      ring
    · refine ((mem_kept names unit).mp member).imp (fun same => ?_) fun same => ?_ <;>
      · ext q
        simp only [faded, crossLayer, ite_eq_left member, one_mul, value, waveMatrix,
          Matrix.of_apply, Pi.smul_apply, smul_eq_mul, same]
        ring
  · refine ⟨0, 0, 0, 0, 0, ?_, ?_, .inl ?_⟩ <;> ext x <;> simp [faded, member]

/-- **With every pair seen the units of the plain table can be exchanged for waves**, and loss plus
decay is never above its start on the way. The
plain table of all pairs has one unit for each of the `|G|²` pairs. A continuous way through the
layers with as many units starts at it and ends at a layer that has weights in at most `2 |G|` units,
each of which holds one wave. On the whole way the scores are those of the table and the squares of
the weights are never above those of the table. So for every loss of the scores and every decay that
is not negative, loss plus decay is never above its start.

It says that there is such a way, and not that a descent takes it. No pair is hidden, and the scores,
which do not change, are a clock's already at the start. -/
theorem way_to_clock (wide : 1 < Fintype.card G) (inner outer : ℝ) :
    ∃ finish : Weights (G × G) G,
      JoinedIn {weights | layerScores weights = layerScores (fullTable (G := G) inner outer) ∧
        layerSquares weights ≤ layerSquares (fullTable (G := G) inner outer)}
          (fullTable inner outer) finish ∧
      HoldsWaves finish ∧
      (∃ loud : Finset (G × G), #loud ≤ 2 * Fintype.card G ∧ ∀ unit ∉ loud,
        finish.1 unit = 0 ∧ finish.2.1 unit = 0 ∧ finish.2.2 unit = 0) ∧
      layerSquares finish ≤ inner ^ 2 * (Fintype.card G : ℝ) ^ 2 +
        2 * Fintype.card G * (inner ^ 2 + outer ^ 2) := by
  obtain ⟨names⟩ := exists_names G
  obtain ⟨way, continuous, unit, start, sign, -, value⟩ :=
    exists_matrix_way wide (waveMatrix_orthonormal names)
  have waves : IsSignedWaves names (way 1) := ⟨unit 1, sign, value⟩
  have none_turned := squares_crossLayer (G := G) inner outer (first := 1) (second := 1)
    (by simp) (by simp)
  rw [crossLayer_one] at none_turned
  refine ⟨faded names (way 1) inner outer 0, ?_, holdsWaves_faded waves inner outer,
    ⟨kept names, card_kept_le names, fun place other => ?_⟩, squares_left_le waves inner outer⟩
  · refine JoinedIn.trans (y := crossLayer inner outer (way 1) (way 1)) ?_ ?_
    · refine JoinedIn.ofLine (f := fun t => crossLayer inner outer (way t) (way t)) ?_ ?_ rfl ?_
      · have entry : ∀ j x, Continuous fun t => way t j x := fun j x => continuous.matrix_elem j x
        refine Continuous.continuousOn ?_
        unfold crossLayer
        fun_prop
      · simp only [start, crossLayer_one]
      · rintro _ ⟨t, -, rfl⟩
        exact ⟨scores_crossLayer inner outer (unit t) (unit t),
          ((squares_crossLayer inner outer (unit t) (unit t)).trans none_turned.symm).le⟩
    · refine JoinedIn.ofLine (f := fun t => faded names (way 1) inner outer (1 - t)) ?_ ?_ ?_ ?_
      · refine Continuous.continuousOn ?_
        unfold faded
        refine (continuous_pi fun j => continuous_pi fun x => ?_).prodMk
          ((continuous_pi fun j => continuous_pi fun x => ?_).prodMk
            (continuous_pi fun j => continuous_pi fun x => ?_)) <;> split_ifs <;> fun_prop
      · simp only [sub_zero, faded_one]
      · simp only [sub_self]
      · rintro _ ⟨t, inside, rfl⟩
        refine ⟨(scores_faded waves inner outer _).trans
          (scores_crossLayer inner outer (unit 1) (unit 1)), ?_⟩
        refine (squares_faded_le inner outer (by linarith [inside.2]) (by linarith [inside.1])).trans
          ((squares_crossLayer inner outer (unit 1) (unit 1)).trans none_turned.symm).le
  · refine ⟨?_, ?_, ?_⟩ <;> ext x <;> simp [faded, other]

/-- **Modulo 97 with every pair seen**, for the plain table of 9,409 units of one size: loss plus
decay is never above its start on some continuous way, for every loss of the scores and every decay
that is not negative. The way ends with at most 194 units that have weights, each of which holds one
wave, with the scores of the table and less than 35 percent of its weight decay. -/
theorem way_to_clock_97 {size : ℝ} (some : size ≠ 0) :
    ∃ finish : Weights (ZMod 97 × ZMod 97) (ZMod 97),
      JoinedIn {weights | ∀ (loss : Scores (ZMod 97) → ℝ) (decay : ℝ), 0 ≤ decay →
        objective loss decay weights ≤ objective loss decay (fullTable size size)}
          (fullTable size size) finish ∧
      layerScores finish = layerScores (fullTable size size) ∧ HoldsWaves finish ∧
      (∃ loud : Finset (ZMod 97 × ZMod 97), #loud ≤ 194 ∧ ∀ unit ∉ loud,
        finish.1 unit = 0 ∧ finish.2.1 unit = 0 ∧ finish.2.2 unit = 0) ∧
      layerSquares finish < 35 / 100 * layerSquares (fullTable (G := ZMod 97) size size) := by
  obtain ⟨finish, joined, waves, ⟨loud, few, quiet⟩, low⟩ :=
    way_to_clock (G := ZMod 97) (by rw [ZMod.card]; norm_num) size size
  have start := squares_crossLayer (G := ZMod 97) size size (first := 1) (second := 1)
    (by simp) (by simp)
  rw [crossLayer_one] at start
  rw [ZMod.card] at few low start
  refine ⟨finish, joined.mono fun weights inside loss decay nonneg => ?_, joined.target_mem.1, waves,
    ⟨loud, by omega, quiet⟩, ?_⟩
  · rw [objective, objective, inside.1]
    have price := mul_le_mul_of_nonneg_left inside.2 (div_nonneg nonneg two_pos.le)
    linarith
  · have positive : 0 < size ^ 2 := by positivity
    rw [start]
    push_cast at low
    linarith

example := way_to_clock_97 (size := 3) (by norm_num)

end Transformer.TwoBases.TableAtRest
