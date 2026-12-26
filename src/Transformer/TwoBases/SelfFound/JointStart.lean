module

public import Transformer.Landscape.SaddleAvoidance.OpenStarts
public import Transformer.TwoBases.SelfFound.JointInvariant
public import Transformer.TwoBases.SelfFound.JointScales

/-!
# Networks with one wave and a table below the loss of the empty network

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`.

* `exists_shifted_start`: for a small weight decay there are scales with which one wave and a table
  have a loss below that of the network without weights, although every answer is off by `shift`.
* `exists_table_at_rest`: so there are scales at which such a network is at rest. The run from the
  first network stays in the family `tableFamily` and ends there.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter Topology
open Transformer.Landscape.SaddleAvoidance
open Transformer.Grokking.FlatSpectrum.DivisionSum

variable {k l : Type*} [Fintype k] [Fintype l]

/-- A network with one wave and a table whose answers are off by `shift`, with a loss below that of
the network without weights. -/
lemma exists_shifted_start {living : Finset (ZMod 97)ˣ} (nonempty : living.Nonempty)
    (place : living ↪ k) (unit : l) {wave : AddChar (ZMod 97) ℂ}
    {shift : ZMod 97} (forward : 0 < (wave shift).re) {decay : ℝ}
    (decay_lt : 6 * decay * (√97 * (wave shift).re) ^ (1 / 3 : ℝ) <
      √living.card * (97 * (wave shift).re ^ 2)) :
    ∃ first second : Fin 3 → ℂ, ∃ size : ℝ, 0 < size ∧
      strength first second = (size : ℂ) * wave shift ∧
      jointLoss decay (tableNetwork wave place unit first second) < 903264 / 2 := by
  have card_pos : (0 : ℝ) < living.card := Nat.cast_pos.mpr nonempty.card_pos
  set root : ℝ := √living.card with hroot
  have root_pos : 0 < root := Real.sqrt_pos.mpr card_pos
  have root_sq : root ^ 2 = living.card := Real.sq_sqrt card_pos.le
  set size : ℝ := √97 * (wave shift).re with hsize
  have size_pos : 0 < size := by positivity
  set level : ℝ := size ^ (1 / 3 : ℝ) with hlevel
  have level_pos : 0 < level := Real.rpow_pos_of_pos size_pos _
  have level_cube : level ^ 3 = size := by
    rw [hlevel, ← Real.rpow_natCast, ← Real.rpow_mul size_pos.le]
    norm_num
  set radius : ℝ := √(level / root) with hradius
  have radius_sq : radius ^ 2 = level / root := Real.sq_sqrt (by positivity)
  have six : radius ^ 3 * (root * radius) ^ 3 = size := by
    calc _ = (radius ^ 2) ^ 3 * root ^ 3 := by ring
      _ = level ^ 3 := by rw [radius_sq]; field_simp
      _ = size := level_cube
  have product : strength ![(radius : ℂ) * wave shift, radius, radius]
      (fun _ => ((root * radius : ℝ) : ℂ)) = (size : ℂ) * wave shift := by
    rw [← six, strength]
    simp only [Matrix.cons_val]
    push_cast
    ring
  refine ⟨_, _, size, size_pos, product, ?_⟩
  rw [jointLoss_tableNetwork place unit, product, Complex.re_ofReal_mul, norm_mul,
    AddChar.norm_apply, mul_one, Complex.norm_real, Real.norm_eq_abs, sq_abs]
  simp only [Matrix.cons_val, norm_mul, AddChar.norm_apply, mul_one, Complex.norm_real,
    Real.norm_eq_abs, mul_pow, sq_abs]
  have gain : √97 * (size * (wave shift).re) = size ^ 2 := by rw [hsize]; ring
  have square : size ^ 2 = 97 * (wave shift).re ^ 2 := by
    rw [hsize, mul_pow, Real.sq_sqrt (by norm_num)]
  have weights : living.card * (radius ^ 2 + radius ^ 2 + radius ^ 2) +
      (root ^ 2 * radius ^ 2 + root ^ 2 * radius ^ 2 + root ^ 2 * radius ^ 2) =
        6 * (root * level) := by
    rw [← root_sq, radius_sq]
    field_simp
    ring
  rw [weights, gain, ← root_sq]
  have less := mul_lt_mul_of_pos_left decay_lt root_pos
  rw [← square] at less
  nlinarith

/-- **One wave and a table have scales at which they rest**, for every nonempty set of denominators
and every weight decay below the bound `decay_lt`. -/
theorem exists_table_at_rest {living : Finset (ZMod 97)ˣ} (nonempty : living.Nonempty)
    (place : living ↪ k) (unit : l) {wave : AddChar (ZMod 97) ℂ} (wave_ne : wave ≠ 1) {decay : ℝ}
    (decay_pos : 0 < decay) (decay_lt : 6 * decay * √97 ^ (1 / 3 : ℝ) < √living.card * 97) :
    ∃ first second : Fin 3 → ℂ,
      gradient (jointLoss decay) (tableNetwork wave place unit first second) = 0 ∧
        jointLoss decay (tableNetwork wave place unit first second) < 903264 / 2 := by
  obtain ⟨first, second, -, -, -, low⟩ := exists_shifted_start nonempty place unit
    (wave := wave) (shift := 0) (by simp) (decay := decay) (by simpa using decay_lt)
  obtain ⟨largest, largest_pos, converge⟩ := exists_tendsto_critical_le
    (analyticOnNhd_jointLoss (k := k) (l := l) decay) (isCompact_jointLoss_le decay_pos
      (jointLoss decay (tableNetwork wave place unit first second)))
  obtain ⟨limit, critical, below, tends⟩ :=
    converge (largest / 2) (half_pos largest_pos) (half_lt_self largest_pos) _ le_rfl
  have maps : Set.MapsTo (gradientStep (jointLoss decay) (largest / 2))
      (tableFamily wave place unit : Set (AllWeights k l)) (tableFamily wave place unit) :=
    fun _ member => gradientStep_mem_tableFamily wave_ne decay _ member
  have inside : limit ∈ tableFamily wave place unit :=
    (tableFamily wave place unit).isClosed_of_finiteDimensional.mem_of_tendsto tends
      (Eventually.of_forall fun step => maps.iterate step
        ((mem_tableFamily wave place unit).mpr ⟨first, second, rfl⟩))
  obtain ⟨last, lastSecond, rfl⟩ := (mem_tableFamily wave place unit).mp inside
  exact ⟨last, lastSecond, critical, below.trans_lt low⟩

/-- The bound on the weight decay holds for the decay `1` and every nonempty table. -/
lemma decay_one_lt {living : Finset (ZMod 97)ˣ} (nonempty : living.Nonempty) :
    6 * 1 * √(97 : ℝ) ^ (1 / 3 : ℝ) < √living.card * 97 := by
  have high : √(97 : ℝ) < 10 := by rw [Real.sqrt_lt' (by norm_num)]; norm_num
  have power : √(97 : ℝ) ^ (1 / 3 : ℝ) ≤ √97 := by
    calc _ ≤ √(97 : ℝ) ^ (1 : ℝ) := Real.rpow_le_rpow_of_exponent_le
          (by rw [Real.one_le_sqrt]; norm_num) (by norm_num)
      _ = _ := Real.rpow_one _
  have one : 1 ≤ √(living.card : ℝ) :=
    Real.one_le_sqrt.mpr (Nat.one_le_cast.mpr nonempty.card_pos)
  linarith

/-- One denominator, one unit in each layer, the first wave and weight decay `1`. -/
example := exists_table_at_rest (k := ({1} : Finset (ZMod 97)ˣ)) (l := Unit)
  (singleton_nonempty 1) (Function.Embedding.refl _) () stdAddChar_ne one_pos
  (decay_one_lt (singleton_nonempty 1))

end Transformer.TwoBases.SelfFound
