module

public import Mathlib.Analysis.Real.Pi.Bounds
public import Transformer.CapriMilli.Wide.JointTrapLaw
public import Transformer.CapriMilli.Wide.TrainingLaw

/-!
# How unlikely a start near the zero weights is

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `initial`, which
`experiments/capri_milli_v3` and the ten seeds of `experiments/capri_milli_convergence/task.md`
share: the table and the matrices are independent centered Gaussians, at the trained shape all with
the variance `1 / 128`; the offsets start at `0` and the gains at `1`. The theorems are not in the
source.

The traps of `JointTrap*` are balls around weights whose table and matrices are `0`. The theorems on
them say that such a ball has positive probability. Here is a bound from above: that all numbers of
a start are within `1 / 100` of these weights has a probability of at most `10⁻⁴⁰⁵⁶³²`
(`initialLaw_near_silent_le`), because a Gaussian number of the variance `1 / 128` is so small with
a probability below `1 / 10` (`gaussianReal_small_le`), and there are `405632` of them
(`card_decays_ge`). For a run that stays within `1 / 100` of these weights the start is such a
start.

So a trap of this kind plays no part in any recorded run, whatever the exact size of the ball. The
bound says nothing about starts that are further away and end at weights with all logits `0`.
-/

@[expose] public section

open MeasureTheory ProbabilityTheory
open Transformer.Capri (Band Head Layer)
open Transformer.CapriMilli.V3
open Transformer.Grokking.Protocol.AdamConvergence

namespace Transformer.CapriMilli.Wide

/-- **A centered Gaussian number is small with small probability**: at most `2 radius` times the
largest value `1 / √(2 π variance)` of the density. -/
theorem gaussianReal_small_le {variance : NNReal} (variance_pos : 0 < variance) (radius : ℝ) :
    gaussianReal 0 variance (Set.Ioo (-radius) radius) ≤
      ENNReal.ofReal (2 * radius / √(2 * Real.pi * variance)) := by
  have density (value : ℝ) : gaussianPDF 0 variance value ≤
      ENNReal.ofReal (√(2 * Real.pi * variance))⁻¹ := by
    refine ENNReal.ofReal_le_ofReal ?_
    rw [gaussianPDFReal]
    refine mul_le_of_le_one_right (by positivity) (Real.exp_le_one_iff.2 ?_)
    rw [neg_div]
    exact neg_nonpos.2 (by positivity)
  rw [gaussianReal_apply 0 variance_pos.ne']
  refine (lintegral_mono density).trans_eq ?_
  rw [setLIntegral_const, Real.volume_Ioo, ← ENNReal.ofReal_mul (by positivity)]
  congr 1
  ring

/-- All numbers but one for each band and one for each head are decayed. -/
theorem card_coordinate_le_decays (shape : Shape) : Fintype.card (Coordinate shape) ≤
    (Finset.univ.filter fun coordinate : Coordinate shape => decays coordinate = true).card +
      (Fintype.card (Band shape.toShape) +
        Fintype.card (Layer shape.toShape × Head shape.toShape)) := by
  rw [← Finset.card_univ (α := Coordinate shape), ← Finset.card_filter_add_card_filter_not
    (s := Finset.univ) fun coordinate : Coordinate shape => decays coordinate = true]
  refine Nat.add_le_add_left ?_ _
  have inside : (Finset.univ.filter fun coordinate : Coordinate shape =>
      ¬ decays coordinate = true) ⊆ Finset.univ.image Coordinate.offset ∪
        Finset.univ.image fun pair : _ × _ => Coordinate.gain pair.1 pair.2 := by
    intro coordinate member
    have free := (Finset.mem_filter.1 member).2
    cases coordinate with
    | offset band => exact Finset.mem_union_left _ (Finset.mem_image_of_mem _ (Finset.mem_univ _))
    | gain block head =>
      exact Finset.mem_union_right _ (Finset.mem_image.2 ⟨(block, head), Finset.mem_univ _, rfl⟩)
    | _ => exact absurd rfl free
  exact (Finset.card_le_card inside).trans ((Finset.card_union_le _ _).trans
    (add_le_add Finset.card_image_le Finset.card_image_le))

/-- At the trained shape at least `405632` numbers are decayed, and so random at the start. -/
theorem card_decays_ge : 405632 ≤ (Finset.univ.filter fun coordinate : Coordinate trainedShape =>
    decays coordinate = true).card := by
  have rest : Fintype.card (Band trainedShape.toShape) +
      Fintype.card (Layer trainedShape.toShape × Head trainedShape.toShape) = 32 := by
    rw [Fintype.card_prod, Fintype.card_fin, Fintype.card_fin]
    rfl
  have all := card_coordinate_le_decays trainedShape
  rw [card_coordinate_trained, rest] at all
  generalize (Finset.univ.filter fun coordinate : Coordinate trainedShape =>
    decays coordinate = true).card = count at all ⊢
  omega

/-- **A start near the zero weights is unlikely, at every shape**: if a random number of the start
is within `radius` of `0` with a probability of at most `share`, then all numbers are within
`radius` of the center of the trap with a probability of at most `share` to the power of their
number. -/
theorem initialLaw_near_le (shape : Shape) {variance : Coordinate shape → NNReal} {radius : ℝ}
    {share : ENNReal} (each : ∀ coordinate,
      gaussianReal 0 (variance coordinate) (Set.Ioo (-radius) radius) ≤ share) :
    initialLaw decays variance (undecayedStart shape)
      {start | ∀ coordinate, |start coordinate - silentStart shape coordinate| < radius} ≤
        share ^ (Finset.univ.filter fun coordinate : Coordinate shape =>
          decays coordinate = true).card := by
  have each_finite : ∀ coordinate, SigmaFinite (if decays coordinate then
      gaussianReal 0 (variance coordinate) else Measure.dirac (undecayedStart shape coordinate)) :=
    fun coordinate => by split_ifs <;> infer_instance
  have inside : {start : Weights shape | ∀ coordinate,
      |start coordinate - silentStart shape coordinate| < radius} ⊆
        Set.pi Set.univ fun coordinate =>
          if decays coordinate then Set.Ioo (-radius) radius else Set.univ := by
    intro start near coordinate _
    beta_reduce
    split_ifs with decayed
    · have zero : silentStart shape coordinate = 0 := ite_eq_left decayed
      have close := near coordinate
      rw [zero, sub_zero] at close
      exact abs_lt.1 close
    · exact Set.mem_univ _
  have factor (coordinate : Coordinate shape) : (if decays coordinate then
      gaussianReal 0 (variance coordinate) else Measure.dirac (undecayedStart shape coordinate))
        (if decays coordinate then Set.Ioo (-radius) radius else Set.univ) ≤
          if decays coordinate = true then share else 1 := by
    split_ifs
    exacts [each coordinate, prob_le_one]
  refine (measure_mono inside).trans ?_
  rw [initialLaw, Measure.pi_pi]
  refine (Finset.prod_le_prod fun coordinate _ => factor coordinate).trans_eq ?_
  rw [Finset.prod_ite, Finset.prod_const, Finset.prod_const_one, mul_one]

/-- **A start near the zero weights has a probability of at most `10⁻⁴⁰⁵⁶³²`** under the program's
initialization at the trained shape: near means that each number is within `1 / 100` of `0`, or, for
the gains, of `1`. -/
theorem initialLaw_near_silent_le :
    initialLaw decays (programVariance trainedShape) (undecayedStart trainedShape)
      {start | ∀ coordinate, |start coordinate - silentStart trainedShape coordinate| < 1 / 100} ≤
        (1 / 10) ^ 405632 := by
  have small : 2 * (1 / 100) / √(2 * Real.pi * (1 / 128 : NNReal)) ≤ 1 / 10 := by
    rw [div_le_iff₀ (Real.sqrt_pos.2 (by positivity))]
    have root : (1 / 5 : ℝ) ≤ √(2 * Real.pi * (1 / 128 : NNReal)) := by
      refine Real.le_sqrt_of_sq_le ?_
      push_cast
      linarith [Real.pi_gt_d2]
    linarith
  have share : ENNReal.ofReal (1 / 10) = 1 / 10 := by
    rw [ENNReal.ofReal_div_of_pos (by norm_num), ENNReal.ofReal_one]
    norm_num
  refine (initialLaw_near_le trainedShape (share := 1 / 10) fun coordinate => ?_).trans
    (pow_le_pow_right_of_le_one (by norm_num) card_decays_ge)
  have variance_eq : programVariance trainedShape coordinate = 1 / 128 := by
    cases coordinate <;> rfl
  rw [variance_eq]
  exact (gaussianReal_small_le (by positivity) _).trans
    ((ENNReal.ofReal_le_ofReal small).trans_eq share)

/-! The witness: the variance of the program and the radius `1 / 100`. -/

example := gaussianReal_small_le (variance := 1 / 128) (by positivity) (1 / 100)

example := initialLaw_near_le trainedShape (variance := 1) (radius := 1) (share := 1)
  fun _ => prob_le_one

end Transformer.CapriMilli.Wide
