module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors.Reflected
public import Transformer.Grokking.Protocol.AdamConvergence.RegionLevel

/-!
# A region of weights of two real units in which a seen question is answered wrongly

Source: the task `(a / b + c) mod 97` of `experiments/capri_milli_v3/README.md`; `review/flat_spectrum.md`,
items WD13 and WD17, for the energy that AdamW lowers. The region is not there.

`turnedRegion` are the weights with an energy of at most `46 / count` at which the determinant of the
summand `0` is not positive and that of the summand `1` is not negative. The seen set has the six pairs of
`fewPairs`.

* The determinants are not `0` in the region, because the energy is at least `47 / count` where one of
  them is (`turns_ne_zero`). So one of four seen questions is answered wrongly (`exists_wrong_of_mem`).
* The region is compact, and the energy on its frontier is at least `46 / count` (`turnedRegion_walled`).
  So a run with a small rate that starts deep enough inside stays inside.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors

open Filter Topology
open Transformer.Grokking.FlatSpectrum Transformer.Grokking.FlatSpectrum.Training
open Transformer.Grokking.Protocol.AdamConvergence

attribute [local instance] fact97

variable {asked : Set (ZMod 97 × ZMod 97)} {count eps decay : ℝ}

/-- The weights with an energy of at most `46 / count` whose summands `0` and `1` have determinants of
different signs, or `0`. -/
noncomputable def turnedRegion (asked : Set (ZMod 97 × ZMod 97)) (count eps decay : ℝ) :
    Set (EuclideanSpace ℝ (RealPlace (ZMod 97) Pair (Fin 2))) :=
  levelRegion (realWaveLoss (askedQuestions asked) count) (fun _ => true) eps decay 0 (46 / count) ∩
    {point | turnOf point.ofLp 0 ≤ 0 ∧ 0 ≤ turnOf point.ofLp 1}

lemma continuous_turnOf (summand : ZMod 97) : Continuous
    fun point : EuclideanSpace ℝ (RealPlace (ZMod 97) Pair (Fin 2)) => turnOf point.ofLp summand := by
  unfold turnOf
  fun_prop

lemma analyticAt_realWaveLoss {width : Type*} [Fintype width] (Ω : Set Question) (count : ℝ)
    (point : EuclideanSpace ℝ (RealPlace (ZMod 97) Pair width)) :
    AnalyticAt ℝ (realWaveLoss Ω count) point := by
  rw [realWaveLoss_eq]
  exact (analyticAt_realPairLoss _ _ point).div_const

/-- Where the energy is at most `46 / count`, no summand of the two has the determinant `0`. -/
lemma turns_ne_zero (few : fewPairs ⊆ asked) (count_pos : 0 < count) (eps_pos : 0 < eps)
    (decay_pos : 0 < decay) {point : EuclideanSpace ℝ (RealPlace (ZMod 97) Pair (Fin 2))}
    (inside : ∀ place, decay * |point place| < 1)
    (low : energy (realWaveLoss (askedQuestions asked) count) (fun _ => true) eps decay point ≤
      46 / count) : turnOf point.ofLp 0 ≠ 0 ∧ turnOf point.ofLp 1 ≠ 0 := by
  have loss_le := (loss_le_energy (loss := realWaveLoss (askedQuestions asked) count)
    (decays := fun _ => true) eps_pos.le decay_pos fun place _ => inside place).trans low
  rw [realWaveLoss, div_le_div_iff_of_pos_right count_pos] at loss_le
  constructor <;> intro flat
  · have := loss_ge_of_turn_eq_zero (asked := asked) (quotient := 1) flat
      (few (by simp [fewPairs])) (few (by simp [fewPairs, show (1 + 24 : ZMod 97) = 25 by decide]))
    linarith
  · have := loss_ge_of_turn_eq_zero (asked := asked) (quotient := 0) flat
      (few (by simp [fewPairs])) (few (by simp [fewPairs]))
    linarith

/-- **In the region one of four seen questions is answered wrongly.** -/
lemma exists_wrong_of_mem (few : fewPairs ⊆ asked) (count_pos : 0 < count) (eps_pos : 0 < eps)
    (decay_pos : 0 < decay) {point : EuclideanSpace ℝ (RealPlace (ZMod 97) Pair (Fin 2))}
    (member : point ∈ turnedRegion asked count eps decay) :
    ∃ question ∈ askedQuestions asked, ¬ Answers (realOutput point.ofLp) question := by
  obtain ⟨⟨inside, -, low⟩, down, up⟩ := member
  obtain ⟨first, second⟩ := turns_ne_zero few count_pos eps_pos decay_pos
    (fun place => inside place rfl) low
  obtain ⟨question, among, wrong⟩ := exists_wrong_of_turns (lt_of_le_of_ne down first)
    (lt_of_le_of_ne up second.symm) (first := (0, 1)) (second := (1, 1)) (by simp)
  refine ⟨question, ?_, wrong⟩
  simp only [Set.mem_insert_iff, Set.mem_singleton_iff] at among
  rcases among with rfl | rfl | rfl | rfl <;> exact few (by simp [fewPairs])

/-- **The region is compact, and the energy on its frontier is `46 / count` or more.** -/
lemma turnedRegion_walled (few : fewPairs ⊆ asked) (count_pos : 0 < count) (eps_pos : 0 < eps)
    (decay_pos : 0 < decay) : IsCompact (turnedRegion asked count eps decay) ∧
      (∀ point, (∀ place, decay * |point place| < 1) → turnOf point.ofLp 0 < 0 →
        0 < turnOf point.ofLp 1 → energy (realWaveLoss (askedQuestions asked) count) (fun _ => true)
          eps decay point < 46 / count → point ∈ interior (turnedRegion asked count eps decay)) ∧
      ∀ point ∈ frontier (turnedRegion asked count eps decay), 46 / count ≤
        energy (realWaveLoss (askedQuestions asked) count) (fun _ => true) eps decay point := by
  have continuous : Continuous (realWaveLoss (width := Fin 2) (askedQuestions asked) count) :=
    continuous_iff_continuousAt.2 fun point => (analyticAt_realWaveLoss _ _ point).continuousAt
  have nonneg (point : EuclideanSpace ℝ (RealPlace (ZMod 97) Pair (Fin 2))) :
      0 ≤ realWaveLoss (askedQuestions asked) count point := by
    rw [realWaveLoss, fitLoss, frobeniusSq]
    positivity
  have closed : IsClosed {point : EuclideanSpace ℝ (RealPlace (ZMod 97) Pair (Fin 2)) |
      turnOf point.ofLp 0 ≤ 0 ∧ 0 ≤ turnOf point.ofLp 1} :=
    (isClosed_le (continuous_turnOf 0) continuous_const).inter
      (isClosed_le continuous_const (continuous_turnOf 1))
  have compact : IsCompact (turnedRegion asked count eps decay) :=
    (isCompact_levelRegion continuous eps_pos decay_pos nonneg _ _ _).inter_right closed
  have inner (point : EuclideanSpace ℝ (RealPlace (ZMod 97) Pair (Fin 2)))
      (inside : ∀ place, decay * |point place| < 1) (down : turnOf point.ofLp 0 < 0)
      (up : 0 < turnOf point.ofLp 1) (low : energy (realWaveLoss (askedQuestions asked) count)
        (fun _ => true) eps decay point < 46 / count) :
      point ∈ interior (turnedRegion asked count eps decay) := by
    rw [turnedRegion, interior_inter]
    refine ⟨mem_interior_levelRegion continuous decay_pos (fun place _ => inside place) (by simp) low,
      mem_interior_iff_mem_nhds.2 ?_⟩
    filter_upwards [(continuous_turnOf 0).continuousAt.eventually_lt_const down,
      (continuous_turnOf 1).continuousAt.eventually_const_lt up] with nearby first second
    exact ⟨first.le, second.le⟩
  refine ⟨compact, inner, fun point member => ?_⟩
  by_contra! low
  obtain ⟨⟨inside, -, _⟩, down, up⟩ := compact.isClosed.frontier_subset member
  obtain ⟨first, second⟩ := turns_ne_zero few count_pos eps_pos decay_pos
    (fun place => inside place rfl) low.le
  exact member.2 (inner point (fun place => inside place rfl) (lt_of_le_of_ne down first)
    (lt_of_le_of_ne up second.symm) low)

end Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors
