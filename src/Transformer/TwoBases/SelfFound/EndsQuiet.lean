module

public import Transformer.TwoBases.SelfFound.EndsKept
public import Transformer.TwoBases.SelfFound.JointQuiet
public import Transformer.TwoBases.SelfFound.JointSmooth

/-!
# Units without weights stay without a say, for any number of living units

Source: the question below which loss a run on `a / b + c` modulo 97 must end with Dirichlet
characters (`EndsMain`), for the training of all units at once in `TrainingJoint`. `JointQuiet` has
this for one living unit in the second layer.

* `norm_jointScores_sub_kept_le`: without some units the scores change by at most a cube of what is
  taken away.
* `eventually_kept_le`: so near a network in which these units have no weights the loss is at least
  that of the kept weights plus `decay / 4` times the squares of what is taken away.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter Topology
open Transformer.Grokking.FlatSpectrum.DivisionSum

variable {k l : Type*} [Fintype k] [Fintype l] (first : Finset k) (second : Finset l)

/-- **The scores without the units that are taken away**: the difference has three weights of such
a unit in every term. -/
lemma norm_jointScores_sub_kept_le {weights : AllWeights k l} {most : ℝ} (most_nonneg : 0 ≤ most)
    (weight_le : ∀ index, ‖weights index‖ ≤ most) (question : Question) (candidate : ZMod 97) :
    ‖jointScores weights question candidate -
        jointScores (kept first second weights) question candidate‖ ≤
      Fintype.card l * (97 * Fintype.card k) *
        (most ^ 3 * ‖weights - kept first second weights‖ ^ 3) := by
  classical
  let term (weights : AllWeights k l) : l → ZMod 97 → k → ℂ := fun u i j => reads weights u i *
    (numerators weights j question.1.1 * denominators weights j question.1.2 * writes weights j i) *
      summands weights u question.2 * outs weights u candidate
  have all (weights : AllWeights k l) : jointScores weights question candidate =
      ∑ u, ∑ i, ∑ j, term weights u i j := by
    simp only [jointScores, twoLayerScores, term, sum_mul, mul_sum, reads, numerators,
      denominators, writes, summands, outs]
  have chosen (u : l) (i : ZMod 97) (j : k) : term (kept first second weights) u i j =
      if u ∈ second ∧ j ∈ first then term weights u i j else 0 := by
    simp only [term, reads, numerators, denominators, writes, summands, outs, kept_first,
      kept_second]
    by_cases hu : u ∈ second <;> by_cases hj : j ∈ first <;> simp [hu, hj]
  set rest := ‖weights - kept first second weights‖ with hrest
  have rest_nonneg : 0 ≤ rest := norm_nonneg _
  have triple {x y z t : ℝ} (hx : 0 ≤ x) (hy : 0 ≤ y) (hz : 0 ≤ z) (hxt : x ≤ t) (hyt : y ≤ t)
      (hzt : z ≤ t) : x * y * z ≤ t ^ 3 := by
    have ht := hx.trans hxt
    calc x * y * z ≤ t * t * t :=
          mul_le_mul (mul_le_mul hxt hyt hy ht) hzt hz (mul_nonneg ht ht)
      _ = t ^ 3 := by ring
  have bound (u : l) (i : ZMod 97) (j : k) :
      ‖term weights u i j - term (kept first second weights) u i j‖ ≤ most ^ 3 * rest ^ 3 := by
    rw [chosen]
    split_ifs with h
    · rw [sub_self, norm_zero]
      positivity
    · rw [sub_zero]
      have split : ‖term weights u i j‖ = (‖reads weights u i‖ * ‖summands weights u question.2‖ *
          ‖outs weights u candidate‖) * (‖numerators weights j question.1.1‖ *
            ‖denominators weights j question.1.2‖ * ‖writes weights j i‖) := by
        simp only [term, norm_mul]
        ring
      have firstAll := triple (norm_nonneg _) (norm_nonneg _) (norm_nonneg _)
        (weight_le (.inl (j, .inl question.1.1))) (weight_le (.inl (j, .inr (.inl question.1.2))))
        (weight_le (.inl (j, .inr (.inr i))))
      have secondAll := triple (norm_nonneg _) (norm_nonneg _) (norm_nonneg _)
        (weight_le (.inr (u, .inl i))) (weight_le (.inr (u, .inr (.inl question.2))))
        (weight_le (.inr (u, .inr (.inr candidate))))
      rw [split]
      rcases not_and_or.mp h with hu | hj
      · have := triple (norm_nonneg _) (norm_nonneg _) (norm_nonneg _)
          (idle_second_le first second weights hu (.inl i))
          (idle_second_le first second weights hu (.inr (.inl question.2)))
          (idle_second_le first second weights hu (.inr (.inr candidate)))
        calc _ ≤ rest ^ 3 * most ^ 3 := mul_le_mul this firstAll (by positivity) (by positivity)
          _ = _ := mul_comm _ _
      · have := triple (norm_nonneg _) (norm_nonneg _) (norm_nonneg _)
          (idle_first_le first second weights hj (.inl question.1.1))
          (idle_first_le first second weights hj (.inr (.inl question.1.2)))
          (idle_first_le first second weights hj (.inr (.inr i)))
        exact mul_le_mul secondAll this (by positivity) (by positivity)
  rw [all, all, ← sum_sub_distrib]
  simp only [← sum_sub_distrib]
  refine (norm_sum_le_of_le _ fun u _ => norm_sum_le_of_le _ fun i _ =>
    norm_sum_le_of_le _ fun j _ => bound u i j).trans_eq ?_
  simp only [sum_const, card_univ, nsmul_eq_mul, ZMod.card]
  push_cast
  ring

/-- **Units without weights stay without a say.** Let the units outside of `first` and `second` have
no weights at `point`. Near it, taking their weights away lowers the loss by at least `decay / 4`
times the squares of these weights. -/
theorem eventually_kept_le {point : AllWeights k l} (quiet : kept first second point = point)
    {decay : ℝ} (decay_pos : 0 < decay) : ∀ᶠ weights in 𝓝 point,
      jointLoss decay (kept first second weights) +
        decay / 4 * ‖weights - kept first second weights‖ ^ 2 ≤ jointLoss decay weights := by
  let miss (weights : AllWeights k l) (question : Question) (candidate : ZMod 97) : ℂ :=
    jointScores weights question candidate - if candidate = answer question then 1 else 0
  set most : ℝ := ‖point‖ + 1 with hmost
  have most_pos : 0 < most := by positivity
  set chances : ℝ := Fintype.card l * (97 * Fintype.card k) * most ^ 3 with hchances
  have chances_nonneg : 0 ≤ chances := by positivity
  set reach : ℝ := ∑ question, ∑ candidate, ‖miss point question candidate‖ + 1 with hreach
  have reach_pos : 0 < reach := by positivity
  have missContinuous (question : Question) (candidate : ZMod 97) :
      Continuous fun weights : AllWeights k l =>
        ‖miss (kept first second weights) question candidate‖ :=
    (((contDiff_jointScores question candidate).continuous.comp (continuous_kept first second)).sub
      continuous_const).norm
  have bounded : ∀ᶠ weights in 𝓝 point,
      ∑ question, ∑ candidate, ‖miss (kept first second weights) question candidate‖ < reach := by
    have h : Continuous fun weights : AllWeights k l =>
        ∑ question, ∑ candidate, ‖miss (kept first second weights) question candidate‖ :=
      continuous_finsetSum _ fun question _ => continuous_finsetSum _ fun candidate _ =>
        missContinuous question candidate
    refine (h.tendsto point).eventually_lt_const ?_
    rw [quiet, hreach]
    exact lt_add_one _
  have small : ∀ᶠ weights in 𝓝 point,
      reach * chances * ‖weights - kept first second weights‖ < decay / 4 := by
    have h : Continuous fun weights : AllWeights k l =>
        reach * chances * ‖weights - kept first second weights‖ :=
      continuous_const.mul (continuous_id.sub (continuous_kept first second)).norm
    refine (h.tendsto point).eventually_lt_const ?_
    rw [quiet, sub_self, norm_zero, mul_zero]
    positivity
  filter_upwards [small, bounded, Metric.ball_mem_nhds point one_pos] with weights hsmall hreached
    near
  have weight_le (index) : ‖weights index‖ ≤ most := by
    refine (PiLp.norm_apply_le weights index).trans ?_
    have h := norm_sub_norm_le weights point
    rw [Metric.mem_ball, dist_eq_norm] at near
    linarith
  set rest := ‖weights - kept first second weights‖ with hrest
  have rest_nonneg : 0 ≤ rest := norm_nonneg _
  have cell (question : Question) (candidate : ZMod 97) :
      ‖miss (kept first second weights) question candidate‖ ^ 2 -
        2 * (‖miss (kept first second weights) question candidate‖ * (chances * rest ^ 3)) ≤
          ‖miss weights question candidate‖ ^ 2 := by
    have change := norm_jointScores_sub_kept_le first second most_pos.le weight_le question
      candidate
    have apart : ‖miss (kept first second weights) question candidate -
        miss weights question candidate‖ ≤ chances * rest ^ 3 := by
      rw [norm_sub_rev]
      refine le_of_eq_of_le (congrArg norm ?_) (change.trans_eq (by rw [hchances]; ring))
      simp only [miss]
      ring
    have gap := (norm_sub_norm_le (miss (kept first second weights) question candidate)
      (miss weights question candidate)).trans apart
    have := norm_nonneg (miss (kept first second weights) question candidate)
    nlinarith [sq_nonneg (‖miss (kept first second weights) question candidate‖ -
      ‖miss weights question candidate‖), mul_le_mul_of_nonneg_left gap this]
  have error : jointError (kept first second weights) - reach * (chances * rest ^ 3) ≤
      jointError weights := by
    have h := sum_le_sum fun question (_ : question ∈ univ) =>
      sum_le_sum fun candidate (_ : candidate ∈ univ) => cell question candidate
    simp only [sum_sub_distrib, ← mul_sum, ← sum_mul] at h
    have cost := mul_le_mul_of_nonneg_right hreached.le
      (by positivity : 0 ≤ chances * rest ^ 3)
    unfold jointError
    linarith
  have cost : reach * (chances * rest ^ 3) ≤ decay / 4 * rest ^ 2 := by
    calc _ = reach * chances * rest * rest ^ 2 := by ring
      _ ≤ _ := mul_le_mul_of_nonneg_right hsmall.le (sq_nonneg rest)
  rw [jointLoss, jointLoss, norm_sq_eq_kept_add first second weights]
  linarith

/-- Around a network with one unit in each layer, all of whose weights are `1`, at widths `97` and
`97` and weight decay `1`. -/
example := eventually_kept_le (k := Fin 97) (l := Fin 97) {0} {0}
  (point := kept {0} {0} (WithLp.toLp 2 fun _ => 1))
  (kept_eq_self _ _ (fun _ outside index => kept_first_idle _ _ _ outside index)
    fun _ outside index => kept_second_idle _ _ _ outside index) one_pos

end Transformer.TwoBases.SelfFound
