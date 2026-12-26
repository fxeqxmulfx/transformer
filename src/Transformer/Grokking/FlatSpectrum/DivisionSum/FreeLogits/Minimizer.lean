module

public import Mathlib.Analysis.Calculus.DerivativeTest
public import Transformer.Grokking.Protocol.AdamConvergence.AnswersSecondDerivative
public import Transformer.Grokking.Protocol.AdamConvergence.Box
public import Transformer.Grokking.Protocol.AdamConvergence.RegionLevel

/-!
# The penalized loss of AdamW has a least point, and it is a second-order limit

Source: `review/flat_spectrum.md`, items WD13 and WD17. The statement is not there.

`loss + ε Σ h` is what AdamW lowers. The penalty `h` grows without a bound at the wall
`decay |θ| = 1`, so for a loss that is not negative the least value is taken inside the box. At such
a point the gradient of the sum is `0`, which is the identity of a limit of AdamW, and no direction
bends down (`exists_least_second_order`). This gives second-order limits with a known energy, where
`adamW_converges_to_second_order` gives those that runs end at, whatever they are.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum.FreeLogits

open Filter Topology
open Transformer.Grokking.FlatSpectrum.Training
open Transformer.Grokking.Protocol.AdamConvergence

/-- **At a local minimum a second derivative is not negative.** -/
theorem second_nonneg_of_isLocalMin {value : ℝ → ℝ} {curvature : ℝ} (least : IsLocalMin value 0)
    (continuous : ContinuousAt value 0) (second : HasDerivAt (deriv value) curvature 0) :
    0 ≤ curvature := by
  by_contra! negative
  have most := isLocalMax_of_deriv_deriv_neg (by rwa [second.deriv]) least.deriv_eq_zero continuous
  have constant : value =ᶠ[𝓝 0] fun _ => value 0 := by
    filter_upwards [least, most] with time lower upper
    exact le_antisymm upper lower
  have flat := constant.deriv.deriv_eq
  rw [second.deriv] at flat
  simp at flat
  exact negative.ne flat

variable {ι : Type*} [Fintype ι] {loss : EuclideanSpace ℝ ι → ℝ} {eps decay : ℝ}

omit [Fintype ι] in
lemma adamPenalty_zero (decay : ℝ) : adamPenalty decay 0 = 0 := by simp [adamPenalty]

/-- The penalized loss at the zero weights is the loss. -/
lemma penalizedLoss_zero : penalizedLoss loss eps decay 0 = loss 0 := by
  simp [penalizedLoss, adamPenalty_zero]

/-- Below the energy of the zero weights every number is away from the wall of the box. -/
lemma decay_mul_abs_le_of_penalizedLoss_le (nonneg : ∀ point, 0 ≤ loss point) (eps_pos : 0 < eps)
    (decay_pos : 0 < decay) {point : EuclideanSpace ℝ ι} (inside : point ∈ decayBox ι decay)
    (low : penalizedLoss loss eps decay point ≤ loss 0) (place : ι) :
    decay * |point place| ≤ 1 - Real.exp (-(decay * (loss 0 / eps) + 1)) := by
  refine decay_mul_abs_le_of_adamPenalty_le decay_pos (inside place) ?_
  have single := Finset.single_le_sum (f := fun place => adamPenalty decay (point place))
    (fun other _ => le_trans (by positivity) (adamPenalty_lower decay_pos (inside other)))
      (Finset.mem_univ place)
  rw [le_div_iff₀ eps_pos]
  have scaled := mul_le_mul_of_nonneg_left single eps_pos.le
  have := nonneg point
  rw [penalizedLoss] at low
  linarith

/-- **The least point of the penalized loss is a second-order limit of AdamW.** For an analytic loss
that is not negative and all `ε, decay > 0` there is a point of the box `decay |x i| < 1` with the
least penalized loss in the box. It satisfies `decay · x i = -g i / (|g i| + ε)`, and the
second-order form is not negative in any direction. -/
theorem exists_least_second_order (analytic : ∀ point, AnalyticAt ℝ loss point)
    (nonneg : ∀ point, 0 ≤ loss point) (eps_pos : 0 < eps) (decay_pos : 0 < decay) :
    ∃ limit : ι → ℝ,
      (∀ other : ι → ℝ, (∀ place, decay * |other place| < 1) →
        penalizedLoss loss eps decay (WithLp.toLp 2 limit) ≤
          penalizedLoss loss eps decay (WithLp.toLp 2 other)) ∧
      (∀ place, decay * limit place =
        -(lossField loss limit place / (|lossField loss limit place| + eps))) ∧
      ∀ direction, 0 ≤ penalizedCurvature (lossField loss) eps decay limit direction := by
  obtain ⟨gap, gap_eq⟩ : ∃ gap, gap = Real.exp (-(decay * (loss 0 / eps) + 1)) := ⟨_, rfl⟩
  have gap_pos : 0 < gap := gap_eq ▸ Real.exp_pos _
  have away {point : EuclideanSpace ℝ ι} (inside : point ∈ decayBox ι decay)
      (low : penalizedLoss loss eps decay point ≤ loss 0) (place : ι) :
      |point place| < (1 - gap / 2) / decay := by
    rw [lt_div_iff₀ decay_pos]
    have := decay_mul_abs_le_of_penalizedLoss_le nonneg eps_pos decay_pos inside low place
    rw [← gap_eq] at this
    linarith
  have radius_nonneg : 0 ≤ (1 - gap / 2) / decay := by
    have : gap ≤ 1 := by
      rw [gap_eq]
      refine Real.exp_le_one_iff.2 ?_
      have := mul_nonneg decay_pos.le (div_nonneg (nonneg 0) eps_pos.le)
      linarith
    exact div_nonneg (by linarith) decay_pos.le
  have radius_lt : decay * ((1 - gap / 2) / decay) < 1 := by
    rw [mul_div_cancel₀ _ decay_pos.ne']
    linarith
  obtain ⟨limit, member, least⟩ := (isCompact_closedBox ι ((1 - gap / 2) / decay)).exists_isMinOn
    ⟨0, fun place => by simpa using radius_nonneg⟩
      (continuousOn_penalizedLoss (eps := eps) analytic decay_pos radius_lt)
  have low : penalizedLoss loss eps decay limit ≤ loss 0 :=
    (least (show (0 : EuclideanSpace ℝ ι) ∈ closedBox ι _ from fun place => by
      simpa using radius_nonneg)).trans_eq penalizedLoss_zero
  have inside : limit ∈ decayBox ι decay := closedBox_subset_decayBox decay_pos.le radius_lt member
  have locally : IsLocalMin (penalizedLoss loss eps decay) limit := by
    have near : ∀ᶠ point : EuclideanSpace ℝ ι in 𝓝 limit, ∀ place,
        |point place| < (1 - gap / 2) / decay :=
      eventually_all.2 fun place => (((PiLp.continuous_apply 2 (fun _ : ι => ℝ) place).abs).tendsto
        limit).eventually_lt_const (away inside low place)
    filter_upwards [near] with point close
    exact least fun place => (close place).le
  have balance : ∀ place, decay * limit place =
      -(gradient loss limit place / (|gradient loss limit place| + eps)) := by
    refine (penalizedGradient_eq_zero_iff eps_pos decay_pos inside).1 ?_
    have derivative := (hasGradientAt_penalizedLoss (eps := eps) decay_pos
      (analytic limit).differentiableAt inside)
    have zero := locally.hasFDerivAt_eq_zero derivative.hasFDerivAt
    exact (InnerProductSpace.toDual ℝ (EuclideanSpace ℝ ι)).map_eq_zero_iff.1 zero
  refine ⟨WithLp.ofLp limit, fun other other_inside => ?_, balance, fun direction => ?_⟩
  · rcases le_total (penalizedLoss loss eps decay (WithLp.toLp 2 other)) (loss 0) with small | large
    · exact least fun place => (away (point := WithLp.toLp 2 other) other_inside small place).le
    · exact low.trans large
  · have line : Continuous fun time : ℝ =>
        (WithLp.toLp 2 (WithLp.ofLp limit + time • direction) : EuclideanSpace ℝ ι) :=
      (PiLp.continuous_toLp 2 _).comp (by fun_prop)
    have start : (WithLp.toLp 2 (WithLp.ofLp limit + (0 : ℝ) • direction) : EuclideanSpace ℝ ι) =
        limit := by simp
    refine second_nonneg_of_isLocalMin (value := fun time : ℝ => penalizedLoss loss eps decay
      (WithLp.toLp 2 (WithLp.ofLp limit + time • direction))) ?_ ?_
        (hasDerivAt_deriv_penalizedLoss (contDiff_iff_contDiffAt.2 fun point =>
          (analytic point).contDiffAt) eps_pos decay_pos balance direction)
    · have moved := (line.tendsto 0).eventually (start.symm ▸ locally)
      filter_upwards [moved] with time above
      simpa only [start] using above
    · exact (hasGradientAt_penalizedLoss decay_pos (analytic limit).differentiableAt
        inside).continuousAt.comp_of_eq line.continuousAt start

/-- The loss `(x₀ x₁ - 1)²`, which is `0` on a whole curve. -/
example := exists_least_second_order analyticAt_product_loss (fun point => sq_nonneg _)
  (eps := 1 / 10) (decay := 1 / 10) (by norm_num) (by norm_num)

end Transformer.Grokking.FlatSpectrum.DivisionSum.FreeLogits
