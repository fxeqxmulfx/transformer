module

public import Mathlib.Analysis.Normed.Module.FiniteDimension
public import Transformer.CapriMilli.V3.Analytic
public import Transformer.CapriMilli.V3.BlindSplits

/-!
# A write that nobody reads keeps the parts of `a` and `b` separate

Source: `experiments/capri_milli_convergence/task.md`, hypothesis A, for the feed-forward networks
of `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`.

A feed-forward network reads the whole row, also what tells the numbers apart, and joins what it
reads. `Separate.add_hidden`: when all it writes at the checkpoint lies in a subspace that no
attention reads, the rows stay `Separate` up to this subspace, and the first changes too.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Capri (Layer Row)
open Landscape.Neural (analyticAt_parameter)

variable {E X : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [NormedAddCommGroup X]
  [NormedSpace ℝ X] {point : E} {unread : Submodule ℝ X}

/-- A subspace that holds all values of a function holds its slopes. -/
lemma fderiv_mem [FiniteDimensional ℝ X] {function : E → X}
    (inside : ∀ value, function value ∈ unread)
    (smooth : DifferentiableAt ℝ function point) (direction : E) :
    fderiv ℝ function point direction ∈ unread := by
  have line : HasDerivAt (fun time : ℝ => point + time • direction) direction 0 := by
    simpa using ((hasDerivAt_id (0 : ℝ)).smul_const direction).const_add point
  have along : HasDerivAt (fun time : ℝ => function (point + time • direction))
      (fderiv ℝ function point direction) 0 := by
    refine HasFDerivAt.comp_hasDerivAt 0 ?_ line
    simpa using smooth.hasFDerivAt
  exact unread.isClosed_of_finiteDimensional.mem_of_tendsto along.tendsto_slope
    (Filter.Eventually.of_forall fun time => unread.smul_mem _
      (unread.sub_mem (inside _) (inside _)))

/-- **A write that stays in the unread rows keeps them separate**, when it reads the row and the
weights by a differentiable map. -/
theorem Separate.add_hidden [FiniteDimensional ℝ X] {family : ZMod 97 → (ZMod 97)ˣ → E → X}
    (separate : Separate unread family point) {write : E × X → X}
    (smooth : ∀ value, DifferentiableAt ℝ write value) (hidden : ∀ row, write (point, row) ∈ unread)
    (scale : ℝ) :
    Separate unread (fun numerator denominator other =>
      family numerator denominator other +
        scale • write (other, family numerator denominator other)) point := by
  have along (numerator : ZMod 97) (denominator : (ZMod 97)ˣ) :=
    (hasFDerivAt_id point).prodMk (separate.differentiable numerator denominator).hasFDerivAt
  have composed (numerator : ZMod 97) (denominator : (ZMod 97)ˣ) :=
    (smooth (point, family numerator denominator point)).hasFDerivAt.comp point
      (along numerator denominator)
  have slope (numerator : ZMod 97) (denominator : (ZMod 97)ˣ) (direction : E) :
      ∃ rest ∈ unread, fderiv ℝ (fun other => family numerator denominator other +
        scale • write (other, family numerator denominator other)) point direction =
          fderiv ℝ (family numerator denominator) point direction +
            scale • fderiv ℝ write (point, family numerator denominator point) (direction, 0) +
              rest := by
    refine ⟨scale • fderiv ℝ write (point, family numerator denominator point)
      (0, fderiv ℝ (family numerator denominator) point direction), unread.smul_mem _ ?_, ?_⟩
    · have inner := (smooth (point, family numerator denominator point)).hasFDerivAt.comp
        (family numerator denominator point)
        ((hasFDerivAt_const point (family numerator denominator point)).prodMk (hasFDerivAt_id _))
      have member := fderiv_mem (function := fun row => write (point, row)) hidden
        inner.differentiableAt (fderiv ℝ (family numerator denominator) point direction)
      rwa [show fderiv ℝ (fun row => write (point, row))
        (family numerator denominator point) = _ from inner.fderiv] at member
    · have total := ((separate.differentiable numerator denominator).hasFDerivAt.add
        ((composed numerator denominator).const_smul scale)).fderiv
      rw [show fderiv ℝ (fun other => family numerator denominator other +
        scale • write (other, family numerator denominator other)) point = _ from total]
      have whole : (direction, fderiv ℝ (family numerator denominator) point direction) =
          (direction, (0 : X)) + ((0 : E), fderiv ℝ (family numerator denominator) point
            direction) := by
        simp
      simp only [add_apply, smul_apply,
        ContinuousLinearMap.comp_apply, ContinuousLinearMap.prod_apply,
          ContinuousLinearMap.id_apply]
      rw [whole, map_add, smul_add, add_assoc]
  refine ⟨fun numerator denominator => (separate.differentiable _ _).add
    ((composed numerator denominator).differentiableAt.const_smul scale),
    fun first second one other alike => ?_, ?_, fun first second one other alike direction => ?_⟩
  · rw [add_sub_add_comm]
    exact unread.add_mem (separate.near first second one other alike)
      (unread.sub_mem (unread.smul_mem _ (hidden _)) (unread.smul_mem _ (hidden _)))
  · exact separate.apart.imp (fun equal first second one alike => by rw [equal first
      second one alike]) fun equal first one other => by rw [equal first one other]
  · obtain ⟨rest, member, value⟩ := slope first one direction
    obtain ⟨restSecond, memberSecond, valueSecond⟩ := slope second other direction
    obtain ⟨restThird, memberThird, valueThird⟩ := slope second one direction
    obtain ⟨restFourth, memberFourth, valueFourth⟩ := slope first other direction
    have total := unread.add_mem (separate.mixed first second one other alike direction)
      (unread.sub_mem (unread.add_mem member memberSecond)
        (unread.add_mem memberThird memberFourth))
    rw [value, valueSecond, valueThird, valueFourth]
    rcases separate.apart with equal | equal
    · rw [equal first second one alike, equal first second other alike]
      convert total using 1
      abel
    · rw [equal first one other, equal second one other]
      convert total using 1
      abel

example := (splits_sum.separate (unread := ⊤)).add_hidden (write := fun input => input.1 * input.2)
  (fun _ => by fun_prop) (fun _ => Submodule.mem_top) 2

variable {shape : Shape}

/-- What the feed-forward network of a block writes, as a function of the weights and the row. -/
lemma differentiableAt_feedForwardWrite (activationBound : ℝ) (block : Layer shape.toShape)
    (input : EuclideanSpace ℝ (Coordinate shape) × Row shape.toShape ℝ) :
    DifferentiableAt ℝ (fun other : EuclideanSpace ℝ (Coordinate shape) × Row shape.toShape ℝ =>
      feedForwardWrite activationBound (WithLp.ofLp other.1) block other.2) input :=
  differentiableAt_pi.2 fun channel => (analyticAt_feedForwardWrite activationBound
    (weights := fun other : EuclideanSpace ℝ (Coordinate shape) × Row shape.toShape ℝ =>
      WithLp.ofLp other.1)
    (fun coordinate => (analyticAt_parameter coordinate input.1).comp analyticAt_fst) block
    (fun channel => ((ContinuousLinearMap.proj (R := ℝ) (φ := fun _ => ℝ)
      channel).analyticAt _).comp analyticAt_snd) channel).differentiableAt

end Transformer.CapriMilli.V3
