module

public import Transformer.CapriMilli.V3.Division
public import Mathlib.Analysis.Calculus.FDeriv.Pi
public import Mathlib.Analysis.Calculus.FDeriv.Prod

/-!
# Quantities whose first change has a part of `a` and a part of `b`, but no part of both

Source: `experiments/capri_milli_convergence/task.md`, hypothesis A, for the network of
`experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`.

Everything that the network computes for the question `a, b, c` depends on `a`, on `b` and on the
weights. Hold `c`, and take such a quantity as a `family` over `a` and `b` of functions of the
weights. Two statements about it at one checkpoint:

* `Splits`: there it depends on `a` only through whether `a = 0`, and not on `b`; and when the
  weights begin to move, its change is a part of `a` plus a part of `b`, for `a` among the nonzero
  numbers.
* `Separate unread`: the same up to rows of a subspace `unread`, and at the checkpoint it depends on
  one of the two numbers only.

A differentiable map keeps `Splits` (`Splits.map`), for its slope is taken where the family has one
value. That is the whole reason why a first change cannot join `a` and `b`. A matrix that does not
read `unread` turns `Separate` into `Splits` (`Separate.dense`), and a write into `unread` keeps
`Separate` (`Separate.add_hidden`, in `BlindHidden`).
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Landscape.Neural (dense)

variable {E X Y : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [NormedAddCommGroup X]
  [NormedSpace ℝ X] [NormedAddCommGroup Y] [NormedSpace ℝ Y] {point : E}

/-- Both numbers are `0`, or neither is. -/
def Alike (first second : ZMod 97) : Prop := first = 0 ↔ second = 0

/-- At `point` the family knows only whether `a = 0`, and its first change is a part of `a` plus a
part of `b`: exchanging `b` between two alike `a` leaves the sum of the changes. -/
structure Splits (family : ZMod 97 → (ZMod 97)ˣ → E → X) (point : E) : Prop where
  differentiable : ∀ numerator denominator, DifferentiableAt ℝ (family numerator denominator) point
  same : ∀ first second one other, Alike first second →
    family first one point = family second other point
  mixed : ∀ first second one other, Alike first second → ∀ direction,
    fderiv ℝ (family first one) point direction + fderiv ℝ (family second other) point direction =
      fderiv ℝ (family second one) point direction + fderiv ℝ (family first other) point direction

/-- The same up to a subspace `unread`; and at `point` the family depends on `a` only, or on `b` and
whether `a = 0` only. -/
structure Separate (unread : Submodule ℝ X) (family : ZMod 97 → (ZMod 97)ˣ → E → X) (point : E) :
    Prop where
  differentiable : ∀ numerator denominator, DifferentiableAt ℝ (family numerator denominator) point
  near : ∀ first second one other, Alike first second →
    family first one point - family second other point ∈ unread
  apart : (∀ first second one, Alike first second →
    family first one point = family second one point) ∨
      ∀ first one other, family first one point = family first other point
  mixed : ∀ first second one other, Alike first second → ∀ direction,
    fderiv ℝ (family first one) point direction + fderiv ℝ (family second other) point direction -
      (fderiv ℝ (family second one) point direction +
        fderiv ℝ (family first other) point direction) ∈ unread

/-- **A differentiable map keeps the split**: its slope is taken where the family has one value. -/
theorem Splits.map {family : ZMod 97 → (ZMod 97)ˣ → E → X}
    (splits : Splits family point) {map : X → Y} (smooth : ∀ value, DifferentiableAt ℝ map value) :
    Splits (fun numerator denominator other => map (family numerator denominator other)) point where
  differentiable numerator denominator :=
    (smooth _).comp point (splits.differentiable numerator denominator)
  same first second one other alike := congrArg map (splits.same first second one other alike)
  mixed first second one other alike direction := by
    have chain (numerator : ZMod 97) (denominator : (ZMod 97)ˣ) :
        fderiv ℝ (fun other => map (family numerator denominator other)) point direction =
          fderiv ℝ map (family numerator denominator point)
            (fderiv ℝ (family numerator denominator) point direction) := by
      have composed := (smooth (family numerator denominator point)).hasFDerivAt.comp point
        (splits.differentiable numerator denominator).hasFDerivAt
      rw [show fderiv ℝ (fun other => map (family numerator denominator other)) point = _ from
        composed.fderiv]
      rfl
    rw [chain, chain, chain, chain, splits.same second first other one alike.symm,
      splits.same second first one one alike.symm, splits.same first first other one Iff.rfl,
      ← map_add, ← map_add, splits.mixed first second one other alike direction]

/-- What does not depend on `a` and `b` splits. -/
theorem Splits.const {function : E → X} (smooth : DifferentiableAt ℝ function point) :
    Splits (fun _ _ => function) point :=
  ⟨fun _ _ => smooth, fun _ _ _ _ _ => rfl, fun _ _ _ _ _ _ => rfl⟩

theorem Splits.prodMk {family : ZMod 97 → (ZMod 97)ˣ → E → X}
    {second : ZMod 97 → (ZMod 97)ˣ → E → Y}
    (splits : Splits family point) (other : Splits second point) :
    Splits (fun numerator denominator place =>
      (family numerator denominator place, second numerator denominator place)) point where
  differentiable numerator denominator :=
    (splits.differentiable numerator denominator).prodMk
      (other.differentiable numerator denominator)
  same first next one another alike :=
    Prod.ext (splits.same first next one another alike) (other.same first next one another alike)
  mixed first next one another alike direction := by
    have pair (numerator : ZMod 97) (denominator : (ZMod 97)ˣ) :=
      DifferentiableAt.fderiv_prodMk (splits.differentiable numerator denominator)
        (other.differentiable numerator denominator)
    simp only [pair, ContinuousLinearMap.prod_apply, Prod.mk_add_mk,
      splits.mixed first next one another alike direction,
      other.mixed first next one another alike direction]

theorem Splits.pi {index : Type*} [Fintype index] {family : ZMod 97 → (ZMod 97)ˣ → E → index → X}
    (splits : ∀ place, Splits (fun numerator denominator other =>
      family numerator denominator other place) point) : Splits family point where
  differentiable numerator denominator :=
    differentiableAt_pi.2 fun place => (splits place).differentiable numerator denominator
  same first second one other alike :=
    funext fun place => (splits place).same first second one other alike
  mixed first second one other alike direction := by
    have parts (numerator : ZMod 97) (denominator : (ZMod 97)ˣ) :=
      fderiv_pi fun place => (splits place).differentiable numerator denominator
    funext place
    simp only [parts, ContinuousLinearMap.coe_pi', Pi.add_apply]
    exact (splits place).mixed first second one other alike direction

variable {unread : Submodule ℝ X}

/-- What splits is separate, up to nothing at all. -/
theorem Splits.separate {family : ZMod 97 → (ZMod 97)ˣ → E → X} (splits : Splits family point) :
    Separate unread family point where
  differentiable := splits.differentiable
  near first second one other alike := by
    rw [splits.same first second one other alike, sub_self]
    exact unread.zero_mem
  apart := .inl fun first second one alike => splits.same first second one one alike
  mixed first second one other alike direction := by
    rw [splits.mixed first second one other alike direction, sub_self]
    exact unread.zero_mem

theorem Separate.add_smul {family write : ZMod 97 → (ZMod 97)ˣ → E → X}
    (separate : Separate unread family point) (splits : Splits write point) (scale : ℝ) :
    Separate unread (fun numerator denominator other =>
      family numerator denominator other + scale • write numerator denominator other) point := by
  have slope (numerator : ZMod 97) (denominator : (ZMod 97)ˣ) (direction : E) :
      fderiv ℝ (fun other => family numerator denominator other +
        scale • write numerator denominator other) point direction =
          fderiv ℝ (family numerator denominator) point direction +
            scale • fderiv ℝ (write numerator denominator) point direction := by
    have total := (separate.differentiable numerator denominator).hasFDerivAt.add
      ((splits.differentiable numerator denominator).hasFDerivAt.const_smul scale)
    rw [show fderiv ℝ (fun other => family numerator denominator other +
      scale • write numerator denominator other) point = _ from total.fderiv]
    rfl
  refine ⟨fun numerator denominator => (separate.differentiable _ _).add
    ((splits.differentiable _ _).const_smul scale), fun first second one other alike => ?_, ?_,
    fun first second one other alike direction => ?_⟩
  · rw [splits.same first second one other alike, add_sub_add_right_eq_sub]
    exact separate.near first second one other alike
  · exact separate.apart.imp
      (fun equal first second one alike => by
        rw [equal first second one alike, splits.same first second one one alike])
      fun equal first one other => by
        rw [equal first one other, splits.same first first one other Iff.rfl]
  · have writes := congrArg (scale • ·) (splits.mixed first second one other alike direction)
    simp only [smul_add] at writes
    have total := separate.mixed first second one other alike direction
    rw [slope, slope, slope, slope]
    convert total using 1
    rw [add_add_add_comm, writes, add_add_add_comm (fderiv ℝ (family second one) point direction),
      add_sub_add_right_eq_sub]

/-! The witnesses: the sum of a part of `a` and a part of `b`, both times one weight that is `0`. -/

theorem splits_sum : Splits (fun (numerator : ZMod 97) (denominator : (ZMod 97)ˣ) (weight : ℝ) =>
    weight * (numerator.val + (denominator : ZMod 97).val)) 0 where
  differentiable _ _ := by fun_prop
  same _ _ _ _ _ := by simp
  mixed first second one other _ direction := by
    have slope (value : ℝ) : fderiv ℝ (fun weight : ℝ => weight * value) 0 direction =
        direction * value := by
      rw [show fderiv ℝ (fun weight : ℝ => weight * value) 0 = _ from
        ((hasDerivAt_id (0 : ℝ)).mul_const value).hasFDerivAt.fderiv]
      simp
    simp only [slope]
    ring

example := splits_sum.map (map := Real.exp) fun _ => Real.differentiableAt_exp

example := splits_sum.prodMk splits_sum

example := splits_sum.separate (unread := ⊥)

example := (splits_sum.separate (unread := ⊥)).add_smul splits_sum 2

end Transformer.CapriMilli.V3
