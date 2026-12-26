module

public import Transformer.TwoBases.SelfFound.TrainingJoint

/-!
# Weights with some units taken away

Source: the question below which loss a run on `a / b + c` modulo 97 must end with Dirichlet
characters (`EndsMain`), for the training of all units at once in `TrainingJoint`.

* `kept`: the weights with all units outside of two chosen sets set to zero.
* `norm_sq_eq_kept_add`: the weight decay is that of what is kept and that of what is taken away.
* `idle_first_le`, `idle_second_le`: each weight that is taken away is at most as large as all of
  them together.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter Topology
open Transformer.Grokking.FlatSpectrum.DivisionSum

variable {k l : Type*} [Fintype k] [Fintype l]

open scoped Classical in
/-- The weights with the units outside of `first` and `second` set to zero. -/
noncomputable def kept (first : Finset k) (second : Finset l) (weights : AllWeights k l) :
    AllWeights k l := WithLp.toLp 2 fun
  | .inl (j, index) => if j ∈ first then weights (.inl (j, index)) else 0
  | .inr (u, index) => if u ∈ second then weights (.inr (u, index)) else 0

variable (first : Finset k) (second : Finset l)

omit [Fintype k] [Fintype l] in
open scoped Classical in
lemma kept_first (weights : AllWeights k l) (j : k) (index) :
    kept first second weights (.inl (j, index)) =
      if j ∈ first then weights (.inl (j, index)) else 0 := rfl

omit [Fintype k] [Fintype l] in
open scoped Classical in
lemma kept_second (weights : AllWeights k l) (u : l) (index) :
    kept first second weights (.inr (u, index)) =
      if u ∈ second then weights (.inr (u, index)) else 0 := rfl

omit [Fintype k] [Fintype l] in
lemma kept_eq_self {weights : AllWeights k l}
    (firstIdle : ∀ j ∉ first, ∀ index, weights (.inl (j, index)) = 0)
    (secondIdle : ∀ u ∉ second, ∀ index, weights (.inr (u, index)) = 0) :
    kept first second weights = weights := by
  classical
  ext index
  rcases index with ⟨j, index⟩ | ⟨u, index⟩
  · rw [kept_first]
    split_ifs with member
    · rfl
    · exact (firstIdle j member index).symm
  · rw [kept_second]
    split_ifs with member
    · rfl
    · exact (secondIdle u member index).symm

omit [Fintype k] [Fintype l] in
lemma kept_first_idle (weights : AllWeights k l) {j : k} (outside : j ∉ first) (index) :
    kept first second weights (.inl (j, index)) = 0 := by
  classical
  exact ite_eq_right outside

omit [Fintype k] [Fintype l] in
lemma kept_second_idle (weights : AllWeights k l) {u : l} (outside : u ∉ second) (index) :
    kept first second weights (.inr (u, index)) = 0 := by
  classical
  exact ite_eq_right outside

omit [Fintype k] [Fintype l] in
@[fun_prop]
lemma continuous_kept : Continuous fun weights : AllWeights k l => kept first second weights := by
  classical
  refine (PiLp.continuous_toLp 2 _).comp (continuous_pi fun index => ?_)
  rcases index with ⟨j, index⟩ | ⟨u, index⟩
  · by_cases member : j ∈ first
    · simp only [member, ite_true]
      fun_prop
    · simp only [member, ite_false]
      fun_prop
  · by_cases member : u ∈ second
    · simp only [member, ite_true]
      fun_prop
    · simp only [member, ite_false]
      fun_prop

/-- The weight decay of what is kept and of what is taken away. -/
lemma norm_sq_eq_kept_add (weights : AllWeights k l) : ‖weights‖ ^ 2 =
    ‖kept first second weights‖ ^ 2 + ‖weights - kept first second weights‖ ^ 2 := by
  classical
  simp only [EuclideanSpace.norm_sq_eq, ← sum_add_distrib]
  refine sum_congr rfl fun index _ => ?_
  rcases index with ⟨j, index⟩ | ⟨u, index⟩
  · rw [PiLp.sub_apply, kept_first]
    split_ifs <;> simp
  · rw [PiLp.sub_apply, kept_second]
    split_ifs <;> simp

/-- A weight that is taken away is at most the size of all that is taken away. -/
lemma idle_first_le (weights : AllWeights k l) {j : k} (outside : j ∉ first) (index) :
    ‖weights (.inl (j, index))‖ ≤ ‖weights - kept first second weights‖ := by
  have h := PiLp.norm_apply_le (weights - kept first second weights) (.inl (j, index))
  rwa [PiLp.sub_apply, kept_first_idle first second weights outside, sub_zero] at h

lemma idle_second_le (weights : AllWeights k l) {u : l} (outside : u ∉ second) (index) :
    ‖weights (.inr (u, index))‖ ≤ ‖weights - kept first second weights‖ := by
  have h := PiLp.norm_apply_le (weights - kept first second weights) (.inr (u, index))
  rwa [PiLp.sub_apply, kept_second_idle first second weights outside, sub_zero] at h

end Transformer.TwoBases.SelfFound
