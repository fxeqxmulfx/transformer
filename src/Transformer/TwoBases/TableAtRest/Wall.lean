module

public import Transformer.TwoBases.TableAtRest.Beside

/-!
# Silent units beside any layer are walled in by the weight decay

Source: `experiments/capri_milli_convergence/task.md`, *What is known*, 2 and 3. The clock might come
from units that are silent while the table stands. The loss is the mean cross-entropy on the seen
pairs, `N` in number, plus `decay / 2` times the squares of the weights.

* `objective_lt_beside`: new units whose squares sum to less than `27 / 8 · decay² · N` raise loss
  plus decay, whatever they are and whatever the layer beside them is.
* `rise_le_beside`: where their squares sum to `3 / 2 · decay² · N` they raise it by at least
  `decay³ · N / 4`. Every way from silent units to loud ones passes there.
* `isLocalMin_zero`: no weights at all is a local minimum.
* `isLocalMin_beside_zero`: a local minimum of a layer stays one with silent units beside it.
Without decay there is no such wall (`WallNone.lean`).

The bounds take nothing from how well the seen pairs are answered. Where they are answered well the
loss pulls less, and the wall is higher than is proved here. At the coefficient `0.01` and on the
recorded splits no layer is better than no weights to begin with (`RecordedDecay.lean`), so the numbers
for that decay below are about units beside a layer that does not pay.
-/

@[expose] public section

namespace Transformer.TwoBases.TableAtRest

open Finset Filter Topology

variable {k m G : Type*} [Fintype k] [Fintype m] [Fintype G] [AddCommGroup G]
  {seen : Finset (G × G)} {decay : ℝ}

/-- **New units that are small raise loss plus decay**, beside any layer whatever. *Small* means
that the squares of their weights sum to less than `27 / 8 · decay² · N`, where `N` is the number of
the seen pairs. For the 8,909 of the experiment and the decay `0.01` that is `3.0`.

The layer beside them is held. It says nothing of ways on which its own units move
(`TurnTable.lean`). The decay is a term of the loss here, and not the decoupled one of AdamW. -/
theorem objective_lt_beside (some : seen.Nonempty) (decays : 0 < decay) (old : Weights k G)
    {new : Weights m G} (loud : new ≠ 0)
    (small : 8 * layerSquares new < 27 * decay ^ 2 * #seen) :
    objective (seenLoss seen) decay old < objective (seenLoss seen) decay (beside old new) := by
  have count : (0 : ℝ) < #seen := by exact_mod_cast some.card_pos
  have positive := layerSquares_pos loud
  refine lt_of_lt_of_le (lt_add_of_pos_right _ (sub_pos.mpr ?_)) (objective_beside_ge old new)
  rw [Real.sqrt_lt' (by positivity), div_lt_iff₀ count]
  nlinarith [mul_pos positive positive]

/-- **The wall is `decay³ · N / 4` high**: new units whose squares sum to `3 / 2 · decay² · N` raise
loss plus decay by at least that much. -/
theorem rise_le_beside (some : seen.Nonempty) (decays : 0 < decay) (old : Weights k G)
    {new : Weights m G} (there : layerSquares new = 3 / 2 * decay ^ 2 * #seen) :
    objective (seenLoss seen) decay old + decay ^ 3 * #seen / 4 ≤
      objective (seenLoss seen) decay (beside old new) := by
  have count : (0 : ℝ) < #seen := by exact_mod_cast some.card_pos
  refine le_trans (add_le_add_right (le_of_eq ?_) _) (objective_beside_ge old new)
  have root : √(2 * (layerSquares new / 3) ^ 3 / #seen) = decay ^ 3 * #seen / 2 := by
    rw [← Real.sqrt_sq (show 0 ≤ decay ^ 3 * #seen / 2 by positivity), there]
    congr 1
    field_simp
  rw [root, there]
  ring

/-- **No weights at all is a local minimum**, for layers of any number of units. -/
theorem isLocalMin_zero (some : seen.Nonempty) (decays : 0 < decay) :
    IsLocalMin (objective (seenLoss seen) decay) (0 : Weights m G) := by
  have count : (0 : ℝ) < #seen := by exact_mod_cast some.card_pos
  have near := continuous_layerSquares.tendsto (0 : Weights m G)
  rw [show layerSquares (0 : Weights m G) = 0 by simp [layerSquares, unitSquares]] at near
  have alone : ∀ new : Weights m G, objective (seenLoss seen) decay
      (beside (0 : Weights (Fin 0) G) new) = objective (seenLoss seen) decay new := fun new => by
    rw [objective, objective, scores_beside, squares_beside, layerScores_zero, zero_add,
      show layerSquares (0 : Weights (Fin 0) G) = 0 by simp [layerSquares], zero_add]
  filter_upwards [near.eventually
    (gt_mem_nhds (show 0 < 27 / 8 * decay ^ 2 * #seen by positivity))] with new small
  rcases eq_or_ne new 0 with none | loud
  · rw [none]
  · rw [← alone new, ← alone 0, objective_beside_zero]
    exact (objective_lt_beside some decays _ loud (by linarith)).le

/-- **A local minimum stays one with silent units beside it.** So if some layer without a clock is a
local minimum among the layers with its units, then more units, of any number and kind, do not help
it on by a small step. -/
theorem isLocalMin_beside_zero (some : seen.Nonempty) (decays : 0 < decay) {old : Weights k G}
    (rest : IsLocalMin (objective (seenLoss seen) decay) old) :
    IsLocalMin (objective (seenLoss seen) decay) (beside old (0 : Weights m G)) := by
  have count : (0 : ℝ) < #seen := by exact_mod_cast some.card_pos
  let first : Weights (k ⊕ m) G → Weights k G := fun all =>
    (fun j => all.1 (.inl j), fun j => all.2.1 (.inl j), fun j => all.2.2 (.inl j))
  let second : Weights (k ⊕ m) G → Weights m G := fun all =>
    (fun j => all.1 (.inr j), fun j => all.2.1 (.inr j), fun j => all.2.2 (.inr j))
  have joined : ∀ all, beside (first all) (second all) = all := fun all => by
    refine Prod.ext ?_ (Prod.ext ?_ ?_) <;>
    · ext j x
      rcases j with j | j <;> rfl
  have first_near : Tendsto first (𝓝 (beside old 0)) (𝓝 old) :=
    Continuous.tendsto (by fun_prop) (beside old (0 : Weights m G))
  have second_near : Tendsto (fun all => layerSquares (second all)) (𝓝 (beside old 0)) (𝓝 0) := by
    have h := Continuous.tendsto (f := fun all => layerSquares (second all))
      (continuous_layerSquares.comp (by fun_prop)) (beside old (0 : Weights m G))
    have zero : layerSquares (second (beside old (0 : Weights m G))) = 0 := by
      simp [layerSquares, unitSquares, second, beside]
    rwa [zero] at h
  filter_upwards [first_near.eventually rest, second_near.eventually
    (gt_mem_nhds (show 0 < 27 / 8 * decay ^ 2 * #seen by positivity))] with all low small
  rw [objective_beside_zero, ← joined all]
  refine low.trans ?_
  rcases eq_or_ne (second all) 0 with none | loud
  · rw [none, objective_beside_zero]
  · exact (objective_lt_beside some decays (first all) loud (by linarith)).le

/-- Three units with weights beside no weights at all, on the pairs of five numbers. -/
example : IsLocalMin (objective (seenLoss (univ : Finset (ZMod 5 × ZMod 5))) (1 / 100))
    (beside (0 : Weights (Fin 3) (ZMod 5)) (0 : Weights (Fin 4) (ZMod 5))) :=
  isLocalMin_beside_zero univ_nonempty (by norm_num) (isLocalMin_zero univ_nonempty (by norm_num))

/-- One unit of three functions that are `1 / 10` everywhere. -/
example := objective_lt_beside (seen := (univ : Finset (ZMod 5 × ZMod 5))) (decay := 1) univ_nonempty
  one_pos (0 : Weights (Fin 3) (ZMod 5)) (new := ((fun _ : Fin 1 => fun _ => 1 / 10),
    (fun _ => fun _ => 1 / 10), fun _ => fun _ => 1 / 10))
  (fun none => by simpa using congrFun (congrFun (congrArg Prod.fst none) 0) 0)
  (by norm_num [layerSquares, unitSquares, ZMod.card])

/-- One unit on top of the wall. -/
example := rise_le_beside (seen := (univ : Finset (ZMod 5 × ZMod 5))) (decay := 1) univ_nonempty
  one_pos (0 : Weights (Fin 3) (ZMod 5)) (new := ((fun _ : Fin 1 => fun _ => √(5 / 2)),
    (fun _ => fun _ => √(5 / 2)), fun _ => fun _ => √(5 / 2)))
  (by norm_num [layerSquares, unitSquares, ZMod.card, div_pow])

end Transformer.TwoBases.TableAtRest
