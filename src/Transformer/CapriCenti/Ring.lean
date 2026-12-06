module

public import Transformer.Capri.Forward

/-!
# Capri-Centi's middle-block ring

Source: Field Notes, "What happens between the first and last block?".
The boundary blocks run once. Each middle visit takes the immediately
preceding residual. A turn reuses weights and positions.
-/

@[expose] public section

namespace Transformer.CapriCenti

open Capri

/-- Field Notes, middle-block ring. A stack with one or two layers visits each once.
At greater depths each turn traverses the interior in order. -/
def ringSchedule (s : Shape) (loops : ℕ+) : List (Layer s) :=
  if (s.layers : ℕ) = 1 then [firstLayer s]
  else if 2 < (s.layers : ℕ) then
    firstLayer s :: ((List.replicate loops.val (middleLayers s)).flatten ++ [lastLayer s])
  else [firstLayer s, lastLayer s]

example (loops : ℕ+) : (ringSchedule ⟨2, 1, 2, 1, 8, none⟩ loops).map Fin.val = [0] := rfl

example (loops : ℕ+) : (ringSchedule ⟨2, 1, 2, 2, 8, none⟩ loops).map Fin.val = [0, 1] := rfl

example : (ringSchedule ⟨2, 1, 2, 3, 8, none⟩ 2).map Fin.val = [0, 1, 1, 2] := by decide

/-- Field Notes, middle-block ring. For at least two stored blocks, the visit count
is two plus the turn count times the number of interior blocks. -/
theorem ringSchedule_length (s : Shape) (loops : ℕ+) (depth : 2 ≤ (s.layers : ℕ)) :
    (ringSchedule s loops).length = 2 + (loops : ℕ) * ((s.layers : ℕ) - 2) := by
  have ne : (s.layers : ℕ) ≠ 1 := by omega
  have mid : (middleLayers s).length = (s.layers : ℕ) - 2 := by
    simp [middleLayers]
    omega
  by_cases interior : 2 < (s.layers : ℕ)
  · simp [ringSchedule, ne, interior, List.length_flatten, mid]
    omega
  · have two : (s.layers : ℕ) = 2 := by omega
    simp [ringSchedule, two]

example (loops : ℕ+) : (ringSchedule ⟨2, 1, 2, 4, 8, none⟩ loops).length = 2 + loops.val * 2 :=
  ringSchedule_length _ _ (by decide)

/-- Field Notes, middle-block ring. A four-block stack traversed twice visits six logical depths. -/
example : (ringSchedule ⟨2, 1, 2, 4, 8, none⟩ 2).map Fin.val = [0, 1, 2, 1, 2, 3] := by decide

/-- Field Notes, middle-block ring. Training scales both writes by the number of
executions. Inference loads the saved gain and may select a different turn count. -/
structure StackConfig where
  turns : ℕ+
  checkpointGain : Option ℝ := none

instance : Coe ℕ+ StackConfig := ⟨fun turns => ⟨turns, none⟩⟩

instance (n : ℕ) : OfNat StackConfig (n + 1) := ⟨⟨⟨n + 1, Nat.succ_pos n⟩, none⟩⟩

noncomputable def StackConfig.gamma (cfg : StackConfig) (s : Shape) : ℝ :=
  cfg.checkpointGain.getD (1 / Real.sqrt (2 * ((ringSchedule s cfg.turns).length : ℝ)))

/-- Field Notes, middle-block ring. A single training turn visits each stored layer once. -/
theorem gamma_one (s : Shape) : (1 : StackConfig).gamma s = gain s := by
  change 1 / Real.sqrt (2 * ((ringSchedule s 1).length : ℝ)) = 1 / Real.sqrt (2 * (s.layers : ℕ))
  suffices h : (ringSchedule s 1).length = (s.layers : ℕ) by rw [h]
  by_cases depth : 2 ≤ (s.layers : ℕ)
  · rw [ringSchedule_length s 1 depth]
    change 2 + 1 * ((s.layers : ℕ) - 2) = _
    omega
  · have small : (s.layers : ℕ) < 2 := Nat.lt_of_not_ge depth
    have pos : 0 < (s.layers : ℕ) := s.layers.property
    have one : (s.layers : ℕ) = 1 := by omega
    simp [ringSchedule, one]

/-- Apply every visit to the residual left by its predecessor, reusing the block at its physical index. -/
def ringStack {s : Shape} {X : Type} (loops : ℕ+) (step : Layer s → X → X) (x : X) : X :=
  (ringSchedule s loops).foldl (fun state l => step l state) x

/-- The default ring gives the single-traversal specialization of the Milli reference. -/
theorem ringStack_one_eq_milli {s : Shape} {I : Type} (step : Layer s → (I → Row s ℝ) → I → Row s ℝ)
    (input : I → Row s ℝ) :
    ringStack 1 step input = runStack realOps step id 1 input := by
  unfold ringStack ringSchedule runStack
  split
  · rfl
  · by_cases interior : 2 < (s.layers : ℕ)
    · simp [interior, middleWith, InklingLoop.passes]
      rfl
    · simp [interior]

/-- Causality is preserved on every turn whenever each physical block preserves agreement. -/
theorem ringStack_eqOn {s : Shape} {I : Type} (loops : ℕ+)
    (step : Layer s → (I → Row s ℝ) → I → Row s ℝ) (positions : Set I)
    (blockAgree : ∀ l x y, Set.EqOn x y positions → Set.EqOn (step l x) (step l y) positions)
    (x y : I → Row s ℝ) (h : Set.EqOn x y positions) :
    Set.EqOn (ringStack loops step x) (ringStack loops step y) positions := by
  unfold ringStack
  induction ringSchedule s loops generalizing x y with
  | nil => exact h
  | cons l ls ih => exact ih _ _ (blockAgree l x y h)

example {s : Shape} {I : Type} (loops : ℕ+) (x : I → Row s ℝ) (positions : Set I) :
    Set.EqOn (ringStack (s := s) loops (fun _ r => r) x)
      (ringStack (s := s) loops (fun _ r => r) x) positions :=
  ringStack_eqOn _ _ _ (fun _ _ _ h => h) _ _ (fun _ _ => rfl)

end Transformer.CapriCenti
