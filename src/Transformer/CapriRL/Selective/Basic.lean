module

public import Transformer.CapriRL.Selective.Defs

/-!
# Group cancellation and prefix weights

Source: Field Notes, *Capri-RL v2*, § *Four answers, two branches*.
-/

@[expose] public section

namespace Transformer.CapriRL.Selective

open Finset

variable {size : ℕ}

/-- Capri-RL v2, § Four answers, two branches. Removing the sample from the
sum gives a common scaling of the deviation from the group mean. -/
theorem leaveOneOut_formula (rewards : Fin size → ℝ) (sample : Fin size) (enough : 2 ≤ size) :
    leaveOneOut rewards sample =
      2 / (size - 1 : ℝ) * (size * rewards sample - ∑ other, rewards other) := by
  have positive : (1 : ℝ) < size := by exact_mod_cast (show 1 < size by omega)
  rw [leaveOneOut, ← sum_erase_add univ rewards (mem_univ sample)]
  field_simp
  ring

example : leaveOneOut (fun index : Fin 2 => if index = 0 then 1 else 0) 0 = 2 := by
  rw [leaveOneOut_formula _ _ (by decide)]
  norm_num [Fin.sum_univ_two]

/-- Capri-RL v2, § Four answers, two branches. On rewards in [0,1] each
leave-one-out advantage stays in [−2,2]. -/
theorem leaveOneOut_bounds (rewards : Fin size → ℝ) (sample : Fin size) (enough : 2 ≤ size)
    (bounded : ∀ index, rewards index ∈ Set.Icc (0 : ℝ) 1) :
    leaveOneOut rewards sample ∈ Set.Icc (-2 : ℝ) 2 := by
  have positive : (1 : ℝ) < size := by exact_mod_cast (show 1 < size by omega)
  have lower : 0 ≤ ∑ other ∈ univ.erase sample, rewards other :=
    sum_nonneg fun other _ => (bounded other).1
  have upper : (∑ other ∈ univ.erase sample, rewards other) ≤ (size : ℝ) - 1 := by
    calc
      _ ≤ ∑ _other ∈ univ.erase sample, (1 : ℝ) := sum_le_sum fun other _ => (bounded other).2
      _ = _ := by
        rw [sum_const, card_erase_of_mem (mem_univ sample), card_univ, Fintype.card_fin,
          nsmul_eq_mul, Nat.cast_sub (by omega), Nat.cast_one, mul_one]
  have averageLower := div_nonneg lower (show 0 ≤ (size : ℝ) - 1 by linarith)
  have averageUpper := (div_le_one (show 0 < (size : ℝ) - 1 by linarith)).2 upper
  unfold leaveOneOut
  constructor <;> linarith [(bounded sample).1, (bounded sample).2]

example : leaveOneOut (fun index : Fin 2 => if index = 0 then 1 else 0) 1 ∈ Set.Icc (-2 : ℝ) 2 :=
  leaveOneOut_bounds _ _ (by decide) (by intro index; split <;> norm_num)

/-- Capri-RL v2, § Four answers, two branches. The full group has zero
total advantage, including when its rewards all coincide. -/
theorem sum_leaveOneOut (rewards : Fin size → ℝ) (enough : 2 ≤ size) :
    ∑ sample, leaveOneOut rewards sample = 0 := by
  simp only [leaveOneOut_formula rewards _ enough, ← mul_sum, sum_sub_distrib, sum_const,
    card_univ, Fintype.card_fin, nsmul_eq_mul]
  ring

example : ∑ sample, leaveOneOut (fun index : Fin 3 => if index = 0 then 1 else 0) sample = 0 :=
  sum_leaveOneOut _ (by decide)

variable {Action : Type*} [Fintype Action] [DecidableEq Action]

/-- Capri-RL v2, § Four answers, two branches. Summing by next action
counts each visiting trajectory exactly once. -/
theorem mass_prefixWeights (rewards : Fin size → ℝ) (visits : Finset (Fin size))
    (token : Fin size → Action) :
    mass (prefixWeights rewards visits token) =
      (∑ sample ∈ visits, leaveOneOut rewards sample) / size := by
  unfold mass prefixWeights
  rw [← sum_div, sum_comm]
  simp

/-- Capri-RL v2, § Four answers, two branches. The mass is proportional to the
excess reward on this prefix relative to the group average, even for no visits. -/
theorem mass_excess (rewards : Fin size → ℝ) (visits : Finset (Fin size))
    (token : Fin size → Action) (enough : 2 ≤ size) :
    mass (prefixWeights rewards visits token) =
      2 / (size - 1 : ℝ) * ((∑ sample ∈ visits, rewards sample) -
        visits.card * ((∑ sample, rewards sample) / size)) := by
  have positive : (0 : ℝ) < size := by exact_mod_cast (show 0 < size by omega)
  rw [mass_prefixWeights]
  simp only [leaveOneOut_formula rewards _ enough, ← mul_sum, sum_sub_distrib, sum_const,
    nsmul_eq_mul]
  field_simp

example : mass (prefixWeights (fun index : Fin 2 => if index = 0 then 1 else 0)
    {1} (fun index => index)) = -1 := by
  rw [mass_excess _ _ _ (by decide)]
  norm_num [Fin.sum_univ_two]

/-- Capri-RL v2, § Four answers, two branches. When every sample visits,
the sampling and current distributions disappear from the group gradient. -/
theorem shared_prefix_push (rewards : Fin size → ℝ) (token : Fin size → Action)
    (sampling logits : Action → ℝ) (coordinate : Action) (enough : 2 ≤ size) :
    push (prefixWeights rewards univ token) sampling logits coordinate =
      prefixWeights rewards univ token coordinate := by
  rw [push, mass_prefixWeights, sum_leaveOneOut rewards enough]
  ring

example : push (prefixWeights (fun index : Fin 2 => if index = 0 then 1 else 0)
    univ (fun index => index)) (fun _ => 0) (fun _ => 1) 0 =
    prefixWeights (fun index : Fin 2 => if index = 0 then 1 else 0) univ (fun index => index) 0 :=
  shared_prefix_push _ _ _ _ _ (by decide)

omit [Fintype Action] in
/-- Capri-RL v2, § Four answers, two branches. Equal rewards provide no
signal, even at a prefix visited by only part of the group. -/
theorem uniform_weights (reward : ℝ) (visits : Finset (Fin size))
    (token : Fin size → Action) (enough : 2 ≤ size) (action : Action) :
    prefixWeights (fun _ => reward) visits token action = 0 := by
  have zero (sample : Fin size) : leaveOneOut (fun _ => reward) sample = 0 := by
    rw [leaveOneOut_formula _ sample enough, sum_const, card_univ, Fintype.card_fin,
      nsmul_eq_mul]
    ring
  simp [prefixWeights, zero]

example : prefixWeights (fun _ : Fin 2 => (1 : ℝ)) {0} (fun index => index) 0 = 0 :=
  uniform_weights _ _ _ (by decide) _

/-- Capri-RL v2, § Four answers, two branches. The ordered group 11, 10,
00, 00 earns 1, 0, 0, 0. The two branches have opposite masses, while
the next-token weights on one are 1/2 and 0 respectively. -/
theorem four_answers :
    let rewards := fun index : Fin 4 => if index = 0 then (1 : ℝ) else 0
    let second := fun index : Fin 4 => if index = 0 then (1 : Fin 2) else 0
    let right := prefixWeights rewards {0, 1} second
    let left := prefixWeights rewards {2, 3} second
    mass right = 1 / 3 ∧ mass left = -1 / 3 ∧ right 1 = 1 / 2 ∧ left 1 = 0 := by
  dsimp only
  rw [mass_prefixWeights, mass_prefixWeights]
  norm_num [prefixWeights, leaveOneOut_formula _ _ (by decide : 2 ≤ 4), Fin.sum_univ_succ]

end Transformer.CapriRL.Selective
