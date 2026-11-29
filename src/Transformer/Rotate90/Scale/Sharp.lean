module

public import Transformer.Rotate90.Scale.Trace

/-!
# Sharp local write budget for mask 28

Source: `experiments/rotate90_analytic/README.md`, “RMSNorm sweep at a selected
depth”, and the pre-ReLU and branch flags in `src/stacks/program.rs` of that
experiment. Mask 28 has RMSNorm at the FFN input, skip and pre-ReLU sites.
Scaling the branch by its own RMS denominator adds the post-ReLU site
from mask 60.

For the original mask with a single nonnegative multiplier, the worst-case
sum of squared local writes is depth times multiplier squared. Constant
channel states exhibit sharpness at every positive width and epsilon.
-/

@[expose] public section

open scoped BigOperators

namespace Transformer.Rotate90.Scale

open Landscape.Neural

variable {C : Type*} [Fintype C]

/-- The adaptive coefficient based on the output of ReLU is precisely the
additional post-ReLU RMSNorm site in the depth sweep. -/
theorem adaptive_gain_eq_postRelu (eps : ℝ) (depth : ℕ) (b : C → ℝ) :
    (fun i => (1 / Real.sqrt (2 * (depth : ℝ) * (eps + meanSquare b))) * b i) =
      fun i => (1 / Real.sqrt (2 * (depth : ℝ))) * rmsNorm eps b i := by
  funext i
  rw [Real.sqrt_mul (by positivity : 0 ≤ 2 * (depth : ℝ)), rmsNorm, ← div_div]
  ring

/-- For the post-ReLU variant, the local write energy retains the exact
positive-epsilon denominator. -/
theorem adaptive_write_meanSquare {eps : ℝ} (heps : 0 < eps) (depth : ℕ) (b : C → ℝ) :
    meanSquare (fun i => (1 / Real.sqrt (2 * (depth : ℝ) * (eps + meanSquare b))) * b i) =
      meanSquare b / (2 * (depth : ℝ) * (eps + meanSquare b)) := by
  have h := rmsNorm_radicand_pos heps b
  rw [Rotate90.meanSquare_mul, div_pow, Real.sq_sqrt (by positivity), div_mul_eq_mul_div]
  norm_num

variable [Nonempty C]

private theorem width_pos : 0 < (Fintype.card C : ℝ) := by
  exact_mod_cast (Fintype.card_pos : 0 < Fintype.card C)

private theorem meanSquare_const (q : ℝ) : meanSquare (fun _ : C => q) = q ^ 2 := by
  unfold meanSquare
  rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul,
    mul_div_cancel_left₀ _ (width_pos (C := C)).ne']

private theorem rmsNorm_const (eps q : ℝ) :
    rmsNorm eps (fun _ : C => q) = fun _ => q / Real.sqrt (eps + q ^ 2) := by
  funext i
  rw [rmsNorm, meanSquare_const]

/-- A legal mask-28 matrix can realize any positive constant preactivation
from a positive constant input, while retaining all three RMSNorm sites. -/
private theorem exists_constant_block {eps q t : ℝ} (heps : 0 < eps) (hq : 0 < q)
    (ht : 0 < t) (gain : ℝ) :
    ∃ A : C → C → ℝ,
      branch eps A (fun _ => q) = (fun _ => t / Real.sqrt (eps + t ^ 2)) ∧
      block eps gain A (fun _ => q) =
        fun _ => q / Real.sqrt (eps + q ^ 2) + gain * (t / Real.sqrt (eps + t ^ 2)) := by
  let A : C → C → ℝ :=
    fun _ _ => t * Real.sqrt (eps + q ^ 2) / ((Fintype.card C : ℝ) * q)
  have hn : 0 < Real.sqrt (eps + q ^ 2) := by positivity
  have hraw : dense A (rmsNorm eps (fun _ : C => q)) = fun _ => t := by
    funext i
    rw [rmsNorm_const]
    simp only [dense, A, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
    field_simp [(width_pos (C := C)).ne', hq.ne', hn.ne']
  have hb : branch eps A (fun _ => q) = fun _ => t / Real.sqrt (eps + t ^ 2) := by
    unfold branch
    rw [hraw, rmsNorm_const]
    funext i
    exact max_eq_right (div_nonneg ht.le (Real.sqrt_nonneg _))
  refine ⟨A, hb, ?_⟩
  funext i
  unfold block
  rw [hb, rmsNorm_const]

/-- Construct an actual forward trajectory with the same prescribed positive
preactivation at every layer. Its local branch energy approaches one as
the preactivation grows. -/
theorem exists_localWriteEnergy_eq {eps gain q t : ℝ} (heps : 0 < eps) (hg : 0 ≤ gain)
    (hq : 0 < q) (ht : 0 < t) (depth : ℕ) :
    ∃ layers : List (C → C → ℝ), layers.length = depth ∧
      localWriteEnergy gain (trace eps gain layers (fun _ => q)) =
        gain ^ 2 * (depth : ℝ) * t ^ 2 / (eps + t ^ 2) := by
  have hsum (depth : ℕ) (q : ℝ) (hq : 0 < q) :
      ∃ layers : List (C → C → ℝ), layers.length = depth ∧
        ((trace eps gain layers (fun _ => q)).map (fun s => meanSquare s.2)).sum =
          (depth : ℝ) * (t ^ 2 / (eps + t ^ 2)) := by
    induction depth generalizing q with
    | zero =>
        exact ⟨[], rfl, by simp [trace]⟩
    | succ depth ih =>
        obtain ⟨A, hb, hx⟩ := exists_constant_block (C := C) heps hq ht gain
        let y := q / Real.sqrt (eps + q ^ 2) + gain * (t / Real.sqrt (eps + t ^ 2))
        have hy : 0 < y := by
          dsimp [y]
          positivity
        obtain ⟨layers, hlen, hrest⟩ := ih y hy
        refine ⟨A :: layers, by simp [hlen], ?_⟩
        simp only [trace, List.map_cons, List.sum_cons, hb, hx, meanSquare_const]
        change (t / Real.sqrt (eps + t ^ 2)) ^ 2 +
          ((trace eps gain layers (fun _ => y)).map (fun s => meanSquare s.2)).sum = _
        rw [hrest, div_pow, Real.sq_sqrt (by positivity), Nat.cast_succ]
        ring
  obtain ⟨layers, hlen, henergy⟩ := hsum depth q hq
  refine ⟨layers, hlen, ?_⟩
  rw [localWriteEnergy, henergy]
  ring

/-- For exactly the mask-28 normalization sites, the depth-sweep local
energy bound is sharp even with positive epsilon. -/
theorem uniform_local_budget_iff {eps gain budget : ℝ} (heps : 0 < eps)
    (hg : 0 ≤ gain) (hbudget : 0 ≤ budget) (depth : ℕ) :
    (∀ layers : List (C → C → ℝ), layers.length = depth → ∀ x : C → ℝ,
      localWriteEnergy gain (trace eps gain layers x) ≤ budget) ↔
      gain ^ 2 * (depth : ℝ) ≤ budget := by
  constructor
  · intro h
    by_contra hnot
    have hgap : 0 < gain ^ 2 * (depth : ℝ) - budget := sub_pos.mpr (lt_of_not_ge hnot)
    let t := Real.sqrt (eps * (budget + 1) / (gain ^ 2 * (depth : ℝ) - budget))
    have ht : 0 < t := by
      dsimp [t]
      positivity
    obtain ⟨layers, hlen, henergy⟩ :=
      exists_localWriteEnergy_eq (C := C) heps hg (q := 1) (by norm_num) ht depth
    have hwrite := h layers hlen (fun _ => 1)
    rw [henergy] at hwrite
    have hbound := (div_le_iff₀ (by positivity : 0 < eps + t ^ 2)).mp hwrite
    have ht_sq : t ^ 2 * (gain ^ 2 * (depth : ℝ) - budget) = eps * (budget + 1) := by
      dsimp [t]
      rw [Real.sq_sqrt (by positivity), div_mul_cancel₀ _ hgap.ne']
    nlinarith only [hbound, ht_sq, heps]
  · intro h layers hlen x
    exact (localWriteEnergy_le heps gain layers x).trans (by simpa [hlen] using h)

/-- The usual residual multiplier is the largest shared nonnegative mask-28
coefficient guaranteeing the one-half local energy budget uniformly. -/
theorem uniform_half_budget_iff {eps gain : ℝ} (heps : 0 < eps) (hg : 0 ≤ gain)
    {depth : ℕ} (hdepth : 0 < depth) :
    (∀ layers : List (C → C → ℝ), layers.length = depth → ∀ x : C → ℝ,
      localWriteEnergy gain (trace eps gain layers x) ≤ 1 / 2) ↔
      gain ≤ 1 / Real.sqrt (2 * (depth : ℝ)) := by
  have hl : 0 < (depth : ℝ) := by exact_mod_cast hdepth
  have hs : (1 / Real.sqrt (2 * (depth : ℝ))) ^ 2 = (1 / 2 : ℝ) / (depth : ℝ) := by
    rw [div_pow, Real.sq_sqrt (by positivity), div_div]
    norm_num
  rw [uniform_local_budget_iff heps hg (by norm_num), ← le_div_iff₀ hl, ← hs,
    sq_le_sq₀ hg (by positivity)]

/-- Equal local write energies can yield different energies after addition.
The example uses nonnegative coordinates at the same width and depth. -/
theorem same_local_energy_different_total :
    ∃ u v : Fin 2 → ℝ, meanSquare u = 1 / 8 ∧ meanSquare v = 1 / 8 ∧
      meanSquare (fun i => u i + v i) = 1 / 4 ∧
      meanSquare (fun i => u i + u i) = 1 / 2 := by
  refine ⟨(fun i => if i = 0 then 1 / 2 else 0), (fun i => if i = 1 then 1 / 2 else 0), ?_⟩
  norm_num [meanSquare, Fin.sum_univ_two]

example : meanSquare (fun _ : Fin 2 => (1 : ℝ) / Real.sqrt (2 * 16 * (1 + meanSquare
    (fun _ : Fin 2 => (1 : ℝ))))) = 1 / 64 := by
  let b : Fin 2 → ℝ := fun _ => 1
  calc
    _ = meanSquare b / (2 * 16 * (1 + meanSquare b)) := by
      simpa [b] using adaptive_write_meanSquare (by norm_num : (0 : ℝ) < 1) 16 b
    _ = _ := by norm_num [b, meanSquare_const]

example : ∃ layers : List (Fin 2 → Fin 2 → ℝ), layers.length = 4 ∧
    localWriteEnergy 1 (trace 1 1 layers (fun _ => 1)) = 2 := by
  have h := exists_localWriteEnergy_eq (C := Fin 2) (eps := 1)
    (gain := 1) (q := 1) (t := 1) (by norm_num) (by norm_num) (by norm_num) (by norm_num) 4
  norm_num at h
  exact h

example :
    (∀ layers : List (Fin 2 → Fin 2 → ℝ), layers.length = 2 → ∀ x : Fin 2 → ℝ,
      localWriteEnergy 1 (trace 1 1 layers x) ≤ 2) :=
  (uniform_local_budget_iff (by norm_num) (by norm_num) (by norm_num) 2).mpr (by norm_num)

example (layers : List (Fin 32 → Fin 32 → ℝ)) (hlen : layers.length = 256) (x : Fin 32 → ℝ) :
    let gain := 1 / Real.sqrt (512 : ℝ)
    localWriteEnergy gain (trace (1 / 100000) gain layers x) ≤ 1 / 2 := by
  have h := (uniform_half_budget_iff (C := Fin 32) (eps := (1 / 100000 : ℝ))
    (gain := 1 / Real.sqrt 512) (by norm_num) (by positivity) (depth := 256) (by decide)).mpr
      (by norm_num)
  exact h layers hlen x

end Transformer.Rotate90.Scale
