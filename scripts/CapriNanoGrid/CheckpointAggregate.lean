import CapriNanoGrid.CheckpointRows
import CapriNanoGrid.CheckpointRound

/-!
# Reassemble the checked discovery statistics

Each quotient slab covers all 96 denominators. The two integer totals
certify discovery on the unit table of the archived reached state.
-/

namespace Transformer.Grokking.FiniteRecovery.CapriNano

open Transformer.Rotate90.CapriNano Transformer.Rotate90.CapriMini
open scoped BigOperators

/-- Compute the packed cache for the exported coarse network. -/
def packCheckpoint (p : ℕ) (d : NetData) : Net :=
  let columns (A : List (List ℕ)) := (List.range 32).map fun j => A.map fun r => at' r j
  let b := 2 * p + 32
  let layer (l : LayerData) :=
    ⟨l.mat.map (pack b), (columns l.mat).map List.sum, (columns l.mat).map (pack b),
      l.mat.map List.sum, l.radius, l.op⟩
  ⟨d.gainGrid, d.gainUp, d.degree, d.scale,
    ⟨d.table.map (pack b), (columns d.table).map List.sum, (columns d.table).map (pack b),
      d.table.map List.sum, d.radius, d.size⟩,
    d.table, d.radii, d.layers.map layer⟩

/-- Exact integer sum over all quotient and denominator indices. -/
def rowSum {A : Type} [AddMonoid A] (f : Fin 96 → Fin 96 → A) : A :=
  (List.ofFn fun i => (List.ofFn (f i)).sum).sum

/-- Squared norm of the exported integer quotient witness. -/
def witnessNormK (v : List ℤ) : ℕ :=
  (List.ofFn fun j : Fin 96 => (v.getD j.val 0).natAbs ^ 2).sum

/-- Group the 96 denominator checks at a fixed quotient. -/
def quotientSlabK (q shift : ℕ) (net : Net) (v : List ℤ)
    (lo : Fin 96 → Fin 96 → ℤ) (hi : Fin 96 → Fin 96 → ℕ) (i : Fin 96) : Bool :=
  (List.finRange 96).all fun j => orderedRowK q shift net v (i, j) (lo i j) (hi i j)

theorem quotientSlabK_spec {q shift : ℕ} {net : Net} {v : List ℤ}
    {lo : Fin 96 → Fin 96 → ℤ} {hi : Fin 96 → Fin 96 → ℕ} {i : Fin 96}
    (h : quotientSlabK q shift net v lo hi i = true) (j : Fin 96) :
    orderedRowK q shift net v (i, j) (lo i j) (hi i j) = true :=
  List.all_eq_true.mp h j (by simp)

noncomputable section

private theorem discovery_unscale {X C : Type*} [Fintype X] [Fintype C] (z : X → C → ℝ)
    {d : ℝ} (hd : 0 < d) (h : Discovered (fun x c => d * z x c)) : Discovered z := by
  have hm (c : C) : quotientMean (fun x c => d * z x c) c = d * quotientMean z c := by
    unfold quotientMean
    rw [← Finset.mul_sum, mul_div_assoc]
  have hc : coherentEnergy (fun x c => d * z x c) = d ^ 2 * coherentEnergy z := by
    simp only [coherentEnergy, hm, mul_pow, Finset.mul_sum]
  have hr : residualEnergy (fun x c => d * z x c) = d ^ 2 * residualEnergy z := by
    simp only [residualEnergy, hm, ← mul_sub, mul_pow, ← Finset.mul_sum, mul_div_assoc]
  have hd' : 0 < d ^ 2 := by positivity
  unfold Discovered at h ⊢
  rw [hc, hr] at h
  exact ⟨pos_of_mul_pos_right h.1 hd'.le, (mul_le_mul_iff_right₀ hd').mp h.2⟩

set_option maxRecDepth 8192 in
/-- Combine the row checks without enumerating approximate logit vectors
in the proof of the final real inequality. -/
theorem orderedDiscovery_from_checks {q shift : ℕ} {net : Net} {w : Paired.Weights 16 4}
    (hw : NetNear (q + shift) net w) (v : List ℤ)
    (lo : Fin 96 → Fin 96 → ℤ) (hi : Fin 96 → Fin 96 → ℕ)
    (hrows : ∀ i j, orderedRowK q shift net v (i, j) (lo i j) (hi i j) = true)
    (hpos : 0 < rowSum lo) (hvn : 0 < witnessNormK v)
    (hmargin : (9216 : ℤ) * ((rowSum hi : ℕ) : ℤ) * (witnessNormK v : ℤ) ≤ 2 * rowSum lo ^ 2) :
    Discovered (orderedAligned w) := by
  let z (ab : Fin 96 × Fin 96) (c : Fin 96) := logitScale q * orderedAligned w ab c
  let witness (c : Fin 96) := (v.getD c.val 0 : ℝ)
  have hnorm : (witnessNormK v : ℝ) = ∑ c : Fin 96, witness c ^ 2 := by
    simp only [witnessNormK, List.sum_ofFn, Nat.cast_sum, Nat.cast_pow, Nat.cast_natAbs, Int.cast_abs, sq_abs, witness]
  have hL : ((rowSum lo : ℤ) : ℝ) ≤ ∑ ab : Fin 96 × Fin 96, ∑ c, z ab c * witness c := by
    simp only [rowSum, List.sum_ofFn, Int.cast_sum, Fintype.sum_prod_type]
    exact Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ =>
      (orderedRowK_spec hw v (i, j) (lo i j) (hi i j) (hrows i j)).1
  have hS : (∑ ab : Fin 96 × Fin 96, ∑ c, z ab c ^ 2) ≤ ((rowSum hi : ℕ) : ℝ) := by
    simp only [rowSum, List.sum_ofFn, Nat.cast_sum, Fintype.sum_prod_type]
    exact Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ =>
      (orderedRowK_spec hw v (i, j) (lo i j) (hi i j) (hrows i j)).2
  have hcard : Fintype.card (Fin 96 × Fin 96) = 9216 := by simp
  have hmean := projection_ge_of_rows z z witness (fun _ => 0) (by simp)
  simp only [zero_mul, sub_zero, hcard] at hmean
  apply discovery_unscale (orderedAligned w) (d := logitScale q) (by unfold logitScale; positivity)
  apply discovered_of_projection_and_total z witness
    (lower := ((rowSum lo : ℤ) : ℝ) / 9216) (upper := ((rowSum hi : ℕ) : ℝ) / 9216)
  · exact div_pos (by exact_mod_cast hpos) (by norm_num)
  · rw [← hnorm]
    exact_mod_cast hvn
  · exact (div_le_div_of_nonneg_right hL (by norm_num)).trans hmean
  · unfold totalLogitEnergy
    rw [hcard]
    exact div_le_div_of_nonneg_right hS (by norm_num)
  · rw [← hnorm]
    have hc : (9216 : ℝ) * ((rowSum hi : ℕ) : ℝ) * (witnessNormK v : ℝ) ≤
        2 * ((rowSum lo : ℤ) : ℝ) ^ 2 := by
      exact_mod_cast hmargin
    field_simp
    linarith only [hc]

/-- A checked grid and its row statistics certify discovery in the
exact archived state. All hypotheses are finite checks except the
already available reached-state theorem. -/
theorem reached_discovery_from_checks {t T st N q shift drop : ℕ}
    {S : State} {coarse : NetData} {net : Net}
    (hreached : Reached t T st N (q + shift + drop) S)
    (hround : roundedWeightsK (q + shift) drop S.net coarse = true)
    (hdata : dataK (q + shift) coarse = true) (hpack : packedK (q + shift) coarse net = true)
    (v : List ℤ) (lo : Fin 96 → Fin 96 → ℤ) (hi : Fin 96 → Fin 96 → ℕ)
    (hrows : ∀ i j, orderedRowK q shift net v (i, j) (lo i j) (hi i j) = true)
    (hpos : 0 < rowSum lo) (hvn : 0 < witnessNormK v)
    (hmargin : (9216 : ℤ) * ((rowSum hi : ℕ) : ℤ) * (witnessNormK v : ℤ) ≤ 2 * rowSum lo ^ 2) :
    ∃ s, run config t = some s ∧ Discovered (alignedLogits s) := by
  obtain ⟨s, hs, hw⟩ := reached_rounded_net hreached (roundedWeightsK_spec hround) hdata hpack
  exact ⟨s, hs, discovered_of_orderedAligned s (orderedDiscovery_from_checks hw v lo hi hrows hpos hvn hmargin)⟩

end

end Transformer.Grokking.FiniteRecovery.CapriNano
