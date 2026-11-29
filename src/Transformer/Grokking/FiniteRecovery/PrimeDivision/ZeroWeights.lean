module

public import TauCeti.Analysis.PSeries
import Mathlib.Analysis.SpecificLimits.Normed

/-!
# Weighted counts in dyadic annuli

The smaller of the reciprocal and the truncated inverse-square weight gives the
two estimates on the increment of the first Riesz zero terms. Summing this
weight with dyadic counts of order `2^k (k + 1)` gives a squared logarithm.
-/

public section

open Finset Set

namespace Transformer.Grokking.FiniteRecovery

private theorem tsum_dyadic_min_le (x : ℝ) (hx : 2 ≤ x) :
    (∑' k : ℕ, ((k : ℝ) + 1) * min 1 (x / 2 ^ k)) ≤
      (16 / Real.log 2 ^ 2) * Real.log x ^ 2 := by
  let k₀ := ⌊Real.logb 2 x⌋₊ + 1
  have hlog : 0 < Real.log 2 := Real.log_pos (by norm_num)
  have hlogb : 1 ≤ Real.logb 2 x := by
    rw [Real.logb, le_div_iff₀ hlog, one_mul]
    exact Real.log_le_log (by norm_num) hx
  have hk : (k₀ : ℝ) ≤ 2 * Real.logb 2 x := by
    have h := Nat.floor_le (zero_le_one.trans hlogb)
    dsimp [k₀]
    push_cast
    linarith
  have hxk : x ≤ (2 : ℝ) ^ k₀ :=
    (Real.lt_pow_natFloor_logb_add_one (by norm_num) (by positivity : 0 < x)).le
  let a (k : ℕ) := ((k : ℝ) + 1) * min 1 (x / 2 ^ k)
  let g (j : ℕ) := ((j : ℝ) + 1) * (1 / 2 : ℝ) ^ j
  have hq : ‖(1 / 2 : ℝ)‖ < 1 := by norm_num
  have hg : Summable g := by
    simpa [g, add_mul] using
      (summable_pow_mul_geometric_of_norm_lt_one 1 hq).add
        (summable_geometric_of_abs_lt_one hq)
  have hgval : ∑' j, g j = 4 := by
    simp only [g, add_mul, one_mul]
    rw [Summable.tsum_add (by simpa using summable_pow_mul_geometric_of_norm_lt_one 1 hq)
      (summable_geometric_of_abs_lt_one hq), tsum_coe_mul_geometric_of_norm_lt_one hq,
      tsum_geometric_of_norm_lt_one hq]
    norm_num
  have ha0 (k : ℕ) : 0 ≤ a k := by dsimp [a]; positivity
  have htail (j : ℕ) : a (j + k₀) ≤ ((k₀ : ℝ) + 1) * g j := by
    have hpow : x / (2 : ℝ) ^ (j + k₀) ≤ (1 / 2 : ℝ) ^ j := by
      apply (div_le_iff₀ (by positivity)).2
      rw [pow_add, ← mul_assoc, ← mul_pow]
      norm_num
      exact hxk
    have hfactor : ((j + k₀ : ℕ) : ℝ) + 1 ≤ ((k₀ : ℝ) + 1) * ((j : ℝ) + 1) := by
      push_cast
      nlinarith [mul_nonneg (Nat.cast_nonneg (α := ℝ) k₀) (Nat.cast_nonneg (α := ℝ) j)]
    dsimp [a, g]
    rw [← mul_assoc]
    exact mul_le_mul hfactor ((min_le_right _ _).trans hpow) (by positivity) (by positivity)
  have htailSummable : Summable (fun j => a (j + k₀)) :=
    (hg.mul_left _).of_nonneg_of_le (fun j => ha0 _) htail
  have hhead : (∑ j ∈ range k₀, a j) ≤ (k₀ : ℝ) ^ 2 := by
    calc
      _ ≤ ∑ _j ∈ range k₀, (k₀ : ℝ) := by
        apply sum_le_sum
        intro j hj
        have hj' : ((j : ℝ) + 1) ≤ (k₀ : ℝ) := by
          exact_mod_cast Nat.succ_le_of_lt (mem_range.mp hj)
        exact (mul_le_of_le_one_right (by positivity) (min_le_left _ _)).trans hj'
      _ = _ := by simp [pow_two]
  have htotal := add_le_add hhead
    (htailSummable.tsum_le_tsum htail (hg.mul_left ((k₀ : ℝ) + 1)))
  rw [htailSummable.sum_add_tsum_nat_add', tsum_mul_left, hgval] at htotal
  have hkp : 0 ≤ 2 * Real.logb 2 x + (k₀ : ℝ) := by positivity
  have hquad : (k₀ : ℝ) ^ 2 + ((k₀ : ℝ) + 1) * 4 ≤ 4 * (Real.logb 2 x) ^ 2 +
      (2 * Real.logb 2 x + 1) * 4 := by
    exact add_le_add (by nlinarith [mul_nonneg (sub_nonneg.mpr hk) hkp]) (by linarith)
  refine htotal.trans (hquad.trans ?_)
  have hq₂ : 4 * Real.logb 2 x ^ 2 + (2 * Real.logb 2 x + 1) * 4 ≤
      16 * Real.logb 2 x ^ 2 := by
    have hp : 0 ≤ 12 * Real.logb 2 x + 4 := by linarith
    nlinarith [mul_nonneg (sub_nonneg.mpr hlogb) hp]
  refine hq₂.trans_eq ?_
  rw [Real.logb, div_pow]
  ring

/-- A dyadic sublevel count controls the reciprocal weight below `x` and the inverse-square
weight above `x`. The argument follows TauCeti's `summable_mul_rpow_of_count_growth` with
a split at the dyadic scale of `x`. -/
theorem summable_and_tsum_weighted_min_le {ι : Type*} (r w : ι → ℝ)
    (hr : ∀ i, 1 ≤ r i) (hw : ∀ i, 0 ≤ w i) (hf : ∀ R : ℝ, {i | r i ≤ R}.Finite)
    {C : ℝ} (hC : 0 < C)
    (hcount : ∀ k : ℕ, (∑' i : {i | r i ≤ (2 : ℝ) ^ k}, w i) ≤
      C * (2 : ℝ) ^ k * ((k : ℝ) + 1))
    {x : ℝ} (hx : 2 ≤ x) :
    Summable (fun i => w i * min (r i)⁻¹ (x / (r i) ^ 2)) ∧
    (∑' i, w i * min (r i)⁻¹ (x / (r i) ^ 2)) ≤
      (64 * C / Real.log 2 ^ 2) * Real.log x ^ 2 := by
  classical
  let bin (i : ι) : ℕ := ⌊Real.logb 2 (r i)⌋₊
  have hb (i : ι) : (2 : ℝ) ^ bin i ≤ r i ∧ r i < (2 : ℝ) ^ (bin i + 1) :=
    ⟨Real.pow_natFloor_logb_le_self (by norm_num) (hr i),
      Real.lt_pow_natFloor_logb_add_one (by norm_num) (by linarith [hr i])⟩
  let s (k : ℕ) : Set ι := {i | bin i = k}
  let (k : ℕ) : Fintype (s k) := ((hf ((2 : ℝ) ^ (k + 1))).subset
    (fun {i} (hi : i ∈ s k) => by
      change bin i = k at hi
      rw [Set.mem_ofPred_eq]
      simpa only [hi] using (hb i).2.le)).fintype
  let (R : ℝ) : Fintype {i | r i ≤ R} := (hf R).fintype
  let a (i : ι) := w i * min (r i)⁻¹ (x / (r i) ^ 2)
  let b (k : ℕ) := ∑' i : s k, a i
  let g (k : ℕ) := (4 * C) * (((k : ℝ) + 1) * min 1 (x / 2 ^ k))
  have ha (i : ι) : 0 ≤ a i := by
    have hri := hr i
    dsimp [a]
    positivity [hw i]
  have hbg (k : ℕ) : b k ≤ g k := by
    let e : s k → {i | r i ≤ (2 : ℝ) ^ (k + 1)} := fun i =>
      ⟨i, by
        have hi : bin i = k := i.property
        rw [Set.mem_ofPred_eq]
        simpa only [hi] using (hb i).2.le⟩
    have hweight : (∑' i : s k, w i) ≤ ∑' i : {i | r i ≤ (2 : ℝ) ^ (k + 1)}, w i :=
      Summable.tsum_le_tsum_of_inj e
        (fun i j h => Subtype.ext (congrArg
          (fun t : {i | r i ≤ (2 : ℝ) ^ (k + 1)} => (t : ι)) h))
        (fun _ _ => hw _) (fun _ => le_rfl) Summable.of_finite Summable.of_finite
    let p : ℝ := 2 ^ k
    have hp : 0 < p := by dsimp [p]; positivity
    have hscale : min p⁻¹ (x / p ^ 2) = p⁻¹ * min 1 (x / p) := by
      rw [mul_min_of_nonneg _ _ (inv_nonneg.mpr hp.le), mul_one]
      congr 1
      field_simp
    calc
      b k ≤ ∑' i : s k, w i * min p⁻¹ (x / p ^ 2) := by
        apply Summable.tsum_le_tsum _ Summable.of_finite Summable.of_finite
        intro i
        have hi : bin i = k := i.property
        have hir : p ≤ r i := by simpa only [p, hi] using (hb i).1
        apply mul_le_mul_of_nonneg_left _ (hw i)
        exact min_le_min (inv_anti₀ hp hir)
          (div_le_div_of_nonneg_left (by positivity) (by positivity) (by gcongr))
      _ = (∑' i : s k, w i) * min p⁻¹ (x / p ^ 2) := tsum_mul_right
      _ ≤ (C * (2 : ℝ) ^ (k + 1) * ((k + 1 : ℕ) + 1 : ℝ)) * min p⁻¹ (x / p ^ 2) :=
        mul_le_mul_of_nonneg_right (hweight.trans (hcount (k + 1))) (by positivity)
      _ = 2 * C * ((k : ℝ) + 2) * min 1 (x / 2 ^ k) := by
        rw [hscale, pow_succ]
        push_cast
        dsimp [p]
        field_simp
        ring
      _ ≤ g k := by
        dsimp [g]
        rw [← mul_assoc]
        apply mul_le_mul_of_nonneg_right _ (by positivity)
        nlinarith [mul_nonneg hC.le (Nat.cast_nonneg (α := ℝ) k)]
  have hg : Summable g := by
    have hq : ‖(1 / 2 : ℝ)‖ < 1 := by norm_num
    have hs : Summable (fun k : ℕ => (4 * C * x) * (((k : ℝ) + 1) * (1 / 2 : ℝ) ^ k)) := by
      simpa [add_mul] using ((summable_pow_mul_geometric_of_norm_lt_one 1 hq).add
        (summable_geometric_of_abs_lt_one hq)).mul_left (4 * C * x)
    apply hs.of_nonneg_of_le (fun k => by dsimp [g]; positivity)
    intro k
    dsimp [g]
    calc
      _ ≤ (4 * C) * (((k : ℝ) + 1) * (x / 2 ^ k)) := by gcongr; exact min_le_right _ _
      _ = _ := by rw [div_pow, one_pow]; ring
  have hb' : Summable b := hg.of_nonneg_of_le (fun k => tsum_nonneg fun _ => ha _) hbg
  have hpartition (i : ι) : ∃! k, i ∈ s k := ⟨bin i, rfl, fun _ hk => hk.symm⟩
  have hs : Summable a := (summable_partition ha hpartition).2
    ⟨fun _ => Summable.of_finite, hb'⟩
  refine ⟨hs, ?_⟩
  change (∑' i, a i) ≤ _
  rw [← (Set.sigmaEquiv s hpartition).tsum_eq]
  change (∑' p : Σ k, s k, (a ∘ Set.sigmaEquiv s hpartition) p) ≤ _
  rw [((Set.sigmaEquiv s hpartition).summable_iff.2 hs).tsum_sigma'
    (fun _ => Summable.of_finite)]
  refine (hb'.tsum_le_tsum hbg hg).trans ?_
  rw [show (∑' k, g k) = (4 * C) * ∑' k : ℕ, ((k : ℝ) + 1) * min 1 (x / 2 ^ k) from
    tsum_mul_left]
  convert mul_le_mul_of_nonneg_left (tsum_dyadic_min_le x hx) (show 0 ≤ 4 * C by positivity)
    using 1
  ring

example := summable_and_tsum_weighted_min_le (fun _ : PUnit => 1) (fun _ => 0)
  (fun _ => le_rfl) (fun _ => le_rfl) (fun _ => Set.toFinite _)
  (C := 1) (by norm_num) (fun _ => by rw [tsum_zero]; positivity) (x := 2) le_rfl

end Transformer.Grokking.FiniteRecovery
