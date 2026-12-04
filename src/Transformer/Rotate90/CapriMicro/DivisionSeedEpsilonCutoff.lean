module

public import Transformer.Rotate90.CapriMicro.DivisionEffectiveEpsilonCutoff
public import Transformer.Rotate90.CapriMicro.DivisionSeedMatchingFamily
public import Transformer.Rotate90.CapriMicro.DivisionCenteredContinuation
public import Mathlib.Algebra.BigOperators.Group.Finset.Sigma

/-!
# RMS epsilon cutoffs on the exact seeded splits

Source: `review/flat_spectrum.md`, *An upper cutoff on the effective RMS
epsilon*. The two verified masks each supply at least 3,072 observed
nonzero labels, and each has a nonzero held-out label.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset

private theorem divisionLabel_ne_zero {a : Token} (ha : a ≠ 0) (b : Fin 96) :
    division97Label a (divisionDenominator b) ≠ 0 := by
  let : Fact (Nat.Prime 97) := ⟨by decide⟩
  have hb : divisionDenominator b ≠ 0 := by
    intro h
    have ht := congrArg Fin.val h
    change b.val + 1 = 0 at ht
    omega
  change (a.val : ZMod 97) / ((divisionDenominator b).val : ZMod 97) ≠ 0
  have hcast (q : Token) : (q.val : ZMod 97) = (show ZMod 97 from q) :=
    ZMod.natCast_zmod_val (show ZMod 97 from q)
  rw [hcast, hcast]
  exact div_ne_zero ha hb

/-- At least 3,072 observed cells have nonzero labels on each of the
two exact splits. The verified degree bound supplies 32 in each column. -/
theorem divisionSeed_observed_nonzero_subset {seed : UInt32} (hseed : seed = 11 ∨ seed = 17)
    {table : Vector (Fin 9312) 9312} (htable : Reference.splitOrder seed = some table) :
    ∃ rows : Finset (Token × Fin 96), rows ⊆ divisionObserved table ∧ 3072 ≤ rows.card ∧
      ∀ cell ∈ rows, division97Label cell.1 (divisionDenominator cell.2) ≠ 0 := by
  obtain ⟨N, _, hseen, hcol, _⟩ := divisionSeed_observed_grouped_pairs hseed htable
  let embed : (Σ _ : Fin 96, Fin 96) ↪ Token × Fin 96 :=
    ⟨fun cell => (cell.2.succ, cell.1), by
      rintro ⟨b, a⟩ ⟨b', a'⟩ h
      obtain ⟨ha, rfl⟩ := Prod.mk.inj h
      have haa : a = a' := Fin.succ_injective 96 ha
      subst a'
      rfl⟩
  let rows := ((univ : Finset (Fin 96)).sigma N).map embed
  refine ⟨rows, ?_, ?_, ?_⟩
  · intro cell hcell
    obtain ⟨⟨b, a⟩, hab, rfl⟩ := mem_map.mp hcell
    exact hseen b a (mem_sigma.mp hab).2
  · rw [show rows.card = ∑ b : Fin 96, (N b).card by simp [rows, card_sigma]]
    calc
      3072 = ∑ _ : Fin 96, (32 : ℕ) := by simp
      _ ≤ _ := sum_le_sum fun b _ => hcol b
  · intro cell hcell
    obtain ⟨⟨b, a⟩, _, rfl⟩ := mem_map.mp hcell
    exact divisionLabel_ne_zero (Fin.succ_ne_zero a) b

private theorem exists_heldout_of_embedding {A : Type*} (cells : Finset A)
    (embed : A ↪ Token × Fin 96) (observed : Finset (Token × Fin 96))
    (hcard : observed.card < cells.card)
    (hlabel : ∀ pair : A, division97Label (embed pair).1 (divisionDenominator (embed pair).2) ≠ 0) :
    ∃ cell ∉ observed, division97Label cell.1 (divisionDenominator cell.2) ≠ 0 := by
  have hn : ¬ cells.map embed ⊆ observed := by
    intro h
    apply (not_le_of_gt hcard)
    simpa only [card_map] using card_le_card h
  obtain ⟨cell, hcell, hnot⟩ := not_subset.mp hn
  obtain ⟨pair, _, heq⟩ := mem_map.mp hcell
  exact ⟨cell, hnot, heq ▸ hlabel pair⟩

/-- The observed half cannot contain all nonzero-label cells. -/
theorem division_exists_heldout_nonzero (table : Vector (Fin 9312) 9312) :
    ∃ cell ∉ divisionObserved table, division97Label cell.1 (divisionDenominator cell.2) ≠ 0 := by
  let embed : (Fin 96 × Fin 96) ↪ Token × Fin 96 :=
    ⟨fun cell => (cell.1.succ, cell.2), by
      rintro ⟨a, b⟩ ⟨a', b'⟩ h
      obtain ⟨ha, rfl⟩ := Prod.mk.inj h
      have haa : a = a' := Fin.succ_injective 96 ha
      subst a'
      rfl⟩
  refine exists_heldout_of_embedding univ embed (divisionObserved table) ?_ fun pair =>
    divisionLabel_ne_zero (Fin.succ_ne_zero pair.1) pair.2
  rw [card_univ, Fintype.card_prod, Fintype.card_fin]
  exact (divisionObserved_card_le table).trans_lt (by norm_num)

/-- The training budget on the scale-selected direction of either
checkpoint bounds the allowed positive RMS epsilon. -/
theorem division_seed_effective_epsilon_le_of_training_budget
    {seed : UInt32} (hseed : seed = 11 ∨ seed = 17) {s : DivisionAdamWState}
    (hs : divisionAdamWRun 2000 seed = some s) (χ : MulChar (ZMod 97) ℂ) (hχ : χ ≠ 1)
    {eps : ℝ} (heps : 0 < eps)
    (hbudget : let v := divisionReciprocalRateWeights s.weights (divisionNativeDirection s 0) 0
      let X := divisionFeatureOfLogits χ (divisionLogitTable eps v)
      ∑ cell ∈ divisionObserved s.table, ‖X cell.1 cell.2 - divisionTargetFeature χ cell.1 cell.2‖ ^ 2 ≤ 1) :
    let v := divisionReciprocalRateWeights s.weights (divisionNativeDirection s 0) 0
    eps ≤ 4 * capriLogitBoundCoefficient v / Real.log 3072 := by
  dsimp only
  obtain ⟨rows, hsub, hcard, hlabel⟩ := divisionSeed_observed_nonzero_subset hseed (divisionAdamWRun_split hs)
  have hne : rows.Nonempty := card_pos.mp (by omega)
  have h := division_effective_epsilon_le_of_training_budget χ hχ _ heps _ rows hsub hne hlabel hbudget
  have hcard' : (3072 : ℝ) ≤ rows.card := by exact_mod_cast hcard
  apply (le_div_iff₀ (Real.log_pos (by norm_num : (1 : ℝ) < 3072))).mpr
  exact (mul_le_mul_of_nonneg_left (Real.log_le_log (by norm_num) hcard') heps.le).trans h

/-- The signed recovery region for the scale-selected ray of either seed
requires epsilon strictly below the forward logit coefficient divided
by five. This uses the exact split and a held-out nonzero answer. -/
theorem division_effective_epsilon_lt_of_checkpoint_recovery_region
    (s : DivisionAdamWState) (χ : MulChar (ZMod 97) ℂ) (hχ : χ ≠ 1)
    (hfive : χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I))
    {eps : ℝ} (heps : 0 < eps)
    (hcert : divisionLogitTable eps
      (divisionReciprocalRateWeights s.weights (divisionNativeDirection s 0) 0) ∈
      divisionStrictRecoveryLogitRegion χ (divisionObserved s.table)) :
    let v := divisionReciprocalRateWeights s.weights (divisionNativeDirection s 0) 0
    eps < capriLogitBoundCoefficient v / 5 := by
  obtain ⟨cell, hcell, hc⟩ := division_exists_heldout_nonzero s.table
  have h := division_effective_epsilon_lt_of_affineRecovery χ hχ hfive _ heps _ hcert.2 cell hcell hc
  apply (lt_div_iff₀ (by norm_num : (0 : ℝ) < 5)).mpr
  simpa only [mul_comm eps] using h

example (table : Vector (Fin 9312) 9312) (h : Reference.splitOrder 17 = some table) :=
  divisionSeed_observed_nonzero_subset (Or.inr rfl) h

end Transformer.Rotate90.CapriMicro
