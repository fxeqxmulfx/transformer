module

public import Transformer.Rotate90.CapriMicro.DivisionLossBounds
public import Transformer.Rotate90.CapriMicro.DivisionAdamWGateContinuity
public import Transformer.Rotate90.CapriMicro.DivisionCharacter
public import Transformer.Grokking.FlatSpectrum.MatchingBound
public import Transformer.Grokking.FlatSpectrum.FlatCapacity
public import Transformer.Grokking.FlatSpectrum.JacobiSums

/-!
# A scalar loss bound for the division criteria

Sources: `review/flat_spectrum.md`, *Theorem G for moduli one* and
*Minibatch AdamW on the same split*. The matching gives a lower
nuclear bound for the learned observations. The ideal division
table has nuclear norm 96. Frobenius error bounds the extra
nuclear norm of the full learned table, even on the zero row.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Matrix Finset Grokking.FlatSpectrum
open Filter
open Landscape.Neural (crossEntropy_nonneg)
open scoped Topology

local instance : Fact (Nat.Prime 97) := ⟨by decide⟩

private theorem nonzero_token_cast {a : Token} (h : a ≠ 0) : (a.val : ZMod 97) ≠ 0 := by
  intro he
  have hv := congrArg ZMod.val he
  rw [ZMod.val_natCast_of_lt a.isLt, ZMod.val_zero] at hv
  exact h (Fin.ext hv)

private theorem denominator_factor_norm (χ : MulChar (ZMod 97) ℂ) (b : Fin 96) :
    ‖χ ((divisionDenominator b).val : ZMod 97)⁻¹‖ = 1 := by
  apply norm_mulChar_eq_one
  apply inv_ne_zero
  apply nonzero_token_cast
  intro h
  have hv := congrArg Fin.val h
  change b.val + 1 = 0 at hv
  omega

/-- The division target has modulus one at every nonzero numerator. -/
theorem divisionTargetFeature_norm (χ : MulChar (ZMod 97) ℂ) {a : Token}
    (ha : a ≠ 0) (b : Fin 96) : ‖divisionTargetFeature χ a b‖ = 1 := by
  rw [divisionTargetFeature_eq_vecMulVec, Matrix.vecMulVec_apply, norm_mul,
    norm_mulChar_eq_one χ (nonzero_token_cast ha), denominator_factor_norm, mul_one]

/-- Both rank-one factors have squared norm 96, since only the
numerator factor has a zero entry. -/
theorem nuclearNorm_divisionTargetFeature (χ : MulChar (ZMod 97) ℂ) :
    nuclearNorm (divisionTargetFeature χ) = 96 := by
  rw [divisionTargetFeature_eq_vecMulVec, nuclearNorm_vecMulVec]
  have h (i : Fin 96) : ‖χ (i.succ.val : ZMod 97)‖ = 1 :=
    norm_mulChar_eq_one χ (nonzero_token_cast (Fin.succ_ne_zero i))
  rw [Fin.sum_univ_succ]
  simp only [Fin.val_zero, Nat.cast_zero, MulChar.map_zero, norm_zero, zero_pow (by decide : 2 ≠ 0),
    zero_add, h, denominator_factor_norm, one_pow, sum_const, card_univ, Fintype.card_fin,
    nsmul_eq_mul, mul_one]
  exact Real.mul_self_sqrt (by norm_num)

/-- Sum of squared cross-entropies across the complete division table. -/
noncomputable def divisionTotalSquaredRowLoss (w : Weights 8 16 4) : ℝ :=
  ∑ cell : Token × Fin 96, divisionRowLoss w cell.1 cell.2 ^ 2

private theorem sq_le_sum_sq {ι : Type*} [Fintype ι] (loss : ι → ℝ) (i : ι) :
    loss i ^ 2 ≤ ∑ j, loss j ^ 2 :=
  Finset.single_le_sum (s := univ) (f := fun j => loss j ^ 2) (fun j _ => sq_nonneg (loss j))
    (mem_univ i)

/-- The spectral excess bound from full squared row losses and losses
on one observed matching of the nonzero numerators. -/
noncomputable def divisionMatchingLossBound (r : Fin 96 ↪ Token) (w : Weights 8 16 4) : ℝ :=
  √(384 * divisionTotalSquaredRowLoss w) + 2 * ∑ b, divisionRowLoss w (r b) b

/-- The 96 denominator columns bound the rank in the nuclear-to-Frobenius estimate. -/
theorem division_nuclearNorm_le_sqrt_frobenius (E : Matrix Token (Fin 96) ℂ) :
    nuclearNorm E ≤ √(96 * frobeniusSq E) := by
  have hr : (E.rank : ℝ) ≤ 96 := by
    exact_mod_cast (by simpa only [Fintype.card_fin] using E.rank_le_card_width : E.rank ≤ 96)
  exact Real.le_sqrt_of_sq_le ((nuclearNorm_sq_le_rank_mul_frobeniusSq E).trans
    (mul_le_mul_of_nonneg_right hr (frobeniusSq_nonneg E)))

private theorem nuclearNorm_feature_residual_le (χ : MulChar (ZMod 97) ℂ) (w : Weights 8 16 4) :
    nuclearNorm (divisionFeature χ w - divisionTargetFeature χ) ≤
      √(384 * divisionTotalSquaredRowLoss w) := by
  let E := divisionFeature χ w - divisionTargetFeature χ
  have hF : frobeniusSq E ≤ 4 * divisionTotalSquaredRowLoss w := by
    simpa only [E, divisionTotalSquaredRowLoss, frobeniusSq, Matrix.sub_apply, Fintype.sum_prod_type]
      using divisionFeature_sqError_le_loss Finset.univ χ w
  refine (division_nuclearNorm_le_sqrt_frobenius E).trans (Real.sqrt_le_sqrt ?_)
  linarith only [hF]

/-- A single matching supplies a lower bound valid for all completions
of the trained observations. Its phases are taken from the ideal table. -/
theorem division_completion_nuclear_lower (χ : MulChar (ZMod 97) ℂ)
    (observed : Finset (Token × Fin 96)) (r : Fin 96 ↪ Token)
    (hrow : ∀ b, r b ≠ 0) (hseen : ∀ b, (r b, b) ∈ observed) (w : Weights 8 16 4)
    (Y : Matrix Token (Fin 96) ℂ)
    (hY : ∀ cell ∈ observed, Y cell.1 cell.2 = divisionFeature χ w cell.1 cell.2) :
    96 - 2 * (∑ b, divisionRowLoss w (r b) b) ≤ nuclearNorm Y := by
  let phase (b : Fin 96) := divisionTargetFeature χ (r b) b
  have hp (b : Fin 96) : ‖phase b‖ = 1 := divisionTargetFeature_norm χ (hrow b) b
  have he (b : Fin 96) :
      1 - 2 * divisionRowLoss w (r b) b ≤ (star (phase b) * Y (r b) b).re := by
    have hval : star (phase b) * phase b = 1 := by
      rw [Complex.star_def, Complex.conj_mul', hp]
      norm_num
    have h := Complex.re_le_norm (star (phase b) * (phase b - Y (r b) b))
    rw [norm_mul, norm_star, hp, one_mul, mul_sub, hval, Complex.sub_re, Complex.one_re,
      norm_sub_rev] at h
    have hmatch : Y (r b) b = divisionFeature χ w (r b) b := hY (r b, b) (hseen b)
    rw [hmatch] at h ⊢
    have h' := divisionFeature_error_le_rowLoss χ w (r b) b
    change ‖divisionFeature χ w (r b) b - phase b‖ ≤ _ at h'
    linarith
  have hs := Finset.sum_le_sum (s := univ) fun b _ => he b
  simp only [sum_sub_distrib, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul,
    Nat.cast_ofNat, mul_one, ← mul_sum] at hs
  exact hs.trans (matched_phase_sum_le_nuclearNorm r phase hp Y)

/-- An upper bound on the true completion gap using only row losses
and one fixed observed matching. -/
theorem division_nuclearGap_le_matchingLoss (χ : MulChar (ZMod 97) ℂ)
    (observed : Finset (Token × Fin 96)) (r : Fin 96 ↪ Token)
    (hrow : ∀ b, r b ≠ 0) (hseen : ∀ b, (r b, b) ∈ observed) (w : Weights 8 16 4)
    (Y : Matrix Token (Fin 96) ℂ)
    (hY : ∀ cell ∈ observed, Y cell.1 cell.2 = divisionFeature χ w cell.1 cell.2) :
    nuclearNorm (divisionFeature χ w) ≤ nuclearNorm Y + divisionMatchingLossBound r w := by
  have hu := nuclearNorm_add_le (divisionTargetFeature χ) (divisionFeature χ w - divisionTargetFeature χ)
  rw [add_sub_cancel, nuclearNorm_divisionTargetFeature] at hu
  unfold divisionMatchingLossBound
  linarith only [hu, nuclearNorm_feature_residual_le χ w,
    division_completion_nuclear_lower χ observed r hrow hseen w Y hY]

/-- The scalar bound below one also controls the training code error
and forces each held-out correct logit above its competitors. -/
theorem divisionStrictBounds_of_matchingLoss (χ : MulChar (ZMod 97) ℂ)
    (observed : Finset (Token × Fin 96)) (r : Fin 96 ↪ Token)
    (hrow : ∀ b, r b ≠ 0) (hseen : ∀ b, (r b, b) ∈ observed)
    (w : Weights 8 16 4) (hsmall : divisionMatchingLossBound r w < 1) :
    w ∈ divisionStrictBounds observed χ := by
  have hpos (a b) : 0 ≤ divisionRowLoss w a b := crossEntropy_nonneg _ _
  have htotal : 0 ≤ divisionTotalSquaredRowLoss w := Finset.sum_nonneg fun _ _ => sq_nonneg _
  have hsum : 0 ≤ ∑ b, divisionRowLoss w (r b) b := Finset.sum_nonneg fun b _ => hpos _ b
  have hsqrt : √(384 * divisionTotalSquaredRowLoss w) < 1 := by
    unfold divisionMatchingLossBound at hsmall
    linarith
  have hs : divisionTotalSquaredRowLoss w < 1 / 384 := by
    have hsq := Real.sq_sqrt (show 0 ≤ 384 * divisionTotalSquaredRowLoss w by positivity)
    nlinarith [Real.sqrt_nonneg (384 * divisionTotalSquaredRowLoss w)]
  refine ⟨?_, ⟨divisionMatchingLossBound r w, hsmall, ?_⟩, ?_⟩
  · change (∑ cell ∈ observed,
        ‖divisionFeature χ w cell.1 cell.2 - divisionTargetFeature χ cell.1 cell.2‖ ^ 2) < 1
    have hpart : (∑ cell ∈ observed, divisionRowLoss w cell.1 cell.2 ^ 2) ≤
        divisionTotalSquaredRowLoss w :=
      Finset.sum_le_sum_of_subset_of_nonneg (subset_univ _) (fun _ _ _ => sq_nonneg _)
    have h := divisionFeature_sqError_le_loss observed χ w
    linarith only [h, hpart, hs]
  · exact fun Y hY => division_nuclearGap_le_matchingLoss χ observed r hrow hseen w Y hY
  · have hlog : (1 / 4 : ℝ) < Real.log 2 := by
      have h := Real.log_le_sub_one_of_pos (show 0 < (2 : ℝ)⁻¹ by norm_num)
      rw [Real.log_inv] at h
      linarith
    apply division_heldoutMargin_of_loss_cap observed w (by norm_num : (0 : ℝ) < 1 / 4) hlog
    intro cell _
    have hcell : divisionRowLoss w cell.1 cell.2 ^ 2 ≤ divisionTotalSquaredRowLoss w :=
      sq_le_sum_sq (fun c : Token × Fin 96 => divisionRowLoss w c.1 c.2) cell
    nlinarith only [hcell, hs]

/-- A matching and a single strict scalar loss bound after update 2001
give the strict limit required by the seed-17 problem. The first rate is
preserved. The probe is the prescribed one at 5. -/
theorem division_adamW_limit_of_immediate_matchingLoss (r : Fin 96 ↪ Token)
    (hrow : ∀ b, r b ≠ 0)
    (hseen : ∀ b, (r b, b) ∈ divisionObserved (divisionAdamWFrozenState 0).table)
    {jump : ℝ} (hj : 0 < jump) (hsmall : divisionMatchingLossBound r (divisionAdamWFrozenJump 0 jump) < 1) :
    ∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (w : Weights 8 16 4)
      (χ : MulChar (ZMod 97) ℂ),
      rate 0 = jump ∧ (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rate t = some (state t)) ∧
      Tendsto (fun t => (state t).weights) atTop (𝓝 w) ∧
      Function.Injective χ ∧ χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I) ∧
      w ∈ divisionStrictBounds (divisionObserved (state 0).table) χ := by
  obtain ⟨χ, hχ, hfive⟩ := exists_divisionCharacter
  let observed := divisionObserved (divisionAdamWFrozenState 0).table
  have hm := divisionStrictBounds_of_matchingLoss χ observed r hrow hseen _ hsmall
  obtain ⟨rate, state, w, hr0, hrun, ht, hp, hlim, hw, hbounds⟩ :=
    division_adamW_limit_mem_of_immediate_jump (isOpen_divisionStrictBounds observed χ) hj hm
  exact ⟨rate, state, w, χ, hr0, hp, hlim, hrun, hw, hχ, hfive, ht 0 ▸ hbounds⟩

example (χ : MulChar (ZMod 97) ℂ) : ‖divisionTargetFeature χ 1 0‖ = 1 :=
  divisionTargetFeature_norm χ (by decide) 0

example (χ : MulChar (ZMod 97) ℂ) (w : Weights 8 16 4) :=
  let r : Fin 96 ↪ Token := ⟨Fin.succ, Fin.succ_injective _⟩
  division_completion_nuclear_lower χ univ r Fin.succ_ne_zero (fun _ => by simp)
    w (divisionFeature χ w) (fun _ _ => rfl)

example (χ : MulChar (ZMod 97) ℂ) (w : Weights 8 16 4) :=
  let r : Fin 96 ↪ Token := ⟨Fin.succ, Fin.succ_injective _⟩
  division_nuclearGap_le_matchingLoss χ univ r Fin.succ_ne_zero (fun _ => by simp)
    w (divisionFeature χ w) (fun _ _ => rfl)

end Transformer.Rotate90.CapriMicro
