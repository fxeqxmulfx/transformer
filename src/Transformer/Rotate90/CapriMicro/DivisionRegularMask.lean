module

public import Transformer.Rotate90.CapriMicro.DivisionRegularMaskChecks
public import Transformer.Grokking.FlatSpectrum.OnesRecovery
public import Transformer.Grokking.FlatSpectrum.TablePart.RowSum

/-!
# A strict completion certificate on each nonzero division block

Source: `review/flat_spectrum.md`, *Strict nuclear completion certificates on the two splits*.
A 33-regular subgraph of the exact observed split defines a doubly
stochastic matrix. Integer column overlaps verify the Schur bound
on its centered Gram matrix.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset Matrix Grokking.FlatSpectrum
open Grokking.FlatSpectrum.TablePart (isContraction_of_row_sum)

private noncomputable def regularTransport (seed : UInt32) : Matrix (Fin 96) (Fin 96) ℂ :=
  Matrix.of fun a b => if a ∈ divisionRegularColumnSupport seed b then 1 / 33 else 0

private theorem regularTransport_gram_apply (seed : UInt32) (b c : Fin 96) :
    ((regularTransport seed)ᴴ * regularTransport seed) b c =
      (divisionRegularOverlap seed b c : ℂ) / 1089 := by
  have he (a : Fin 96) :
      star (regularTransport seed a b) * regularTransport seed a c =
        if a ∈ divisionRegularColumnSupport seed b ∩ divisionRegularColumnSupport seed c then (1 / 1089 : ℂ) else 0 := by
    simp only [regularTransport, of_apply, mem_inter]
    split_ifs <;> norm_num [Complex.star_def] <;> tauto
  rw [Matrix.mul_apply]
  simp only [conjTranspose_apply, he, ← sum_filter, sum_const, nsmul_eq_mul, divisionRegularOverlap,
    filter_mem_eq_inter, univ_inter, mul_one_div]

private theorem regularTransport_row_contraction (seed : UInt32)
    (hcol : ∀ b, ∑ a, regularTransport seed a b = 1)
    (hgram : ∀ b, divisionRegularGramRowNumerator seed b ≤ 33000) :
    IsContraction ((7 / 4 : ℂ) • (regularTransport seed - meanProj (Fin 96))) := by
  let Y := regularTransport seed
  let Q := meanProj (Fin 96)
  have hQ : Qᴴ = Q := conjTranspose_meanProj
  have hQQ : Q * Q = Q := meanProj_mul_meanProj
  have hQY : Q * Y = Q := meanProj_mul hcol
  have hYQ : Yᴴ * Q = Q := by
    have h := congrArg conjTranspose hQY
    rwa [conjTranspose_mul, hQ] at h
  have hform : (Y - Q)ᴴ * (Y - Q) = Yᴴ * Y - Q := by
    rw [conjTranspose_sub, hQ, Matrix.sub_mul, Matrix.mul_sub, Matrix.mul_sub, hYQ, hQY, hQQ,
      sub_self, sub_zero]
  have hentry (b c : Fin 96) : ‖((Y - Q)ᴴ * (Y - Q)) b c‖ =
      ((96 * (divisionRegularOverlap seed b c : ℤ) - 1089).natAbs : ℝ) / (96 * 1089) := by
    rw [hform, Matrix.sub_apply, regularTransport_gram_apply]
    have hq : Q b c = 1 / 96 := by norm_num [Q, meanProj]
    rw [hq]
    have he : (divisionRegularOverlap seed b c : ℂ) / 1089 - 1 / 96 =
        (((96 * (divisionRegularOverlap seed b c : ℤ) - 1089 : ℤ) : ℝ) : ℂ) / (96 * 1089) := by
      push_cast
      ring
    rw [he, norm_div, Complex.norm_real, Real.norm_eq_abs, Nat.cast_natAbs]
    norm_num
  have hnorm : ∀ b, ∑ c, ‖((Y - Q)ᴴ * (Y - Q)) b c‖ ≤ (4 / 7 : ℝ) ^ 2 := by
    intro b
    simp only [hentry, ← sum_div, ← Nat.cast_sum]
    change (divisionRegularGramRowNumerator seed b : ℝ) / (96 * 1089) ≤ _
    have h := (Nat.cast_le (α := ℝ)).mpr (hgram b)
    exact (div_le_div_of_nonneg_right h (by norm_num)).trans (by norm_num)
  have h := isContraction_of_row_sum (by norm_num : (0 : ℝ) < 4 / 7) hnorm
  convert h using 2; norm_num

/-- The exact nonzero block has a supported certificate with unit
row and column sums, normal contraction factor at most `4/7`, and
entry weight `1/33` on each selected edge. -/
theorem divisionSeed_nonzeroBlock_regular_certificate {seed : UInt32} (hseed : seed = 11 ∨ seed = 17)
    {table : Vector (Fin 9312) 9312} (htable : Reference.splitOrder seed = some table) :
    ∃ Y : Matrix (Fin 96) (Fin 96) ℂ,
      (∀ a b, (a.succ, b) ∉ divisionObserved table → Y a b = 0) ∧
      (∀ a, ∑ b, Y a b = 1) ∧ (∀ b, ∑ a, Y a b = 1) ∧
      IsContraction ((7 / 4 : ℂ) • (Y - meanProj (Fin 96))) ∧ frobeniusSq Y = 96 / 33 ∧
      ∀ a b, Y a b = 0 ∨ Y a b = 1 / 33 := by
  obtain ⟨hc, hr, hsupport, hgram⟩ := divisionRegularMask_checked hseed
  have hrow (a : Fin 96) : ∑ b, regularTransport seed a b = 1 := by
    unfold regularTransport
    simp only [of_apply, ← sum_filter, sum_const, nsmul_eq_mul]
    change ((divisionRegularRowSupport seed a).card : ℂ) * (1 / 33) = 1
    norm_num [hr a]
  have hcol (b : Fin 96) : ∑ a, regularTransport seed a b = 1 := by
    unfold regularTransport
    simp only [of_apply, ← sum_filter, filter_mem_eq_inter, univ_inter, sum_const, nsmul_eq_mul,
      hc b]
    norm_num
  have hfrob : frobeniusSq (regularTransport seed) = 96 / 33 := by
    have he (a b : Fin 96) : ‖regularTransport seed a b‖ ^ 2 =
      if a ∈ divisionRegularColumnSupport seed b then (1 / 1089 : ℝ) else 0 := by
      unfold regularTransport
      simp only [of_apply]
      split_ifs <;> norm_num
    unfold frobeniusSq
    rw [sum_comm]
    simp only [he, ← sum_filter, filter_mem_eq_inter, univ_inter, sum_const, nsmul_eq_mul, hc,
      card_univ, Fintype.card_fin]
    norm_num
  refine ⟨regularTransport seed, fun a b h => ?_, hrow, hcol,
    regularTransport_row_contraction seed hcol hgram, hfrob, fun a b => ?_⟩
  · change (if a ∈ divisionRegularColumnSupport seed b then (1 / 33 : ℂ) else 0) = 0
    split_ifs with hm
    · exfalso
      let slot : Fin 9312 := ⟨a.succ.val * 96 + b.val, by omega⟩
      obtain ⟨p, hp, he⟩ := Reference.divisionTrainingMask_read htable slot (hsupport b a hm)
      apply h
      apply mem_image.mpr
      refine ⟨⟨p.val, hp⟩, mem_univ _, ?_⟩
      have hslot := congrArg Fin.val he
      apply Prod.ext <;> apply Fin.ext
      · change (table.get p).val / 96 = a.succ.val
        rw [hslot]
        change (a.succ.val * 96 + b.val) / 96 = a.succ.val
        omega
      · change (table.get p).val % 96 = b.val
        rw [hslot]
        change (a.succ.val * 96 + b.val) % 96 = b.val
        omega
    · rfl
  · simp only [regularTransport, of_apply]
    split_ifs
    · exact Or.inr rfl
    · exact Or.inl rfl

/-- On each exact split, the nonzero block has a supported certificate
with unit row and column sums and normal contraction factor at most
`4/7`. No trajectory data are needed for this part of the proof. -/
theorem divisionSeed_nonzeroBlock_strict_certificate {seed : UInt32} (hseed : seed = 11 ∨ seed = 17)
    {table : Vector (Fin 9312) 9312} (htable : Reference.splitOrder seed = some table) :
    ∃ Y : Matrix (Fin 96) (Fin 96) ℂ,
      (∀ a b, (a.succ, b) ∉ divisionObserved table → Y a b = 0) ∧
      (∀ a, ∑ b, Y a b = 1) ∧ (∀ b, ∑ a, Y a b = 1) ∧
      IsContraction ((7 / 4 : ℂ) • (Y - meanProj (Fin 96))) ∧ frobeniusSq Y = 96 / 33 := by
  obtain ⟨Y, hsupp, hrow, hcol, hcontract, hfrob, _⟩ := divisionSeed_nonzeroBlock_regular_certificate hseed htable
  exact ⟨Y, hsupp, hrow, hcol, hcontract, hfrob⟩

example {table : Vector (Fin 9312) 9312} (htable : Reference.splitOrder 11 = some table) :=
  divisionSeed_nonzeroBlock_strict_certificate (Or.inl rfl) htable

end Transformer.Rotate90.CapriMicro
