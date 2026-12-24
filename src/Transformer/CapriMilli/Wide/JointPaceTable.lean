module

public import Transformer.CapriMilli.Wide.JointSize
public import Transformer.CapriMilli.V3.Basic

/-!
# A much wider Capri-Milli, all weights trained together: small tables

The stream starts from the row of `c`, against which the class `c` is scored, so `c` has the lead.
In a network with one block and rows of mean square `1` one write cannot make up for it
(`last_block_not_enough`). For a table that starts small it can: the lead of `c` is of the second
order in the rows and what a write adds is of the first.

`SmallTable` says that every row of the table has a mean square between `eps / 27` and `eps / 21`,
where `eps` is that of RMSNorm, and that the cosine of two different rows is at most `1 / 10`. Then
the normalized rows have mean squares between `1 / 28` and `1 / 22`. The write `23 / 5` times the
normalized row of the right class gives this class a lead of at least `C / 32` over every other, for
`C` channels (`SmallTable.lead_of_small`). The size of the table is chosen here.
The program of `experiments/capri_milli_v3` starts it with numbers of variance `1 / 128`, which is
about `800 eps`.

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`, in the real arithmetic
of `CapriMilli.V3.Defs`.
-/

@[expose] public section

open Transformer.Capri (rowEps)
open Transformer.CapriMilli.V3 (rowEps_pos)
open Transformer.Landscape.Neural (meanSquare meanSquare_nonneg rmsNorm)

namespace Transformer.CapriMilli.Wide

/-- Rows of mean squares between `eps / 27` and `eps / 21` with cosines of at most `1 / 10`. -/
structure SmallTable {token channel : Type*} [Fintype channel] (raw : token → channel → ℝ) :
    Prop where
  low : ∀ row, rowEps / 27 ≤ meanSquare (raw row)
  high : ∀ row, meanSquare (raw row) ≤ rowEps / 21
  apart : ∀ row other, row ≠ other →
    (raw row ⬝ᵥ raw other) ^ 2 ≤ 1 / 100 * ((raw row ⬝ᵥ raw row) * (raw other ⬝ᵥ raw other))

variable {token channel : Type*} [Fintype channel] [Nonempty channel] {raw : token → channel → ℝ}

omit [Nonempty channel] in
theorem rmsNorm_dotProduct (eps : ℝ) (left right : channel → ℝ) :
    rmsNorm eps left ⬝ᵥ rmsNorm eps right =
      left ⬝ᵥ right / (√(eps + meanSquare left) * √(eps + meanSquare right)) := by
  simp only [rmsNorm, dotProduct, Finset.sum_div]
  exact Finset.sum_congr rfl fun index _ => by rw [div_mul_div_comm]

theorem dotProduct_self_eq_card_mul (vector : channel → ℝ) :
    vector ⬝ᵥ vector = Fintype.card channel * meanSquare vector := by
  rw [meanSquare, mul_div_cancel₀ _ (by exact_mod_cast Fintype.card_ne_zero)]
  simp only [dotProduct, sq]

theorem SmallTable.normalized_self (small : SmallTable raw) (row : token) :
    Fintype.card channel / 28 ≤ rmsNorm rowEps (raw row) ⬝ᵥ rmsNorm rowEps (raw row) ∧
      rmsNorm rowEps (raw row) ⬝ᵥ rmsNorm rowEps (raw row) ≤ Fintype.card channel / 22 := by
  have eps_pos := rowEps_pos
  have low := small.low row
  have high := small.high row
  have total : 0 < rowEps + meanSquare (raw row) := by linarith [meanSquare_nonneg (raw row)]
  have count : (0 : ℝ) < Fintype.card channel := by exact_mod_cast Fintype.card_pos
  rw [rmsNorm_dotProduct, Real.mul_self_sqrt total.le, dotProduct_self_eq_card_mul]
  constructor
  · rw [div_le_div_iff₀ (by norm_num) total, mul_assoc]
    exact mul_le_mul_of_nonneg_left (by linarith) count.le
  · rw [div_le_div_iff₀ total (by norm_num), mul_assoc]
    exact mul_le_mul_of_nonneg_left (by linarith) count.le

theorem SmallTable.normalized_apart (small : SmallTable raw) {row other : token}
    (different : row ≠ other) :
    |rmsNorm rowEps (raw row) ⬝ᵥ rmsNorm rowEps (raw other)| ≤ Fintype.card channel / 220 := by
  have eps_pos := rowEps_pos
  have first := small.normalized_self row
  have second := small.normalized_self other
  have total (each : token) : 0 < rowEps + meanSquare (raw each) := by
    linarith [meanSquare_nonneg (raw each)]
  refine abs_le_of_sq_le_sq ?_ (by positivity)
  have scaled : (rmsNorm rowEps (raw row) ⬝ᵥ rmsNorm rowEps (raw other)) ^ 2 ≤ 1 / 100 *
      ((rmsNorm rowEps (raw row) ⬝ᵥ rmsNorm rowEps (raw row)) *
        (rmsNorm rowEps (raw other) ⬝ᵥ rmsNorm rowEps (raw other))) := by
    simp only [rmsNorm_dotProduct, Real.mul_self_sqrt (total _).le, div_pow, mul_pow,
      Real.sq_sqrt (total _).le]
    rw [div_mul_div_comm, mul_div_assoc']
    exact div_le_div_of_nonneg_right (small.apart row other different)
      (mul_pos (total _) (total _)).le
  have product := mul_le_mul first.2 second.2 (dotProduct_self_nonneg' _) (by positivity)
  calc _ ≤ _ := scaled
    _ ≤ 1 / 100 * (Fintype.card channel / 22 * (Fintype.card channel / 22)) := by gcongr
    _ = (Fintype.card channel / 220) ^ 2 := by ring

/-- **One write gives the right class the lead.** The stream is the normalized row of `own` plus
`scale` times a write `before` of mean square at most `1 / 400`. The write `23 / 5` times the
normalized row of `target` leaves every other row behind by at least `C / 32`. -/
theorem SmallTable.lead_of_small (small : SmallTable raw) {scale : ℝ} (scale_ge : 7 / 10 ≤ scale)
    {before : channel → ℝ} (quiet : meanSquare before ≤ 1 / 400) (own : token)
    {target other : token} (wrong : other ≠ target) :
    scoresAfter scale (fun row => rmsNorm rowEps (raw row))
        (fun index => rmsNorm rowEps (raw own) index + scale * before index)
        ((23 / 5 : ℝ) • rmsNorm rowEps (raw target)) other + Fintype.card channel / 32 ≤
      scoresAfter scale (fun row => rmsNorm rowEps (raw row))
        (fun index => rmsNorm rowEps (raw own) index + scale * before index)
        ((23 / 5 : ℝ) • rmsNorm rowEps (raw target)) target := by
  set rows := fun row => rmsNorm rowEps (raw row) with rows_eq
  set count := (Fintype.card channel : ℝ) with count_eq
  have count_pos : 0 < count := Nat.cast_pos.2 Fintype.card_pos
  have own_size (row : token) := small.normalized_self row
  have crosses {row column : token} (different : row ≠ column) :=
    abs_le.1 (small.normalized_apart different)
  have score (row : token) : scoresAfter scale rows
      (fun index => rows own index + scale * before index) ((23 / 5 : ℝ) • rows target) row =
      rows own ⬝ᵥ rows row + scale * (before ⬝ᵥ rows row) +
        scale * (23 / 5 * (rows target ⬝ᵥ rows row)) := by
    simp only [scoresAfter, dotProduct, Finset.mul_sum, ← Finset.sum_add_distrib, Pi.smul_apply,
      smul_eq_mul]
    exact Finset.sum_congr rfl fun index _ => by ring
  have lead : -(count / 20) ≤ rows own ⬝ᵥ rows target - rows own ⬝ᵥ rows other := by
    by_cases at_target : own = target
    · subst at_target
      have := (own_size own).1
      have := (crosses wrong.symm).2
      linarith
    · have := (crosses at_target).1
      by_cases at_other : own = other
      · subst at_other
        have := (own_size own).2
        linarith
      · have := (crosses at_other).2
        linarith
  have noise : -(count / 60) ≤ before ⬝ᵥ rows target - before ⬝ᵥ rows other := by
    rw [← dotProduct_sub]
    have before_le : before ⬝ᵥ before ≤ count * (1 / 400) := by
      rw [dotProduct_self_eq_card_mul]
      exact mul_le_mul_of_nonneg_left quiet count_pos.le
    have gap_le : (rows target - rows other) ⬝ᵥ (rows target - rows other) ≤ count / 10 := by
      have := (own_size target).2
      have := (own_size other).2
      have := (crosses wrong).1
      simp only [sub_dotProduct, dotProduct_sub, dotProduct_comm (rows target) (rows other)]
      linarith
    refine (abs_le.1 (abs_le_of_sq_le_sq ((dotProduct_sq_le _ _).trans
      ((mul_le_mul before_le gap_le (dotProduct_self_nonneg' _) (by positivity)).trans ?_))
        (by positivity))).1
    nlinarith
  have gain : 7 / 50 * count ≤ 23 / 5 * (rows target ⬝ᵥ rows target) -
      23 / 5 * (rows target ⬝ᵥ rows other) := by
    have := (own_size target).1
    have := (crosses wrong.symm).2
    linarith
  rw [score, score]
  nlinarith

omit [Nonempty channel] in
/-- **Small tables exist** as soon as there are as many channels as rows: multiples of different
unit rows. -/
theorem exists_smallTable [Fintype token] (room : Fintype.card token ≤ Fintype.card channel) :
    ∃ raw : token → channel → ℝ, SmallTable raw := by
  classical
  obtain ⟨place⟩ := Function.Embedding.nonempty_of_card_le room
  set size := √(Fintype.card channel * (rowEps / 24)) with size_eq
  have eps_pos := rowEps_pos
  have size_sq : size ^ 2 = Fintype.card channel * (rowEps / 24) := Real.sq_sqrt (by positivity)
  have total (row : token) :
      meanSquare (Pi.single (place row) size : channel → ℝ) = rowEps / 24 := by
    have : Nonempty channel := ⟨place row⟩
    have count : (Fintype.card channel : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
    have squares : ∑ index, (Pi.single (place row) size : channel → ℝ) index ^ 2 = size ^ 2 := by
      rw [Finset.sum_eq_single (place row) (fun other _ different => by simp [different])
        (fun absent => absurd (Finset.mem_univ _) absent), Pi.single_eq_same]
    rw [meanSquare, squares, size_sq, mul_div_cancel_left₀ _ count]
  refine ⟨fun row => Pi.single (place row) size, ⟨fun row => ?_, fun row => ?_,
    fun row other different => ?_⟩⟩
  · rw [total]
    linarith
  · rw [total]
    linarith
  · rw [single_dotProduct, Pi.single_eq_of_ne (place.injective.ne different), mul_zero,
      zero_pow two_ne_zero]
    exact mul_nonneg (by norm_num)
      (mul_nonneg (dotProduct_self_nonneg' _) (dotProduct_self_nonneg' _))

/-! The witnesses: two rows of three channels, and the write `0` before. -/

example : ∃ raw : Fin 2 → Fin 3 → ℝ, 3 / 28 ≤ rmsNorm rowEps (raw 0) ⬝ᵥ rmsNorm rowEps (raw 0) ∧
    |rmsNorm rowEps (raw 0) ⬝ᵥ rmsNorm rowEps (raw 1)| ≤ 3 / 220 := by
  obtain ⟨raw, small⟩ := exists_smallTable (token := Fin 2) (channel := Fin 3) (by simp)
  exact ⟨raw, by simpa using (small.normalized_self 0).1,
    by simpa using small.normalized_apart (row := 0) (other := 1) (by decide)⟩

example : ∃ raw : Fin 2 → Fin 3 → ℝ,
    let rows := fun row => rmsNorm rowEps (raw row)
    let write := (23 / 5 : ℝ) • rows 0
    scoresAfter 1 rows (fun index => rows 0 index + 1 * 0) write 1 + (Fintype.card (Fin 3) : ℝ) / 32
      ≤ scoresAfter 1 rows (fun index => rows 0 index + 1 * 0) write 0 := by
  obtain ⟨raw, small⟩ := exists_smallTable (token := Fin 2) (channel := Fin 3) (by simp)
  exact ⟨raw, small.lead_of_small (scale := 1) (by norm_num) (before := 0) (by simp [meanSquare]) 0
    (target := 0) (other := 1) (by decide)⟩

end Transformer.CapriMilli.Wide
