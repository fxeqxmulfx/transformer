module

public import Transformer.CapriCenti.V2.Canvas
public import Mathlib.SetTheory.Cardinal.Finite

/-!
# Capri-Centi v2: fresh pixels and repeats

Source: the capri_centi notes, `model_v2.md` §1, §6 and §12. Neighbouring tiles share a row or
column of pixels, so a canvas pixel can lie in several tiles. It is fresh in the first tile, in
reading order, that contains it; drawing samples it there and copies it afterwards.
`existsUnique_fresh` shows that every canvas pixel is fresh at exactly one tile and place. The
loss of §6 scores every pixel of every tile but the first, by its fork: with `n_x` odd the first
pixel of a tile is the last of the previous one (`place_last`), so it is never fresh after the
first tile. For SD19 this gives 23,120 fork targets: 18,768 fresh and 4,352 repeats.
-/

@[expose] public section

namespace Transformer.CapriCenti.V2

open TwoPass (snake snake_lt snake_snake)

/-- Pixel `k` of tile `j` of an `n_y × n_x` grid as a place of the canvas. -/
def pixelAt (ny nx : ℕ) (j : Fin (ny * nx)) (k : Fin 81) : Fin (8 * ny + 1) × Fin (8 * nx + 1) :=
  (⟨(place nx j k).1, (place_lt j.isLt k.isLt).1⟩, ⟨(place nx j k).2, (place_lt j.isLt k.isLt).2⟩)

theorem pixelAt_injective (ny nx : ℕ) (j : Fin (ny * nx)) : Function.Injective (pixelAt ny nx j) := by
  intro a b h
  simp only [pixelAt, place, Prod.mk.injEq, Fin.mk.injEq] at h
  have hab : offset (cell nx j) a = offset (cell nx j) b := Prod.ext (by omega) (by omega)
  exact Fin.ext (offset_inj _ a.isLt b.isLt hab)

/-- Every canvas pixel lies in some tile: the strip and column of its 8 × 8 block, the last
strip and column taking the far edge. -/
theorem exists_pixelAt {ny nx : ℕ} (hy : 0 < ny) (hx : 0 < nx) (q : Fin (8 * ny + 1) × Fin (8 * nx + 1)) :
    ∃ j k, pixelAt ny nx j k = q := by
  obtain ⟨⟨y, hy'⟩, ⟨x, hx'⟩⟩ := q
  let gy := min (y / 8) (ny - 1)
  let gx := min (x / 8) (nx - 1)
  let dy := y - 8 * gy
  let dx := x - 8 * gx
  have hgy : gy < ny := by omega
  have hgx : gx < nx := by omega
  have hdy : dy < 9 := by omega
  have hdx : dx < 9 := by omega
  have hr := snake_lt (r := gy) hgx
  have hj : snake gy nx gx + gy * nx < ny * nx := by
    have : (gy + 1) * nx ≤ ny * nx := Nat.mul_le_mul_right nx hgy
    rw [Nat.add_one_mul] at this
    omega
  have hs := snake_lt (r := gx) hdy
  have hs' := snake_lt (r := gy + dy) hdx
  have hk : 9 * snake gx 9 dy + snake (gy + dy) 9 dx < 81 := by omega
  refine ⟨⟨_, hj⟩, ⟨_, hk⟩, ?_⟩
  have hdiv : (9 * snake gx 9 dy + snake (gy + dy) 9 dx) / 9 = snake gx 9 dy := by omega
  have hmod : (9 * snake gx 9 dy + snake (gy + dy) 9 dx) % 9 = snake (gy + dy) 9 dx := by omega
  simp only [pixelAt, place, offset, cell_add hr, snake_snake hgx, hdiv, hmod, snake_snake hdy,
    snake_snake hdx, Prod.mk.injEq, Fin.mk.injEq]
  omega

example : ∃ j k, pixelAt 17 17 j k = (136, 136) := exists_pixelAt (by norm_num) (by norm_num) _

/-- Pixel `k` of tile `j` is fresh when no earlier tile contains its place. -/
def Fresh (ny nx : ℕ) (j : Fin (ny * nx)) (k : Fin 81) : Prop :=
  ∀ j' < j, ∀ k', pixelAt ny nx j' k' ≠ pixelAt ny nx j k

/-- §12: every canvas pixel is fresh at exactly one tile and place, the first tile in reading
order that contains it; drawing samples it there. -/
theorem existsUnique_fresh {ny nx : ℕ} (hy : 0 < ny) (hx : 0 < nx) (q : Fin (8 * ny + 1) × Fin (8 * nx + 1)) :
    ∃! jk : Fin (ny * nx) × Fin 81, pixelAt ny nx jk.1 jk.2 = q ∧ Fresh ny nx jk.1 jk.2 := by
  classical
  let P : ℕ → Prop := fun i => ∃ h : i < ny * nx, ∃ k, pixelAt ny nx ⟨i, h⟩ k = q
  have hP : ∃ i, P i := by
    obtain ⟨j, k, h⟩ := exists_pixelAt hy hx q
    exact ⟨j, j.isLt, k, h⟩
  obtain ⟨hlt, k₀, hk₀⟩ := Nat.find_spec hP
  let j₀ : Fin (ny * nx) := ⟨Nat.find hP, hlt⟩
  have least : ∀ (j : Fin (ny * nx)) k, pixelAt ny nx j k = q → j₀ ≤ j :=
    fun j k h => Fin.le_def.2 (Nat.find_min' hP ⟨j.isLt, k, h⟩)
  refine ⟨(j₀, k₀), ⟨hk₀, fun j' hj' k' h => ?_⟩, ?_⟩
  · exact absurd (least j' k' (h.trans hk₀)) (not_le.2 hj')
  · rintro ⟨j, k⟩ ⟨h, fresh⟩
    have hj : j = j₀ := by
      rcases lt_or_eq_of_le (least j k h) with hlt' | heq
      · exact absurd (hk₀.trans h.symm) (fresh j₀ hlt' k₀)
      · exact heq.symm
    subst hj
    exact Prod.ext rfl (pixelAt_injective ny nx j₀ (h.trans hk₀.symm))

example : ∃! jk : Fin (17 * 17) × Fin 81, pixelAt 17 17 jk.1 jk.2 = (0, 0) ∧ Fresh 17 17 jk.1 jk.2 :=
  existsUnique_fresh (by norm_num) (by norm_num) (0, 0)

/-- The fresh pixels are as many as the canvas pixels. -/
theorem card_fresh {ny nx : ℕ} (hy : 0 < ny) (hx : 0 < nx) :
    Nat.card {jk : Fin (ny * nx) × Fin 81 // Fresh ny nx jk.1 jk.2} = (8 * ny + 1) * (8 * nx + 1) := by
  let f : {jk : Fin (ny * nx) × Fin 81 // Fresh ny nx jk.1 jk.2} → Fin (8 * ny + 1) × Fin (8 * nx + 1) :=
    fun jk => pixelAt ny nx jk.1.1 jk.1.2
  have hf : Function.Bijective f := by
    refine ⟨fun a b h => Subtype.ext ?_, fun q => ?_⟩
    · exact (existsUnique_fresh hy hx (f a)).unique ⟨rfl, a.2⟩ ⟨h.symm, b.2⟩
    · obtain ⟨jk, ⟨h, fresh⟩, -⟩ := existsUnique_fresh hy hx q
      exact ⟨⟨jk, fresh⟩, h⟩
  rw [Nat.card_congr (Equiv.ofBijective f hf), Nat.card_prod]
  simp only [Nat.card_eq_fintype_card, Fintype.card_fin]

/-- SD19: 289 tiles of 81 pixels cover the 137 × 137 canvas, 18,769 of them fresh. -/
example : Nat.card {jk : Fin (17 * 17) × Fin 81 // Fresh 17 17 jk.1 jk.2} = 18769 :=
  card_fresh (by norm_num) (by norm_num)

/-- With `n_x` odd, the first pixel of a tile is fresh only in the first tile. -/
theorem fresh_zero_iff {ny nx : ℕ} (hodd : nx % 2 = 1) (j : Fin (ny * nx)) :
    Fresh ny nx j 0 ↔ (j : ℕ) = 0 := by
  refine ⟨fun h => ?_, fun h j' hj' => absurd hj' (by simp [Fin.lt_def, h])⟩
  by_contra hj
  refine h ⟨j - 1, by omega⟩ (Fin.lt_def.2 (by simp only; omega)) 80 ?_
  have hp := place_last hodd (j - 1)
  rw [show j - 1 + 1 = (j : ℕ) by omega] at hp
  simp only [pixelAt, Prod.mk.injEq, Fin.mk.injEq]
  exact ⟨congrArg Prod.fst hp, congrArg Prod.snd hp⟩

example (j : Fin (17 * 17)) (h : Fresh 17 17 j 0) : (j : ℕ) = 0 := (fresh_zero_iff (by norm_num) j).1 h

/-- §6: fork row `k` of tile `j` predicts pixel `k + 1`. All canvas pixels but the first one,
which the size token's row predicts, are fresh at exactly one fork target. -/
theorem card_fresh_fork {ny nx : ℕ} (hy : 0 < ny) (hodd : nx % 2 = 1) :
    Nat.card {jk : Fin (ny * nx) × Fin 80 // Fresh ny nx jk.1 jk.2.succ} + 1 =
      (8 * ny + 1) * (8 * nx + 1) := by
  classical
  have hx : 0 < nx := by omega
  have hT : 0 < ny * nx := Nat.mul_pos hy hx
  let f : Option {jk : Fin (ny * nx) × Fin 80 // Fresh ny nx jk.1 jk.2.succ} →
      {jk : Fin (ny * nx) × Fin 81 // Fresh ny nx jk.1 jk.2}
    | none => ⟨(⟨0, hT⟩, 0), (fresh_zero_iff hodd _).2 rfl⟩
    | some jk => ⟨(jk.1.1, jk.1.2.succ), jk.2⟩
  have hf : Function.Bijective f := by
    refine ⟨fun a b h => ?_, fun ⟨⟨j, k⟩, h⟩ => ?_⟩
    · rcases a with _ | ⟨⟨j, k⟩, _⟩ <;> rcases b with _ | ⟨⟨j', k'⟩, _⟩ <;>
        simp only [f, Subtype.mk.injEq, Prod.mk.injEq] at h
      · rfl
      · exact absurd h.2.symm (Fin.succ_ne_zero _)
      · exact absurd h.2 (Fin.succ_ne_zero _)
      · obtain ⟨rfl, hk⟩ := h
        rw [Fin.succ_inj] at hk
        subst hk
        rfl
    · cases k using Fin.cases with
      | zero => exact ⟨none, Subtype.ext (Prod.ext (Fin.ext ((fresh_zero_iff hodd j).1 h).symm) rfl)⟩
      | succ k => exact ⟨some ⟨(j, k), h⟩, rfl⟩
  rw [← card_fresh hy hx, ← Nat.card_congr (Equiv.ofBijective f hf), Nat.card_eq_fintype_card,
    Nat.card_eq_fintype_card, Fintype.card_option]

/-- One strip of three tiles: 3·80 fork targets, the 9 × 25 canvas but its first pixel fresh. -/
example : Nat.card {jk : Fin (1 * 3) × Fin 80 // Fresh 1 3 jk.1 jk.2.succ} + 1 = 9 * 25 :=
  card_fresh_fork (by norm_num) (by norm_num)

/-- SD19 (§1, §6): 289 tiles and 23,120 fork targets, 18,768 of them fresh and 4,352 repeats. -/
theorem fork_targets_digit :
    tileCount 128 * tileCount 128 = 289 ∧ 289 * 80 = 23120 ∧
      Nat.card {jk : Fin (17 * 17) × Fin 80 // Fresh 17 17 jk.1 jk.2.succ} = 18768 ∧
      Nat.card {jk : Fin (17 * 17) × Fin 80 // ¬Fresh 17 17 jk.1 jk.2.succ} = 4352 := by
  classical
  have h := card_fresh_fork (ny := 17) (nx := 17) (by norm_num) (by norm_num)
  have fresh : Nat.card {jk : Fin (17 * 17) × Fin 80 // Fresh 17 17 jk.1 jk.2.succ} = 18768 := by
    omega
  refine ⟨by decide, by norm_num, fresh, ?_⟩
  rw [Nat.card_eq_fintype_card] at fresh
  rw [Nat.card_eq_fintype_card, Fintype.card_subtype_compl, fresh]
  simp

end Transformer.CapriCenti.V2
