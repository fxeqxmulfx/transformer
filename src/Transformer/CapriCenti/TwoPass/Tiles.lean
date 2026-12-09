module

public import Mathlib.Data.Nat.Find
public import Mathlib.SetTheory.Cardinal.Finite
public import Mathlib.Tactic.Linarith
public import Mathlib.Tactic.NormNum

/-!
# Two-pass Capri-Centi: the tiles of a padded image

Source: the capri_centi notes, `model_en.md` §7, and `Geometry` in
`experiments/capri_centi_image_recognize/two_pass_model.cpp`. An image of side `side` is
padded to `8n + 1` with `n = ⌈(side − 1)/8⌉` by repeating its last row and column, and cut
into `n × n` tiles of `9 × 9` pixels whose neighbours share an edge. The tiles, and the
pixels of a tile, are read in a snake: even rows left to right, odd rows right to left.
A pixel is fresh in the first tile that contains it. `existsUnique_fresh` shows that every
padded pixel is fresh exactly once, which is why the sampler draws each pixel once.
-/

@[expose] public section

namespace Transformer.CapriCenti.TwoPass

/-- Place `i` of row `r` of a snake over `m` places: even rows run forwards, odd rows back. -/
def snake (r m i : ℕ) : ℕ := if r % 2 = 0 then i else m - 1 - i

theorem snake_lt {r m i : ℕ} (h : i < m) : snake r m i < m := by
  unfold snake; split <;> omega

theorem snake_snake {r m i : ℕ} (h : i < m) : snake r m (snake r m i) = i := by
  unfold snake; split <;> omega

/-- Row 1 of a 16-place snake runs backwards: place 3 holds 12, and 12 holds 3. -/
example : snake 1 16 3 < 16 ∧ snake 1 16 (snake 1 16 3) = 3 :=
  ⟨snake_lt (by norm_num), snake_snake (by norm_num)⟩

/-- `n = ⌈(side − 1)/8⌉` tiles across: `(side - o + stride - 1) / stride` in the code. -/
def grid (side : ℕ) : ℕ := (side - 1 + 7) / 8

/-- The padded side `8n + 1`. -/
def padded (side : ℕ) : ℕ := 8 * grid side + 1

/-- The SD19 digits of side 128 make 16 × 16 tiles of a 129 × 129 image. -/
theorem grid_digit : grid 128 = 16 ∧ padded 128 = 129 := by decide

/-- Pixel `k` of a tile in snake order, as its row and column inside the tile. -/
def offset (k : Fin 81) : Fin 9 × Fin 9 :=
  (⟨k / 9, by omega⟩, ⟨snake (k / 9) 9 (k % 9), snake_lt (by omega)⟩)

theorem offset_injective : Function.Injective offset := by
  intro a b h
  simp only [offset, Prod.mk.injEq, Fin.mk.injEq] at h
  obtain ⟨hy, hx⟩ := h
  rw [hy] at hx
  have := snake_snake (r := (b : ℕ) / 9) (m := 9) (i := (a : ℕ) % 9) (by omega)
  rw [hx, snake_snake (by omega)] at this
  ext
  omega

theorem pos_of_lt_mul_self {n j : ℕ} (h : j < n * n) : 0 < n := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · simp at h
  · exact hn

example : 0 < 16 := pos_of_lt_mul_self (j := 255) (by norm_num)

/-- Tile `j` in snake order over an `n × n` grid, as its grid row and column. -/
def cell (n : ℕ) (j : Fin (n * n)) : Fin n × Fin n :=
  have hn := pos_of_lt_mul_self j.isLt
  (⟨j / n, (Nat.div_lt_iff_lt_mul hn).2 j.isLt⟩, ⟨snake (j / n) n (j % n), snake_lt (Nat.mod_lt _ hn)⟩)

/-- Row and column, in the padded image, of pixel `k` of tile `j`. -/
def pixel (n : ℕ) (j : Fin (n * n)) (k : Fin 81) : Fin (8 * n + 1) × Fin (8 * n + 1) :=
  (⟨8 * (cell n j).1 + (offset k).1, by have := (cell n j).1.isLt; have := (offset k).1.isLt; omega⟩,
    ⟨8 * (cell n j).2 + (offset k).2, by have := (cell n j).2.isLt; have := (offset k).2.isLt; omega⟩)

/-- `Geometry::tiles_of`: pixel `k` of tile `j` reads the image at its padded place, whose rows
and columns past the image repeat the last one. -/
def tilesOf {side : ℕ} [NeZero side] (image : Fin side → Fin side → Fin 256)
    (j : Fin (grid side * grid side)) (k : Fin 81) : Fin 256 :=
  have := NeZero.pos side
  image ⟨min (pixel (grid side) j k).1 (side - 1), by omega⟩ ⟨min (pixel (grid side) j k).2 (side - 1), by omega⟩

/-- Within one tile, different pixels lie at different places of the image. -/
theorem pixel_injective (n : ℕ) (j : Fin (n * n)) : Function.Injective (pixel n j) := by
  intro a b h
  simp only [pixel, Prod.mk.injEq, Fin.mk.injEq] at h
  apply offset_injective
  ext <;> omega

/-- A grid row or column `g < n` and a place `d ≤ 8` inside a tile for every padded coordinate. -/
theorem exists_split {n : ℕ} (hn : 0 < n) (c : Fin (8 * n + 1)) :
    ∃ g : Fin n, ∃ d : Fin 9, 8 * (g : ℕ) + d = c := by
  have hc := c.isLt
  refine ⟨⟨min ((c : ℕ) / 8) (n - 1), by omega⟩, ⟨(c : ℕ) - 8 * min ((c : ℕ) / 8) (n - 1), by omega⟩, ?_⟩
  simp only
  omega

/-- Every pixel of the padded image lies in some tile. -/
theorem exists_pixel {n : ℕ} (hn : 0 < n) (q : Fin (8 * n + 1) × Fin (8 * n + 1)) :
    ∃ j k, pixel n j k = q := by
  obtain ⟨gy, dy, hy⟩ := exists_split hn q.1
  obtain ⟨gx, dx, hx⟩ := exists_split hn q.2
  have hj : (gy : ℕ) * n + snake gy n gx < n * n := by
    have hs := snake_lt (r := gy) gx.isLt
    have hg : ((gy : ℕ) + 1) * n ≤ n * n := Nat.mul_le_mul_right n gy.isLt
    rw [Nat.add_one_mul] at hg
    linarith
  have hk : 9 * (dy : ℕ) + snake dy 9 dx < 81 := by
    have := snake_lt (r := dy) dx.isLt
    omega
  refine ⟨⟨_, hj⟩, ⟨_, hk⟩, ?_⟩
  have hdiv : ((gy : ℕ) * n + snake gy n gx) / n = gy := by
    rw [Nat.mul_comm, Nat.mul_add_div hn, Nat.div_eq_of_lt (snake_lt gx.isLt), Nat.add_zero]
  have hmod : ((gy : ℕ) * n + snake gy n gx) % n = snake gy n gx := by
    rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt (snake_lt gx.isLt)]
  have hdy : (9 * (dy : ℕ) + snake dy 9 dx) / 9 = dy := by
    have := snake_lt (r := dy) dx.isLt
    omega
  have hdx : (9 * (dy : ℕ) + snake dy 9 dx) % 9 = snake dy 9 dx := by
    have := snake_lt (r := dy) dx.isLt
    omega
  ext
  · simp only [pixel, cell, offset, hdiv, hdy]
    exact hy
  · simp only [pixel, cell, offset, hdiv, hmod, hdy, hdx, snake_snake gx.isLt, snake_snake dx.isLt]
    exact hx

example : ∃ g : Fin 16, ∃ d : Fin 9, 8 * (g : ℕ) + d = (128 : Fin 129) := exists_split (by norm_num) 128

example : ∃ j k, pixel 16 j k = (128, 5) := exists_pixel (by norm_num) (128, 5)

/-- Pixel `k` of tile `j` is fresh when no earlier tile contains its place. -/
def Fresh (n : ℕ) (j : Fin (n * n)) (k : Fin 81) : Prop :=
  ∀ j' < j, ∀ k', pixel n j' k' ≠ pixel n j k

/-- `model_en.md` §8 and `fresh_predictions` in `two_pass_draw.cpp`: every pixel of the padded
image is fresh at exactly one tile and place, the first tile in snake order that contains it. -/
theorem existsUnique_fresh {n : ℕ} (hn : 0 < n) (q : Fin (8 * n + 1) × Fin (8 * n + 1)) :
    ∃! jk : Fin (n * n) × Fin 81, pixel n jk.1 jk.2 = q ∧ Fresh n jk.1 jk.2 := by
  classical
  let P : ℕ → Prop := fun i => ∃ h : i < n * n, ∃ k, pixel n ⟨i, h⟩ k = q
  have hP : ∃ i, P i := by
    obtain ⟨j, k, h⟩ := exists_pixel hn q
    exact ⟨j, j.isLt, k, h⟩
  obtain ⟨hlt, k₀, hk₀⟩ := Nat.find_spec hP
  let j₀ : Fin (n * n) := ⟨Nat.find hP, hlt⟩
  have least : ∀ (j : Fin (n * n)) k, pixel n j k = q → j₀ ≤ j :=
    fun j k h => Fin.le_def.2 (Nat.find_min' hP ⟨j.isLt, k, h⟩)
  refine ⟨(j₀, k₀), ⟨hk₀, fun j' hj' k' h => ?_⟩, ?_⟩
  · exact absurd (least j' k' (h.trans hk₀)) (not_le.2 hj')
  · rintro ⟨j, k⟩ ⟨h, fresh⟩
    have hj : j = j₀ := by
      rcases lt_or_eq_of_le (least j k h) with hlt' | heq
      · exact absurd (hk₀.trans h.symm) (fresh j₀ hlt' k₀)
      · exact heq.symm
    subst hj
    exact Prod.ext rfl (pixel_injective n j₀ (h.trans hk₀.symm))

/-- The fresh predictions are as many as the pixels of the padded image. -/
theorem card_fresh {n : ℕ} (hn : 0 < n) :
    Nat.card {jk : Fin (n * n) × Fin 81 // Fresh n jk.1 jk.2} = (8 * n + 1) * (8 * n + 1) := by
  let f : {jk : Fin (n * n) × Fin 81 // Fresh n jk.1 jk.2} → Fin (8 * n + 1) × Fin (8 * n + 1) :=
    fun jk => pixel n jk.1.1 jk.1.2
  have hf : Function.Bijective f := by
    refine ⟨fun a b h => Subtype.ext ?_, fun q => ?_⟩
    · exact (existsUnique_fresh hn (f a)).unique ⟨rfl, a.2⟩ ⟨h.symm, b.2⟩
    · obtain ⟨jk, ⟨h, fresh⟩, -⟩ := existsUnique_fresh hn q
      exact ⟨⟨jk, fresh⟩, h⟩
  rw [Nat.card_congr (Equiv.ofBijective f hf), Nat.card_prod, Nat.card_eq_fintype_card,
    Fintype.card_fin]

/-- A digit makes 256 · 81 = 20,736 pixel predictions, 129² = 16,641 of them fresh. -/
example : Nat.card {jk : Fin (16 * 16) × Fin 81 // Fresh 16 jk.1 jk.2} = 129 * 129 ∧
    16 * 16 * 81 = 129 * 129 + 4095 :=
  ⟨card_fresh (by norm_num), by norm_num⟩

example : ∃! jk : Fin (16 * 16) × Fin 81, pixel 16 jk.1 jk.2 = (0, 0) ∧ Fresh 16 jk.1 jk.2 :=
  existsUnique_fresh (by norm_num) (0, 0)

end Transformer.CapriCenti.TwoPass
