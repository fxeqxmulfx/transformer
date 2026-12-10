module

public import Transformer.CapriCenti.TwoPass.Tiles

/-!
# Capri-Centi v2: the canvas and its one continuous snake of tiles

Source: the capri_centi notes, `model_v2.md` §1, `canvas`, `tiles` and `snake` of its
`read.py`. An image of `H × W` bytes is padded with the background 255 to a canvas of
`n_y × n_x` tiles, `(8 n_y + 1) × (8 n_x + 1)` pixels: `n_y` and `n_x` are the least odd numbers
at least `⌈(H − 1)/8⌉` and `⌈(W − 1)/8⌉`. Half of the spare rows and columns, rounded down, go
above and left. The tiles are `9 × 9` with stride 8, read in one snake: strips of tiles run
left to right and right to left in turn; a tile of even column `g_x` reads its rows top down,
of odd `g_x` bottom up, and its row `dy` runs as row `g_y + dy` of a snake. `place_last` shows
that a tile starts at the last pixel of the previous one, which needs `n_x` odd; `place_corners`
that the snake runs from the top left corner of the canvas to the bottom right one, which also
needs `n_y` odd. In each of the four traversals pixel 40 of a tile is its center
(`offset_center`), which lies in no other tile (`place_center_unique`), whereas the last pixel of
a tile is a corner of the tile grid where a diagonal neighbour can also end.
-/

@[expose] public section

namespace Transformer.CapriCenti.V2

open TwoPass (snake snake_lt snake_snake)

/-- §1: `n_y` strips of tiles for `n = H` image rows, `n_x` tiles in a strip for `n = W`
columns: `2·(⌈(n − 1)/8⌉ // 2) + 1` in `read.py`. -/
def tileCount (n : ℕ) : ℕ := 2 * ((n - 1 + 7) / 8 / 2) + 1

/-- `n_y` and `n_x` are the least odd numbers at least `⌈(H − 1)/8⌉` and `⌈(W − 1)/8⌉`: with `n_x`
even the snake breaks at the turns, with `n_y` even it ends at the bottom left corner. -/
theorem tileCount_least (n : ℕ) : tileCount n % 2 = 1 ∧ (n - 1 + 7) / 8 ≤ tileCount n ∧
    ∀ m, m % 2 = 1 → (n - 1 + 7) / 8 ≤ m → tileCount n ≤ m := by
  unfold tileCount
  exact ⟨by omega, by omega, fun m _ _ => by omega⟩

/-- The padding above for `n = H`, on the left for `n = W`: half of the spare rows or columns,
rounded down; the rest goes below or right. -/
def pad (n : ℕ) : ℕ := (8 * tileCount n + 1 - n) / 2

/-- The image fits on its canvas after its padding above and on the left. -/
theorem image_fits (n : ℕ) : pad n + n ≤ 8 * tileCount n + 1 := by
  unfold pad tileCount
  omega

/-- §1, `canvas`: canvas pixel `(y, x)` is the image's byte, shifted by `(a_y, a_x)`, or 255. -/
def canvas {H W : ℕ} (img : Fin H → Fin W → Fin 256) (y x : ℕ) : Fin 256 :=
  if h : pad H ≤ y ∧ y < pad H + H ∧ pad W ≤ x ∧ x < pad W + W then
    img ⟨y - pad H, by omega⟩ ⟨x - pad W, by omega⟩
  else 255

/-- `unread` cuts the image back out of the canvas. -/
theorem canvas_image {H W : ℕ} (img : Fin H → Fin W → Fin 256) (y : Fin H) (x : Fin W) :
    canvas img (pad H + y) (pad W + x) = img y x := by
  simp [canvas]

/-- SD19, 128 × 128: 17 strips of 17 tiles, a canvas of 137 × 137 pixels with the image 4 rows
from the top and 4 columns from the left, 2,385 of them padding. -/
theorem canvas_digit : tileCount 128 = 17 ∧ pad 128 = 4 ∧
    (8 * 17 + 1) * (8 * 17 + 1) = 18769 ∧ 18769 - 128 * 128 = 2385 := by
  decide

/-- §1, `tiles`: tile `j` of the snake as its strip `g_y` and its column `g_x`. -/
def cell (nx j : ℕ) : ℕ × ℕ := (j / nx, snake (j / nx) nx (j % nx))

/-- §1, `tiles`: pixel `k` of the tile at `g = (g_y, g_x)` as its row `dy` and column `dx` in the
tile: rows run as `snake(g_x, 9)`, row `dy` as `snake(g_y + dy, 9)`. -/
def offset (g : ℕ × ℕ) (k : ℕ) : ℕ × ℕ :=
  (snake g.2 9 (k / 9), snake (g.1 + snake g.2 9 (k / 9)) 9 (k % 9))

/-- Pixel `k` of tile `j` as its canvas row and column `(8 g_y + dy, 8 g_x + dx)`. -/
def place (nx j k : ℕ) : ℕ × ℕ :=
  (8 * (cell nx j).1 + (offset (cell nx j) k).1, 8 * (cell nx j).2 + (offset (cell nx j) k).2)

theorem cell_add {nx r : ℕ} (hr : r < nx) (gy : ℕ) : cell nx (r + gy * nx) = (gy, snake gy nx r) := by
  have hx : 0 < nx := by omega
  simp only [cell, Nat.add_mul_div_right r gy hx, Nat.div_eq_of_lt hr, Nat.zero_add,
    Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hr]

example : cell 17 (3 + 1 * 17) = (1, 13) := cell_add (by norm_num) 1

/-- With `n_x > 0` different tiles lie in different strips or columns. -/
theorem cell_injective {nx : ℕ} (hx : 0 < nx) : Function.Injective (cell nx) := by
  intro j j' h
  simp only [cell, Prod.mk.injEq] at h
  obtain ⟨h1, h2⟩ := h
  rw [h1] at h2
  have h3 := congrArg (snake (j' / nx) nx) h2
  rw [snake_snake (Nat.mod_lt _ hx), snake_snake (Nat.mod_lt _ hx)] at h3
  rw [← Nat.div_add_mod j nx, ← Nat.div_add_mod j' nx, h1, h3]

example {j : ℕ} (h : cell 17 j = cell 17 20) : j = 20 := cell_injective (by norm_num) h

/-- The first pixel of a tile: its first row and first column in reading order. -/
theorem offset_first (g : ℕ × ℕ) :
    offset g 0 = (if g.2 % 2 = 0 then 0 else 8, if g.1 % 2 = 0 then 0 else 8) := by
  unfold offset snake
  split_ifs <;> simp only [Prod.mk.injEq, true_and] <;> omega

/-- The last pixel of a tile: its last row and last column in reading order. -/
theorem offset_last (g : ℕ × ℕ) :
    offset g 80 = (if g.2 % 2 = 0 then 8 else 0, if g.1 % 2 = 0 then 8 else 0) := by
  unfold offset snake
  split_ifs <;> simp only [Prod.mk.injEq, true_and] <;> omega

/-- §1: the center of a tile, pixel `(81 − 1)/2 = 40`: in each of the four traversals the middle
row and in it the middle column. -/
theorem offset_center (g : ℕ × ℕ) : offset g 40 = (4, 4) := by
  unfold offset snake
  split_ifs <;> rfl

/-- §1: with `n_x` odd, tile `j + 1` starts at the last pixel of tile `j`: each step of the snake
goes to a neighbouring pixel, and the row of tile `j` predicts its own last pixel as the first
pixel of tile `j + 1` (`target`). -/
theorem place_last {nx : ℕ} (hodd : nx % 2 = 1) (j : ℕ) : place nx j 80 = place nx (j + 1) 0 := by
  have hx : 0 < nx := by omega
  obtain ⟨r, gy, hr, rfl⟩ : ∃ r gy, r < nx ∧ j = r + gy * nx :=
    ⟨j % nx, j / nx, Nat.mod_lt _ hx, (Nat.mod_add_div' j nx).symm⟩
  rcases Nat.lt_or_ge (r + 1) nx with h | h
  · rw [show r + gy * nx + 1 = (r + 1) + gy * nx by omega]
    simp only [place, cell_add hr, cell_add h, offset_first, offset_last, snake]
    split_ifs <;> simp only [Prod.mk.injEq, true_and] <;> omega
  · rw [show r + gy * nx + 1 = 0 + (gy + 1) * nx by rw [Nat.add_mul]; omega]
    simp only [place, cell_add hr, cell_add hx, offset_first, offset_last, snake]
    split_ifs <;> simp only [Prod.mk.injEq] <;> omega

/-- In SD19's 17-column strips, tile 16 ends where tile 17 starts, at the turn of the snake. -/
example : place 17 16 80 = place 17 17 0 := place_last (by norm_num) 16

/-- §1: with `n_y` and `n_x` odd the snake starts at the top left corner of the canvas and ends
at the bottom right one, `(8 n_y, 8 n_x)`: the cursor enters and leaves the canvas diagonally. -/
theorem place_corners {ny nx : ℕ} (hy : ny % 2 = 1) (hx : nx % 2 = 1) :
    place nx 0 0 = (0, 0) ∧ place nx (ny * nx - 1) 80 = (8 * ny, 8 * nx) := by
  have hx0 : 0 < nx := by omega
  obtain ⟨m, rfl⟩ : ∃ m, ny = m + 1 := ⟨ny - 1, by omega⟩
  have hj : (m + 1) * nx - 1 = (nx - 1) + m * nx := by rw [Nat.add_one_mul]; omega
  refine ⟨?_, ?_⟩
  · simp [place, cell, offset, snake]
  · rw [hj]
    simp only [place, cell_add (show nx - 1 < nx by omega), offset_last, snake]
    split_ifs <;> simp only [Prod.mk.injEq] <;> omega

/-- SD19: the last tile, 288, ends at the bottom right corner of the 137 × 137 canvas. -/
example : place 17 288 80 = (136, 136) := (place_corners (ny := 17) (by norm_num) (by norm_num)).2

/-- Within one tile, different pixels lie at different places. -/
theorem offset_inj (g : ℕ × ℕ) {k k' : ℕ} (hk : k < 81) (hk' : k' < 81) (h : offset g k = offset g k') :
    k = k' := by
  simp only [offset, Prod.mk.injEq] at h
  obtain ⟨h1, h2⟩ := h
  have hy : k / 9 = k' / 9 := by
    rw [← snake_snake (r := g.2) (m := 9) (i := k / 9) (by omega), h1, snake_snake (by omega)]
  rw [h1] at h2
  have hx : k % 9 = k' % 9 := by
    rw [← snake_snake (r := g.1 + snake g.2 9 (k' / 9)) (m := 9) (i := k % 9) (by omega), h2,
      snake_snake (by omega)]
  omega

example (k : ℕ) (hk : k < 81) (h : offset (1, 2) k = offset (1, 2) 40) : k = 40 :=
  offset_inj _ hk (by norm_num) h

/-- §1: the center of tile `j` is the canvas pixel `(8 g_y + 4, 8 g_x + 4)`. -/
theorem place_center (nx j : ℕ) : place nx j 40 = (8 * (cell nx j).1 + 4, 8 * (cell nx j).2 + 4) := by
  simp only [place, offset_center]

/-- §1: the center of tile `j` lies in no other tile, since tiles share only pixels on their
edges, and it is pixel 40 of tile `j` only; so the centers of different tiles differ. -/
theorem place_center_unique {nx : ℕ} (hx : 0 < nx) {j j' k : ℕ} (hk : k < 81)
    (h : place nx j' k = place nx j 40) : j' = j ∧ k = 40 := by
  have h1 : (offset (cell nx j') k).1 < 9 := snake_lt (by omega)
  have h2 : (offset (cell nx j') k).2 < 9 := snake_lt (by omega)
  simp only [place, offset_center, Prod.mk.injEq] at h
  obtain rfl : j' = j := cell_injective hx (Prod.ext (by omega) (by omega))
  exact ⟨rfl, offset_inj (cell nx j') hk (by norm_num)
    (by rw [offset_center]; exact Prod.ext (by omega) (by omega))⟩

example {j k : ℕ} (hk : k < 81) (h : place 17 j k = place 17 20 40) : j = 20 ∧ k = 40 :=
  place_center_unique (by norm_num) hk h

/-- A pixel of tile `j < n_y n_x` lies on the `(8 n_y + 1) × (8 n_x + 1)` canvas. -/
theorem place_lt {ny nx j k : ℕ} (hj : j < ny * nx) (hk : k < 81) :
    (place nx j k).1 < 8 * ny + 1 ∧ (place nx j k).2 < 8 * nx + 1 := by
  have hx : 0 < nx := Nat.pos_of_ne_zero (by rintro rfl; simp at hj)
  have hy : j / nx < ny := (Nat.div_lt_iff_lt_mul hx).2 hj
  have h1 := snake_lt (r := (cell nx j).2) (m := 9) (i := k / 9) (by omega)
  have h2 := snake_lt (r := (cell nx j).1 + snake (cell nx j).2 9 (k / 9)) (m := 9) (i := k % 9) (by omega)
  have h3 := snake_lt (r := j / nx) (Nat.mod_lt j hx)
  simp only [place, offset] at h1 h2 ⊢
  simp only [cell] at h1 h2 h3 ⊢
  omega

example : (place 17 288 80).1 < 137 ∧ (place 17 288 80).2 < 137 := place_lt (ny := 17) (by norm_num) (by norm_num)

end Transformer.CapriCenti.V2
