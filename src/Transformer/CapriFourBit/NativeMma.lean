module

public import Mathlib.Algebra.BigOperators.Group.Finset.Basic
public import Mathlib.Data.Fintype.Prod
public import Mathlib.Logic.Equiv.Fin.Basic
public import Mathlib.Tactic

/-!
# Tight native MMA count for the direct Capri NVFP4 contraction

NVIDIA PTX ISA, “Matrix multiply-accumulate operation using mma instruction”,
`kind::mxf4nvf4`, `scale_vec::4X.m16n8k64`. The SM120a kernel in
`experiments/rotate90_analytic/src/engine/quartet/native_mma.ptx` assigns
one warp to each aligned output tile and loops over contiguous 64-wide
contraction tiles. PTX defines the instruction semantics. This proof models
its tile support and counts dynamic warp-level MMA instructions.

The lower bound already holds on inputs with one active coordinate per
row, column and contraction tile. Their entries can be 0 or 1, exactly
representable at unit scales. Other entries are zero. An instruction touching
a different output tile contributes nothing to this output. The upper bound
uses arbitrary natural anchor entries and exact sums, which specify the tile
schedule independently of floating-point accumulation error. Register moves,
loads, scale selection and conversion have separate costs.
-/

@[expose] public section
namespace Transformer.CapriFourBit.NativeMma

/-- An aligned row tile, column tile, and contracting panel. -/
abbrev Tile (r c k : ℕ) := (Fin r × Fin c) × Fin k

/-- Contribution to the representative entry in output tile (i,j). The two
matrices specify values at the first physical coordinate of each tile. -/
def contribution {r c k : ℕ} (a : Fin r → Fin k → ℕ) (b : Fin k → Fin c → ℕ)
    (i : Fin r) (j : Fin c) (t : Tile r c k) : ℕ :=
  if t.1 = (i,j) then a i t.2 * b t.2 j else 0

/-- A direct program issues one aligned native multiply at each program
index and accumulates its result into the tile it names. -/
def execute {r c k count : ℕ} (issue : Fin count → Tile r c k)
    (a : Fin r → Fin k → ℕ) (b : Fin k → Fin c → ℕ) (i : Fin r) (j : Fin c) : ℕ :=
  ∑ s, contribution a b i j (issue s)

/-- Two quotient/remainder decompositions in the kernel: output warp number
splits into row/column, and its inner loop covers the contraction panels. -/
def nativeOrder (r c k : ℕ) : Fin ((r*c)*k) ≃ Tile r c k :=
  finProdFinEquiv.symm.trans (finProdFinEquiv.symm.prodCongr (Equiv.refl _))

/-- Coverage lower bound from numerical correctness on one-hot panel inputs.
If the program misses (i,j,p), a unit in panel p leaves a zero at (i,j)
where the reference product is one. A repeated instruction cannot repair it. -/
theorem issue_lower_bound {r c k count : ℕ} (issue : Fin count → Tile r c k)
    (correct : ∀ (p : Fin k) (i : Fin r) (j : Fin c),
      execute issue (fun _ q => if q = p then 1 else 0) (fun _ _ => 1) i j = 1) :
    r*c*k ≤ count := by
  have onto : Function.Surjective issue := by
    rintro ⟨⟨i,j⟩,p⟩
    by_contra! missing
    have zero (s : Fin count) :
        contribution (fun _ q => if q = p then 1 else 0) (fun _ _ => 1) i j (issue s) = 0 := by
      by_cases hit : (issue s).1 = (i,j)
      · have miss : (issue s).2 ≠ p := fun hp => missing s (Prod.ext hit hp)
        simp [contribution, hit, miss]
      · simp [contribution, hit]
    have wrong := correct p i j
    simp [execute, zero] at wrong
  simpa [Tile] using Fintype.card_le_of_surjective issue onto

/-- The native enumeration attains the lower bound. Summing the scheduled
products is the usual dot product for every output tile. -/
theorem native_attains (r c k : ℕ) (a : Fin r → Fin k → ℕ) (b : Fin k → Fin c → ℕ)
    (i : Fin r) (j : Fin c) :
    execute (nativeOrder r c k) a b i j = ∑ p, a i p * b p j := by
  unfold execute
  rw [(nativeOrder r c k).sum_comp]
  simp [Tile, Fintype.sum_prod_type, contribution]

/-- At any scalar output offset of the native tile, the schedule sums all
64 scalar products in each K-panel exactly once. This holds for arbitrary
entries over any semiring, after extending partial tiles by zeros. -/
theorem native_dense_entry {α : Type*} [Semiring α] (r c k : ℕ)
    (a : Fin r → Fin 16 → Fin k → Fin 64 → α)
    (b : Fin k → Fin 64 → Fin c → Fin 8 → α)
    (i : Fin r) (u : Fin 16) (j : Fin c) (v : Fin 8) :
    (∑ s : Fin (r*c*k), let t := nativeOrder r c k s
      if t.1 = (i,j) then ∑ h, a i u t.2 h * b t.2 h j v else 0) =
      ∑ p, ∑ h, a i u p h * b p h j v := by
  let term (t : Tile r c k) := if t.1 = (i,j) then ∑ h, a i u t.2 h * b t.2 h j v else 0
  change (∑ s, term (nativeOrder r c k s)) = _
  rw [(nativeOrder r c k).sum_comp]
  simp [term, Tile, Fintype.sum_prod_type]

/-- The launch flattens output tiles in row-major order, with the K loop
as the least significant index. This identifies the attaining schedule with
the division, remainder, and loop order in the SM120a PTX. -/
theorem native_index (r c k : ℕ) (s : Fin (r*c*k)) :
    let t := nativeOrder r c k s
    (t.1.1.val, t.1.2.val, t.2.val) = (s.val / k / c, s.val / k % c, s.val % k) := by
  rfl

/-- Number of native warp-level instructions in one direct product of scalar
shape M-by-N-by-K. The last tile in each dimension may be partial. -/
def mmaCount (m n k : ℕ) : ℕ := ((m+15)/16) * ((n+7)/8) * ((k+63)/64)

/-- For arbitrary scalar dimensions, the direct program above is minimal
among aligned MMA-only schedules correct on the unit-panel witnesses. -/
theorem scalar_shape_lower_bound (m n k count : ℕ)
    (issue : Fin count → Tile ((m+15)/16) ((n+7)/8) ((k+63)/64))
    (correct : ∀ p i j,
      execute issue (fun _ q => if q = p then 1 else 0) (fun _ _ => 1) i j = 1) :
    mmaCount m n k ≤ count := issue_lower_bound issue correct

/-- Every counted partial tile has a real first coordinate in the input,
so the one-hot witnesses can be supported before zero padding in all axes. -/
theorem anchors_in_bounds (m n k : ℕ) (t : Tile ((m+15)/16) ((n+7)/8) ((k+63)/64)) :
    t.1.1.val * 16 < m ∧ t.1.2.val * 8 < n ∧ t.2.val * 64 < k := by
  have := t.1.1.isLt
  have := t.1.2.isLt
  have := t.2.isLt
  omega

example (r c k : ℕ) (p : Fin k) (i : Fin r) (j : Fin c) :
    execute (nativeOrder r c k) (fun _ q => if q = p then 1 else 0) (fun _ _ => 1) i j = 1 := by
  rw [native_attains]
  simp

example : mmaCount 512 64 32 = 256 ∧ mmaCount 32 64 512 = 128 ∧
    mmaCount 512 97 32 = 416 := by decide

/-- The backward packer has 128 scalars (64 distinct output bytes) per
panel. A warp-level E2M1x2 conversion has at most one result byte in each
of 32 lanes. Idle lanes and duplicate destinations are allowed. Any schedule
which materializes every byte through this conversion needs two issues per panel. -/
theorem pack_lower_bound (panels issues : ℕ)
    (dest : Fin issues × Fin 32 → Option (Fin (panels*64)))
    (writes : ∀ b, ∃ lane, dest lane = some b) : panels*2 ≤ issues := by
  classical
  choose slot hslot using writes
  have injective : Function.Injective slot := by
    intro a b h
    have eq := congrArg dest h
    simpa only [hslot, Option.some.injEq] using eq
  have h := Fintype.card_le_of_injective slot injective
  simp only [Fintype.card_fin, Fintype.card_prod] at h
  omega

/-- The native converter assigns adjacent E2M1 scalars to the same lane.
For each 128-scalar panel it uses two full warps, with each lane writing
a different byte. This bijection attains `pack_lower_bound`. -/
def packedByteOrder (panels : ℕ) : Fin (panels*2) × Fin 32 ≃ Fin (panels*64) :=
  finProdFinEquiv.trans (finCongr (by omega))

/-- Global byte index used in the pairwise PTX encoder. Each warp has 32
lanes. Each CTA contains two warps and owns a contiguous 64-byte panel. -/
theorem packed_byte_index (panels : ℕ) (w : Fin (panels*2)) (lane : Fin 32) :
    (packedByteOrder panels (w,lane)).val = w.val * 32 + lane.val := by
  change lane.val + 32 * w.val = _
  omega

example (panels : ℕ) (b : Fin (panels*64)) :
    ∃ lane, (some (packedByteOrder panels lane) : Option _) = some b := by
  obtain ⟨lane, h⟩ := (packedByteOrder panels).surjective b
  exact ⟨lane, congrArg some h⟩

end Transformer.CapriFourBit.NativeMma
