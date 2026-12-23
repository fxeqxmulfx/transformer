module

public import Transformer.CapriMilli.V3.SpreadCells
public import Transformer.CapriMilli.V3.SpreadVisit

/-!
# The spread after the later blocks, and right answers from a small spread early on

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`, `pass` and `hidden`: the
blocks `0, …, L - 1` run in order, `R` times over. The theorems are not in the source.

Cut the visits of the blocks in two parts, the earlier and the later ones (`visitOrder`,
`hidden_eq_streamAfter`). Let the row at the position of `c` depend on `(a, b)` only through `a / b`
up to a distance `δ` after the earlier visits. If the streams of two triples of a cell stay in
regions along the later visits (`StaysInRegions`), their rows at the readout are at most

`(product of the later growths) · (δ + sum of the later rereads)`

apart (`rowDistance_later_le`). So a seen triple with margins above this times the gaps of the table
passes its right answer on (`answersRight_of_early_spread`), and seen triples like this in all cells
of a set give right answers on the whole set (`answersRight_of_early_spreads`).

The part `sum of the later rereads` cannot be dropped: the later blocks see the rows of `a` and `b`
again (`SpreadReread.lean`). It is small when their attention at the position of `c` gives `a` and
`b` little weight. All numbers here can be computed from given weights by passes over the triples.
The example is met by hand-written weights on the triples with `a = 0`; whether a trained checkpoint
has a useful bound here is not known: with floors `0` every growth has the factor `1 / √ε`.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Capri (Layer Row Token)
open Grokking.FlatSpectrum.DivisionSum (Question answer)
open scoped NNReal

variable {shape : Shape} {length : ℕ}

/-- The blocks in the order of their visits: `0, …, L - 1`, `R` times over. -/
def visitOrder (shape : Shape) : List (Layer shape.toShape) :=
  (List.replicate (shape.passes : ℕ) (List.finRange (shape.layers : ℕ))).flatten

/-- The stream of a window after the visits of some blocks. -/
noncomputable def streamAfter (activationBound : ℝ) (weights : Weights shape)
    (blocks : List (Layer shape.toShape)) (rows : Fin length → Row shape.toShape ℝ) :
    Fin length → Row shape.toShape ℝ :=
  blocks.foldl (fun current block => visit activationBound weights block current) rows

/-- The network runs through `visitOrder`. -/
theorem hidden_eq_streamAfter (activationBound : ℝ) (weights : Weights shape)
    (tokens : Fin length → Token shape.toShape) : hidden activationBound weights tokens =
      streamAfter activationBound weights (visitOrder shape) fun position =>
        tableRow weights (tokens position) := by
  have loops : ∀ (passes : ℕ) (rows : Fin length → Row shape.toShape ℝ),
      (pass activationBound weights)^[passes] rows = streamAfter activationBound weights
        (List.replicate passes (List.finRange (shape.layers : ℕ))).flatten rows := by
    intro passes
    induction passes with
    | zero => exact fun rows => rfl
    | succ passes step =>
      intro rows
      rw [Function.iterate_succ_apply, step, List.replicate_succ, List.flatten_cons, streamAfter,
        streamAfter, List.foldl_append]
      rfl
  exact loops _ _

/-- Along a list of visits a stream is in the region of each block that it comes to. -/
def StaysInRegions (activationBound : ℝ) (weights : Weights shape)
    (region : Layer shape.toShape → Region) (position : Fin length) :
    List (Layer shape.toShape) → (Fin length → Row shape.toShape ℝ) → Prop
  | [], _ => True
  | block :: later, rows =>
    InRegion activationBound weights block (region block) rows position ∧
      StaysInRegions activationBound weights region position later
        (visit activationBound weights block rows)

variable {activationBound : ℝ} {weights : Weights shape} {region : Layer shape.toShape → Region}

/-- The product of the growths of some blocks. -/
noncomputable def totalGrowth (weights : Weights shape) (region : Layer shape.toShape → Region)
    (blocks : List (Layer shape.toShape)) : ℝ :=
  (blocks.map fun block => growth weights (region block) block).prod

/-- The sum of the rereads of some blocks. -/
noncomputable def totalReread (weights : Weights shape) (region : Layer shape.toShape → Region)
    (position : ℕ) (blocks : List (Layer shape.toShape)) : ℝ :=
  (blocks.map fun block => reread weights (region block) position block).sum

theorem totalGrowth_cons (block : Layer shape.toShape) (later : List (Layer shape.toShape)) :
    totalGrowth weights region (block :: later) =
      growth weights (region block) block * totalGrowth weights region later := by
  rw [totalGrowth, List.map_cons, List.prod_cons, totalGrowth]

theorem totalReread_cons (position : ℕ) (block : Layer shape.toShape)
    (later : List (Layer shape.toShape)) : totalReread weights region position (block :: later) =
      reread weights (region block) position block + totalReread weights region position later := by
  rw [totalReread, List.map_cons, List.sum_cons, totalReread]

/-- **The later blocks multiply the spread by at most the product of their growths**, after adding
what their attention reads again from the earlier positions. -/
theorem rowDistance_later_le (bound_pos : 0 < activationBound) {position : Fin length}
    (later : List (Layer shape.toShape)) {first second : Fin length → Row shape.toShape ℝ}
    (first_stays : StaysInRegions activationBound weights region position later first)
    (second_stays : StaysInRegions activationBound weights region position later second) :
    rowDistance (streamAfter activationBound weights later first position)
        (streamAfter activationBound weights later second position) ≤
      totalGrowth weights region later *
        (rowDistance (first position) (second position) +
          totalReread weights region position later) := by
  induction later generalizing first second with
  | nil => simp [streamAfter, totalGrowth, totalReread]
  | cons block later step =>
    have here := rowDistance_visit_le bound_pos first_stays.1 second_stays.1
    have onward := step first_stays.2 second_stays.2
    have large := one_le_growth weights (region block) block
    have rest_nonneg : 0 ≤ totalReread weights region position later :=
      List.sum_nonneg fun value member => by
        obtain ⟨other, _, rfl⟩ := List.mem_map.1 member
        exact reread_nonneg weights (region other) position other
    have product_nonneg : 0 ≤ totalGrowth weights region later :=
      List.prod_nonneg fun value member => by
        obtain ⟨other, _, rfl⟩ := List.mem_map.1 member
        exact zero_le_one.trans (one_le_growth weights (region other) other)
    rw [totalGrowth_cons, totalReread_cons, mul_comm (growth _ _ _), mul_assoc]
    refine onward.trans (mul_le_mul_of_nonneg_left ?_ product_nonneg)
    linarith [mul_le_mul_of_nonneg_right large rest_nonneg]

end Transformer.CapriMilli.V3
