module

public import Mathlib.Analysis.Complex.Norm
public import Mathlib.Combinatorics.SimpleGraph.Connectivity.Connected
public import Transformer.Grokking.FlatSpectrum.PatternGraph

/-!
# Walks in the graph of a pattern

Source: `review/flat_spectrum.md`, *Exact recovery of a rank-one kernel*, Setting (the bipartite
graph of a pattern), for the task `a / b + c` of `experiments/capri_milli_v3/README.md`.

A path of the bipartite graph of a pattern alternates between rows and columns and meets each
column once, so it has at most `2 N` edges, `N` the number of columns, however many rows there
are (`length_le_two_mul_card_of_isPath`). Along a walk with `L` edges a potential `p` changes by
at most `|p_u − p_v|² ≤ L ∑ |p_x − p_y|²`, summed over the edges `{x, y}` of the walk
(`norm_sq_sub_le_length_mul_sum`), by Cauchy–Schwarz.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum

open SimpleGraph

variable {m n vertex : Type*}

/-- The squared change of a potential across an edge. -/
noncomputable def edgeChange (potential : vertex → ℂ) : Sym2 vertex → ℝ :=
  Sym2.lift ⟨fun first second => ‖potential first - potential second‖ ^ 2,
    fun _ _ => congrArg (· ^ 2) (norm_sub_rev _ _)⟩

@[simp] lemma edgeChange_mk (potential : vertex → ℂ) (first second : vertex) :
    edgeChange potential s(first, second) = ‖potential first - potential second‖ ^ 2 := rfl

lemma edgeChange_nonneg (potential : vertex → ℂ) (edge : Sym2 vertex) :
    0 ≤ edgeChange potential edge := by
  induction edge using Sym2.ind with
  | mk first second => exact sq_nonneg _

/-- `(α + β)² ≤ (L + 1) (α² + B)` when `β² ≤ L B`: one step of Cauchy–Schwarz along a walk. -/
lemma add_sq_le_succ_mul {head tail total : ℝ} (length : ℕ) (total_nonneg : 0 ≤ total)
    (bound : tail ^ 2 ≤ length * total) :
    (head + tail) ^ 2 ≤ (length + 1) * (head ^ 2 + total) := by
  rcases Nat.eq_zero_or_pos length with zero | positive
  · subst zero
    rw [Nat.cast_zero, zero_mul] at bound
    have : tail = 0 := pow_eq_zero_iff two_ne_zero |>.mp (le_antisymm bound (sq_nonneg _))
    rw [this]
    simpa using total_nonneg
  · have length_pos : (0 : ℝ) < length := by exact_mod_cast positive
    have square := sq_nonneg (length * head - tail)
    refine le_of_mul_le_mul_left ?_ length_pos
    nlinarith

example := add_sq_le_succ_mul (head := 1) (tail := 1) (total := 1) 1 zero_le_one (by norm_num)

/-- **Cauchy–Schwarz along a walk**: `|p_u − p_v|²` is at most the number of edges times the sum
of the squared changes across them. -/
lemma norm_sq_sub_le_length_mul_sum {graph : SimpleGraph vertex} (potential : vertex → ℂ)
    {start finish : vertex} (walk : graph.Walk start finish) :
    ‖potential start - potential finish‖ ^ 2 ≤
      walk.length * (walk.edges.map (edgeChange potential)).sum := by
  induction walk with
  | nil => simp
  | @cons first second last adjacent rest inductive_bound =>
    have total_nonneg : 0 ≤ (rest.edges.map (edgeChange potential)).sum :=
      List.sum_nonneg fun value member => by
        obtain ⟨edge, _, rfl⟩ := List.mem_map.mp member
        exact edgeChange_nonneg _ _
    rw [Walk.length_cons, Walk.edges_cons, List.map_cons, List.sum_cons, edgeChange_mk,
      Nat.cast_add, Nat.cast_one]
    refine le_trans ?_ (add_sq_le_succ_mul rest.length total_nonneg inductive_bound)
    refine pow_le_pow_left₀ (norm_nonneg _) ?_ 2
    exact norm_sub_le_norm_sub_add_norm_sub _ _ _

/-- The columns that a walk visits, with repetition. -/
def visitedColumns {graph : SimpleGraph (m ⊕ n)} {start finish : m ⊕ n}
    (walk : graph.Walk start finish) : List n :=
  walk.support.filterMap Sum.getRight?

/-- A walk alternates between rows and columns: it has at most two edges for each column it
visits, and one less when it starts in a column. -/
lemma length_le_two_mul_visitedColumns {Ω : Set (m × n)} {start finish : m ⊕ n}
    (walk : (patternGraph Ω).Walk start finish) :
    walk.length + (if start.isRight then 1 else 0) ≤ 2 * (visitedColumns walk).length := by
  induction walk with
  | @nil vertex => rcases vertex with row | column <;> simp [visitedColumns]
  | @cons first second last adjacent rest inductive_bound =>
    rcases first with row | column <;> rcases second with otherRow | otherColumn
    · exact absurd adjacent not_patternGraph_adj_inl_inl
    · simp only [visitedColumns, Walk.length_cons, Walk.support_cons, Sum.isRight_inl,
        Sum.isRight_inr, ↓reduceIte, Bool.false_eq_true, List.filterMap_cons,
        Sum.getRight?_inl] at inductive_bound ⊢
      omega
    · simp only [visitedColumns, Walk.length_cons, Walk.support_cons, Sum.isRight_inl,
        Sum.isRight_inr, ↓reduceIte, Bool.false_eq_true, List.filterMap_cons,
        Sum.getRight?_inr, List.length_cons] at inductive_bound ⊢
      omega
    · exact absurd adjacent not_patternGraph_adj_inr_inr

/-- **A path has at most `2 N` edges**, `N` the number of columns. -/
lemma length_le_two_mul_card_of_isPath [Fintype n] {Ω : Set (m × n)} {start finish : m ⊕ n}
    {walk : (patternGraph Ω).Walk start finish} (path : walk.IsPath) :
    walk.length ≤ 2 * Fintype.card n := by
  have distinct : (visitedColumns walk).Nodup :=
    List.Nodup.filterMap (fun first second column first_mem second_mem => by
      rw [Option.mem_def, Sum.getRight?_eq_some_iff] at first_mem second_mem
      rw [first_mem, second_mem]) path.support_nodup
  have := length_le_two_mul_visitedColumns walk
  have := distinct.length_le_card
  omega

example := length_le_two_mul_card_of_isPath (Ω := (Set.univ : Set (Fin 3 × Fin 1)))
  (walk := .nil (u := .inl 0)) .nil

end Transformer.Grokking.FlatSpectrum.DivisionSum
