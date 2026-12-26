module

public import Transformer.TwoBases.SelfFound.SizeUnits

/-!
# The price of a table of pairs and of a clock: definitions

Source: `experiments/capri_milli_convergence/task.md`, hypothesis E: "The clock wins because it is
cheaper: at the same size of the weights it gives every pair a larger margin than a table of 9,409
entries can." The page names no model and no measure of size. Here the scores are those of a layer
of product units (`SelfFound.Defs`), on the pairs `(x, c)` of the quotient and the summand, with
the answer `x + c` in a finite abelian group `G`, `ZMod 97` in the experiment.

* `Layer` is a layer of any number of units, `Layer.scores` are its scores.
* `Layer.price` is the sum over the units of the product of the three sizes, the measure of
  `SelfFound.least_size`. With `|left| = |right| = |out|` in each unit it is `3 ^ (-3/2)` times the
  sum of the cubes of the units' lengths, the norm `L_{2,3}` of Morwani, Edelman, Oncescu, Zhao and
  Kakade (arXiv 2311.07568). `Layer.decay` is the plain weight decay, the sum of all squares.
* `Layer.Leads seen` says that at each seen pair the answer leads every other candidate by at least
  `1`. What is compared are the real parts, as the weights may be complex. `Layer.IsReal` asks for
  real weights.
* `Layer.ReadsOnePair`: every unit reads one pair, a single value of `x` and a single value of `c`.
  `Layer.ReadsAtMost count` is a wider class: every unit reads at most `count` values of `x`, or at
  most `count` values of `c`.
* `Layer.IsClock`: the scores are a function of `q - x - c`.

**Units and scores.** `ReadsOnePair` speaks of the units, and `IsClock` of the scores. They are not
opposites: with every pair seen the table of one unit a pair is a clock (`isClock_tableLayer_univ`).
A table in the sense of the experiment is a kind of scores (`PairTerm.lean`). The scores that
`tableLayer` writes with a unit for each pair, right at the seen pairs and zero at the hidden ones,
are another kind, and other units may write them for less (`SameScores.lean`). So where a theorem
has `ReadsOnePair` it prices one way to write these scores. `Recorded.lean` is about every layer
that is silent at the hidden pairs.
-/

@[expose] public section

namespace Transformer.TwoBases.TablePrice

open Finset
open Transformer.TwoBases.SelfFound

/-- A layer of product units: unit `j` multiplies a function of `x` by a function of `c` and writes
a function of the candidate. -/
structure Layer (G : Type*) where
  /-- The number of units. -/
  width : ℕ
  /-- What the units read of the quotient `x`. -/
  left : Fin width → G → ℂ
  /-- What the units read of the summand `c`. -/
  right : Fin width → G → ℂ
  /-- What the units write for the candidates. -/
  out : Fin width → G → ℂ

namespace Layer

variable {G : Type*}

/-- The score of the candidate `answer` at the pair `(first, second)`. -/
def scores (layer : Layer G) (first second answer : G) : ℂ :=
  unitScores layer.left layer.right layer.out first second answer

/-- **Every unit reads one pair only**, one value of `x` and one of `c`. This is the plainest way to
build a table of pairs. It says nothing of the scores. -/
def ReadsOnePair (layer : Layer G) : Prop :=
  ∀ j, ∃ pair : G × G, (∀ x, x ≠ pair.1 → layer.left j x = 0) ∧
    ∀ c, c ≠ pair.2 → layer.right j c = 0

/-- All weights are real numbers. -/
def IsReal (layer : Layer G) : Prop :=
  ∀ j x, (layer.left j x).im = 0 ∧ (layer.right j x).im = 0 ∧ (layer.out j x).im = 0

section Group

variable [AddCommGroup G]

/-- At every seen pair the answer leads each other candidate by at least `1`. -/
def Leads (layer : Layer G) (seen : Finset (G × G)) : Prop :=
  ∀ pair ∈ seen, ∀ answer, answer ≠ pair.1 + pair.2 →
    (layer.scores pair.1 pair.2 answer).re + 1 ≤ (layer.scores pair.1 pair.2 (pair.1 + pair.2)).re

/-- The scores are a function of the distance of the candidate from the answer. It says nothing of
the units. -/
def IsClock (layer : Layer G) : Prop :=
  ∃ clock : G → ℂ, ∀ x c q, layer.scores x c q = clock (q - x - c)

/-- **A clock that leads at one pair leads at every pair**, seen or hidden. -/
theorem IsClock.leads_univ [Fintype G] {layer : Layer G} (clock : layer.IsClock)
    {seen : Finset (G × G)} (nonempty : seen.Nonempty) (leads : layer.Leads seen) :
    layer.Leads univ := by
  obtain ⟨function, value⟩ := clock
  obtain ⟨pair, member⟩ := nonempty
  intro other _ answer wrong
  have h := leads pair member (answer - (other.1 + other.2) + (pair.1 + pair.2)) fun same =>
    wrong (sub_eq_zero.mp (left_eq_add.mp (by rw [add_comm, same])))
  simp only [value] at h ⊢
  rwa [show answer - (other.1 + other.2) + (pair.1 + pair.2) - pair.1 - pair.2 =
    answer - other.1 - other.2 by abel, show pair.1 + pair.2 - pair.1 - pair.2 =
    other.1 + other.2 - other.1 - other.2 by abel] at h

end Group

section Sizes

variable [Fintype G]

/-- **The price of a layer**: the sum over its units of the product of the three sizes. -/
noncomputable def price (layer : Layer G) : ℝ :=
  ∑ j, size (layer.left j) * size (layer.right j) * size (layer.out j)

/-- The weight decay of a layer: the sum of the squares of its weights. -/
noncomputable def decay (layer : Layer G) : ℝ :=
  weightDecay layer.left layer.right layer.out

open Classical in
/-- Every unit reads at most `count` values of `x`, or at most `count` values of `c`. -/
def ReadsAtMost (layer : Layer G) (count : ℕ) : Prop :=
  ∀ j, #{x | layer.left j x ≠ 0} ≤ count ∨ #{c | layer.right j c ≠ 0} ≤ count

/-- Every layer reads at most all values. -/
lemma readsAtMost_card (layer : Layer G) : layer.ReadsAtMost (Fintype.card G) := fun _ =>
  .inl (card_le_univ _)

/-- A unit that reads one pair reads one value of `x`. -/
lemma ReadsOnePair.readsAtMost_one {layer : Layer G} (table : layer.ReadsOnePair) :
    layer.ReadsAtMost 1 := by
  classical
  refine fun j => .inl (card_le_one.mpr ?_)
  obtain ⟨pair, reads, -⟩ := table j
  have only : ∀ x ∈ ({x | layer.left j x ≠ 0} : Finset G), x = pair.1 := fun x member => by
    by_contra other
    exact (mem_filter.mp member).2 (reads x other)
  exact fun x hx y hy => (only x hx).trans (only y hy).symm

end Sizes

section OfUnits

variable {k : Type*} [Fintype k]

/-- The layer of a family of units with any finite set of names. -/
noncomputable def ofUnits (left right out : k → G → ℂ) : Layer G where
  width := Fintype.card k
  left j := left ((Fintype.equivFin k).symm j)
  right j := right ((Fintype.equivFin k).symm j)
  out j := out ((Fintype.equivFin k).symm j)

lemma scores_ofUnits (left right out : k → G → ℂ) (first second answer : G) :
    (ofUnits left right out).scores first second answer =
      ∑ j, left j first * right j second * out j answer :=
  Equiv.sum_comp (Fintype.equivFin k).symm fun j => left j first * right j second * out j answer

lemma price_nonneg [Fintype G] (layer : Layer G) : 0 ≤ layer.price :=
  sum_nonneg fun _ _ => mul_nonneg (mul_nonneg (zero_le_size _) (zero_le_size _)) (zero_le_size _)

lemma price_ofUnits [Fintype G] (left right out : k → G → ℂ) :
    (ofUnits left right out).price = ∑ j, size (left j) * size (right j) * size (out j) :=
  Equiv.sum_comp (Fintype.equivFin k).symm fun j => size (left j) * size (right j) * size (out j)

lemma decay_ofUnits [Fintype G] (left right out : k → G → ℂ) :
    (ofUnits left right out).decay = weightDecay left right out :=
  Equiv.sum_comp (Fintype.equivFin k).symm fun j =>
    size (left j) ^ 2 + size (right j) ^ 2 + size (out j) ^ 2

end OfUnits

end Layer

/-- One unit of three ones on the group of one element leads at its only pair, for there is no other
candidate. It reads one pair and is a clock with real weights. -/
example : let layer : Layer (ZMod 1) := .ofUnits (k := Unit) (fun _ => 1) (fun _ => 1) fun _ => 1
    layer.Leads univ ∧ layer.ReadsOnePair ∧ layer.IsClock ∧ layer.IsReal :=
  ⟨fun _ _ answer wrong => (wrong (Subsingleton.elim _ _)).elim,
    fun _ => ⟨0, fun x other => (other (Subsingleton.elim _ _)).elim,
      fun c other => (other (Subsingleton.elim _ _)).elim⟩,
    ⟨fun _ => 1, fun x c q => by simp [Layer.scores_ofUnits]⟩,
    fun _ _ => by simp [Layer.ofUnits]⟩

section Pairs

variable {G : Type*} [DecidableEq G]

/-- The size of a label is one. -/
lemma size_single [Fintype G] (x : G) : size (Pi.single x 1 : G → ℂ) = 1 := by
  rw [size, Fintype.sum_eq_single x fun y other => by simp [other]]
  simp

/-- The distance from the answer is zero at the answer. -/
lemma sub_sub_eq_zero {H : Type*} [AddCommGroup H] {first second answer : H} :
    answer - first - second = 0 ↔ answer = first + second := by
  rw [sub_sub, sub_eq_zero]

end Pairs

end Transformer.TwoBases.TablePrice
