module

public import Transformer.CapriMilli.Renaming.Law
public import Transformer.TwoBases.ConditionPairs

/-!
# Capri-Milli v3: the seen half, the hidden pairs and the batches

Source: `experiments/capri_milli_mixed/src/data.rs`, `Divide::new`, `Divide::hiding` and `drawn`,
which repeat `shuffled_triples`, `hide_pairs` and `triple_windows` of
`experiments/capri_milli_v3/capri_milli_v3.cu` and `capri_milli_v2.cu`.

The program shuffles the `903264` triples and trains on the first half. With hidden pairs it also
shuffles the `9409` pairs `(a / b, c)` and hides the first `500` whole: the triples of these pairs
leave the seen half, and as many held-out triples of other pairs, from the end of the held-out half,
take their places. `keptHalf` is this rearrangement of a list, `seenHalf` the seen triples in their
order (`length_seenHalf`), and `trainingBatches` picks the triple of each window of each update by
its place in that order. With no hidden pair the seen triples are the first half of the shuffle
(`seenHalf_zero`).

What is random here: the two shuffles, all orders as likely, and the start (`Law`), independent of
each other. The program makes them from one seed with a generator, which this replaces by even
draws. The places of the windows (`places`) may be any fixed ones, so the program's own sequence for
a seed is covered, and by an average any random one that is independent of the start and the
shuffles. The full batch is the sequence with each place once in every update.

`Training` has what a renaming does to these data.
-/

@[expose] public section

open Transformer.CapriMilli.V3

namespace Transformer.CapriMilli.Renaming

open Capri (Token)
open Grokking.FlatSpectrum.DivisionSum (Question)
open Grokking.Protocol (Hyper)
open TwoBases (questionEquiv quotientOf)

variable {shape : Shape} {length : ℕ} {position item : Type*} [Fintype position]

/-- An order of all triples. -/
abbrev Shuffle : Type := Fin 903264 ≃ Question

/-- An order of all pairs `(a / b, c)`. -/
abbrev PairShuffle : Type := Fin 9409 ≃ ZMod 97 × ZMod 97

/-- The pair `(a / b, c)` of a triple. -/
def pairOf (question : Question) : ZMod 97 × ZMod 97 := (quotientOf question, question.2)

/-- `Divide::hiding`: the first half of the list without the chosen items, and as many items as left
it, not chosen and from the end of the second half. -/
def keptHalf (chosen : item → Bool) (items : List item) : List item :=
  let seen := items.take (items.length / 2)
  let others := (items.drop (items.length / 2)).filter fun one => !chosen one
  seen.filter (fun one => !chosen one) ++
    others.drop (others.length - (seen.filter chosen).length)

/-- The pair of the triple is one of the first `count` in the order of the pairs. -/
def isHidden (count : ℕ) (pairs : PairShuffle) (question : Question) : Bool :=
  decide ((pairs.symm (pairOf question)).val < count)

/-- The triples that a run trains on, in their order, when `count` pairs are hidden. -/
def seenHalf (count : ℕ) (draw : Shuffle × PairShuffle) : List Question :=
  keptHalf (isHidden count draw.2) (List.ofFn draw.1)

/-- The batches of a run: the window `place` of the update `step` has the triple that stands at
`places step place` in the seen half. The list has an entry there for each place below its length;
beyond it the first triple of the shuffle stands in, which no run needs. -/
def trainingBatches (lesson : Question → Lesson shape length) (count : ℕ)
    (places : ℕ → position → ℕ) (draw : Shuffle × PairShuffle) (step : ℕ) (place : position) :
    Lesson shape length :=
  lesson ((seenHalf count draw).getD (places step place)
    (draw.1 0))

theorem keptHalf_none (items : List item) :
    keptHalf (fun _ => false) items = items.take (items.length / 2) := by
  simp only [keptHalf, Bool.not_false, List.filter_true, List.filter_false, List.length_nil,
    Nat.sub_zero, List.drop_length, List.append_nil]

/-- **With no hidden pair a run trains on the first half of the shuffled triples.** -/
theorem seenHalf_zero (draw : Shuffle × PairShuffle) :
    seenHalf 0 draw = (List.ofFn draw.1).take 451632 := by
  have none : isHidden 0 draw.2 = fun _ => false :=
    funext fun question => decide_eq_false (Nat.not_lt_zero _)
  rw [seenHalf, none, keptHalf_none, List.length_ofFn]

/-- The rearrangement keeps the size of the half when enough items are not chosen. -/
theorem length_keptHalf {chosen : item → Bool} {items : List item}
    (enough : items.length / 2 ≤ (items.filter fun one => !chosen one).length) :
    (keptHalf chosen items).length = items.length / 2 := by
  have seen_length : (items.take (items.length / 2)).length = items.length / 2 := by
    rw [List.length_take]
    omega
  have parts := List.length_eq_length_filter_add (l := items.take (items.length / 2)) chosen
  have whole : (items.filter fun one => !chosen one).length =
      ((items.take (items.length / 2)).filter fun one => !chosen one).length +
        ((items.drop (items.length / 2)).filter fun one => !chosen one).length := by
    rw [← List.length_append, ← List.filter_append, List.take_append_drop]
  simp only [keptHalf, List.length_append, List.length_drop]
  omega

/-- A shuffled list has as many chosen items as there are. -/
theorem length_filter_ofFn {total : ℕ} [Fintype item] (order : Fin total ≃ item)
    (chosen : item → Bool) : ((List.ofFn order).filter chosen).length =
      (Finset.univ.filter fun one => chosen one = true).card := by
  classical
  have nodup : (List.ofFn order).Nodup := List.nodup_ofFn.2 order.injective
  rw [← List.toFinset_card_of_nodup (nodup.filter _)]
  refine congrArg Finset.card (Finset.ext fun one => ?_)
  simp only [List.mem_toFinset, List.mem_filter, Finset.mem_filter, Finset.mem_univ, true_and,
    List.mem_ofFn', Set.mem_range, order.surjective one]

/-- Of items that are each one of some pairs with one of some rests, at most `count` times the
number of rests belong to the first `count` pairs of an order. -/
theorem card_first_le {pair rest : Type*} {total : ℕ} [Fintype item] [Fintype pair] [Fintype rest]
    (order : Fin total ≃ pair) (cut : item ≃ pair × rest) (count : ℕ) :
    (Finset.univ.filter fun one => decide ((order.symm (cut one).1).val < count) = true).card ≤
      count * Fintype.card rest := by
  classical
  set chosen : Finset pair := Finset.univ.filter fun one => (order.symm one).val < count
  have few : chosen.card ≤ count :=
    (Finset.card_le_card_of_injOn (t := Finset.range count) (fun one => (order.symm one).val)
      (fun one member => Finset.mem_coe.2 (Finset.mem_range.2 (Finset.mem_filter.1 member).2))
      fun first _ second _ same => order.symm.injective (Fin.ext same)).trans_eq
        (Finset.card_range count)
  calc _ ≤ (chosen ×ˢ (Finset.univ : Finset rest)).card :=
        Finset.card_le_card_of_injOn cut (fun one member => Finset.mem_coe.2
          (Finset.mem_product.2 ⟨Finset.mem_filter.2 ⟨Finset.mem_univ _,
            of_decide_eq_true (Finset.mem_filter.1 member).2⟩, Finset.mem_univ _⟩))
              cut.injective.injOn
    _ = chosen.card * Fintype.card rest := by rw [Finset.card_product, Finset.card_univ]
    _ ≤ count * Fintype.card rest := Nat.mul_le_mul_right _ few

/-- At most `96` triples for each hidden pair are hidden. -/
theorem card_isHidden_le (count : ℕ) (pairs : PairShuffle) :
    (Finset.univ.filter fun question => isHidden count pairs question = true).card ≤
      count * 96 :=
  (card_first_le pairs questionEquiv.symm count).trans_eq
    (congrArg (count * ·) TwoBases.card_units97)

/-- **The seen half has half of the triples** when at most `4704` pairs are hidden. The recorded
runs hide `500`. -/
theorem length_seenHalf {count : ℕ} (few : count ≤ 4704) (draw : Shuffle × PairShuffle) :
    (seenHalf count draw).length = 451632 := by
  have total : (List.ofFn draw.1).length = 903264 := List.length_ofFn
  have split := List.length_eq_length_filter_add (l := List.ofFn draw.1) (isHidden count draw.2)
  have hidden := (length_filter_ofFn draw.1 (isHidden count draw.2)).trans_le
    (card_isHidden_le count draw.2)
  rw [seenHalf, length_keptHalf, total]
  omega

/-! The witnesses: a list of four numbers of which one is chosen, and the `500` hidden pairs of the
recorded runs, in every order of the triples and of the pairs. -/

example : keptHalf (fun number => number == 1) [0, 1, 2, 3] = [0, 3] := by decide

example := length_keptHalf (chosen := fun number : ℕ => number == 1) (items := [0, 1, 2, 3])
  (by decide)

example (draw : Shuffle × PairShuffle) := length_seenHalf (count := 500) (by norm_num) draw

end Transformer.CapriMilli.Renaming
