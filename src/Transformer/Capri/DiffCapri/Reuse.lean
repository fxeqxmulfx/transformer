module

public import Transformer.Capri.DiffCapri.Codec

/-!
# Patch dictionary reuse

The dictionary in `experiments/capri/src/engine/diffcapri/calls.rs` stores
one encode per distinct observed patch. The expanded ordering still
assigns each occurrence its own position. In the pullback, group each
occurrence's incoming cotangent by its dictionary index before applying
the encoder derivative.
-/

@[expose] public section

namespace Transformer.Capri.DiffCapri

structure PatchBank (P : Type) (count : ℕ) where
  size : ℕ
  patch : Fin size → P
  index : Fin count → Fin size

def PatchBank.expanded {P : Type} {count : ℕ} (bank : PatchBank P count) : List P :=
  List.ofFn (bank.patch ∘ bank.index)

def PatchBank.encode {P A : Type} {count : ℕ} (bank : PatchBank P count) (encode : P → A) : List A :=
  let rows := Vector.ofFn (encode ∘ bank.patch)
  List.ofFn fun i => rows[(bank.index i).val]

/-- The cached operation preserves all occurrences, even when the
encoding carries both real values and weight tangents. -/
theorem PatchBank.encode_expanded {P A : Type} {count : ℕ} (bank : PatchBank P count)
    (encode : P → A) : bank.encode encode = bank.expanded.map encode := by
  simp [PatchBank.encode, PatchBank.expanded, List.map_ofFn, Function.comp_def]

def groupedCotangent {count distinct : ℕ} (index : Fin count → Fin distinct)
    (cotangent : Fin count → ℝ) (j : Fin distinct) : ℝ :=
  ∑ i ∈ Finset.univ.filter (fun i => index i = j), cotangent i

/-- Pairing a patch derivative with all of its occurrence cotangents is
the same contraction as pairing it once with their sum. This applies to
each latent coordinate and every shared weight direction. -/
theorem groupedCotangent_pairing {count distinct : ℕ} (index : Fin count → Fin distinct)
    (cotangent : Fin count → ℝ) (tangent : Fin distinct → ℝ) :
    ∑ i, cotangent i * tangent (index i) =
      ∑ j, groupedCotangent index cotangent j * tangent j := by
  rw [← Finset.sum_fiberwise Finset.univ index (fun i => cotangent i * tangent (index i))]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [groupedCotangent, Finset.sum_mul]
  refine Finset.sum_congr rfl fun i hi => ?_
  rw [(Finset.mem_filter.mp hi).2]

example (a b u : ℝ) : ∑ i : Fin 2, ![a, b] i * u = (a + b) * u := by
  simpa [groupedCotangent, Fin.sum_univ_two, Fin.sum_univ_one] using
    groupedCotangent_pairing (fun _ : Fin 2 => (0 : Fin 1)) ![a, b] (fun _ => u)

end Transformer.Capri.DiffCapri
