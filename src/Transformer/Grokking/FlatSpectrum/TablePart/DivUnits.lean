module

public import Transformer.Grokking.FlatSpectrum.FeatureCodes.PoweredDivision
public import Transformer.Grokking.FlatSpectrum.TablePart.DivFlat

/-!
# The readout decides on the training half of `(a / b)^k` at `p = 97`

Source: `review/flat_spectrum.md`, *The readout decides* and *What a part of the table
determines*, PT6. Through `ψ`, M returns the kernel of `(a / b)^k`, `k = 1, 5`, from no proper
part, so not from the training half `mask97` (`not_returned_div97`). Through a multiplicative
character `χ` the kernel of `(a / b)^k` on the units has rank one (`powerKernel_eq_outer`), and M
returns it from every `Ω` whose graph is connected and holds the graph of a permutation
(`powerKernel_minimum_iff`). The note checks such certificates for training splits numerically,
in its *Character check*, and lists them as not formalized.

Added: the certificate for the split of PT6 at `p = 97`. Its training cells with `a, b ≠ 0` hold a
staircase in the order of a Hamiltonian path `c₀ r₀ c₁ r₁ … c₉₅ r₉₅` of their graph (`div97Rows`,
`div97Cols`): the cells `(r_i, c_i)` and `(r_i, c_{i+1})`. It connects the units
(`connected_unitSeen97`) and holds the graph of `r_i ↦ c_i` (`exists_perm_unitSeen97`). So for
every `χ` and every `k`, M returns `[χ((a / b)^k)]` on the units from the training half
(`returned_div97`), and for `k = 1, 5` the readout decides (`readout_decides_div97`). The `χ`
statement leaves out the row `a = 0`, which the `ψ` statement includes. The path is data, made by
the test `print_div97_staircase` of `experiments/table_part`; the kernel checks each of its cells
against the mask.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.TablePart.E6

open FeatureCodes SimpleGraph

attribute [local instance] fact_prime_97

/-- The training cells of `mask97` with `a, b ≠ 0`, on the units. -/
def unitSeen97 : Set ((ZMod 97)ˣ × (ZMod 97)ˣ) :=
  {c | ((fun _ => (c.1 : ZMod 97)), (fun _ => (c.2 : ZMod 97))) ∈ divPart 97 mask97}

/-- The rows `r_i = a` of a Hamiltonian path `c₀ r₀ c₁ r₁ … c₉₅ r₉₅` of the training cells. -/
def div97Rows : List ℕ := [1, 27, 33, 76, 38, 32, 23, 18, 45, 54, 69, 6, 40, 94, 61, 12, 67, 24,
  29, 63, 31, 92, 59, 26, 77, 75, 81, 14, 80, 28, 83, 8, 56, 55, 5, 84, 34, 86, 48, 85, 4, 49, 87,
  11, 21, 37, 68, 74, 72, 16, 39, 64, 3, 96, 50, 20, 52, 9, 93, 10, 15, 36, 42, 58, 82, 71, 43, 73,
  78, 88, 22, 35, 53, 66, 90, 30, 65, 7, 17, 19, 46, 95, 41, 2, 47, 51, 62, 60, 79, 13, 25, 44, 57,
  70, 89, 91]

/-- Its columns, numbered from 0 as in `mem_divPart`: `c_i = b − 1`. -/
def div97Cols : List ℕ := [0, 55, 80, 90, 91, 76, 50, 68, 94, 15, 39, 9, 78, 53, 75, 8, 81, 27,
  70, 74, 4, 85, 23, 25, 40, 43, 45, 51, 22, 59, 32, 35, 56, 3, 69, 95, 17, 19, 77, 88, 34, 48, 7,
  63, 20, 11, 87, 21, 57, 60, 58, 49, 2, 28, 38, 62, 66, 10, 29, 54, 31, 42, 52, 65, 92, 16, 1, 86,
  71, 5, 37, 47, 26, 46, 72, 84, 44, 18, 41, 14, 24, 13, 79, 6, 61, 73, 83, 30, 64, 12, 33, 36, 67,
  82, 89, 93]

/-- The entries are residues `1, …, 96` and `0, …, 95`, each list without repeats, and the cells
`(r_i, c_i)` and `(r_j, c_{j+1})` are bits of the mask. -/
lemma div97_path :
    (∀ i : Fin 96, 0 < div97Rows.getD i 0 ∧ div97Rows.getD i 0 < 97 ∧ div97Cols.getD i 0 < 96 ∧
      mask97.testBit ((97 - 1) * div97Rows.getD i 0 + div97Cols.getD i 0) = true) ∧
    (∀ j : Fin 95, mask97.testBit
      ((97 - 1) * div97Rows.getD j.castSucc 0 + div97Cols.getD j.succ 0) = true) ∧
    (∀ i j : Fin 96, div97Rows.getD i 0 = div97Rows.getD j 0 → i = j) ∧
    (∀ i j : Fin 96, div97Cols.getD i 0 = div97Cols.getD j 0 → i = j) := by
  decide +kernel

/-- A natural number below `97` and nonzero is a unit of `ZMod 97`. -/
lemma natCast_ne_zero_97 {n : ℕ} (h0 : 0 < n) (h : n < 97) : (n : ZMod 97) ≠ 0 := by
  have := line_ne_line (p := 97) (a := n) (b := 0) h (by norm_num) h0.ne'
  simpa [line, funext_iff] using this

example : ((5 : ℕ) : ZMod 97) ≠ 0 := natCast_ne_zero_97 (by norm_num) (by norm_num)

/-- The row `r_i` of the path as a unit. -/
noncomputable def rowUnit (i : Fin 96) : (ZMod 97)ˣ :=
  Units.mk0 (div97Rows.getD i 0 : ZMod 97)
    (natCast_ne_zero_97 (div97_path.1 i).1 (div97_path.1 i).2.1)

/-- The column `c_i` of the path as a unit. -/
noncomputable def colUnit (i : Fin 96) : (ZMod 97)ˣ :=
  Units.mk0 ((div97Cols.getD i 0 + 1 : ℕ) : ZMod 97)
    (natCast_ne_zero_97 (Nat.succ_pos _) (by have := (div97_path.1 i).2.2.1; omega))

/-- Units of `ZMod 97` from natural numbers below `97` are equal only when the numbers are. -/
lemma eq_of_natCast_eq_97 {m n : ℕ} (hm : m < 97) (hn : n < 97) (h : (m : ZMod 97) = n) :
    m = n := by
  by_contra hne
  exact line_ne_line (p := 97) hm hn hne (funext fun _ => h)

example : (5 : ℕ) = 5 := eq_of_natCast_eq_97 (by norm_num) (by norm_num) rfl

/-- The 96 rows of the path are the 96 units. -/
lemma rowUnit_bijective : Function.Bijective rowUnit := by
  refine (Fintype.bijective_iff_injective_and_card _).2
    ⟨fun i j h => ?_, by rw [Fintype.card_fin, ZMod.card_units]⟩
  have h' := congrArg Units.val h
  simp only [rowUnit, Units.val_mk0] at h'
  exact div97_path.2.2.1 i j
    (eq_of_natCast_eq_97 (div97_path.1 i).2.1 (div97_path.1 j).2.1 h')

/-- The 96 columns of the path are the 96 units. -/
lemma colUnit_bijective : Function.Bijective colUnit := by
  refine (Fintype.bijective_iff_injective_and_card _).2
    ⟨fun i j h => ?_, by rw [Fintype.card_fin, ZMod.card_units]⟩
  have h' := congrArg Units.val h
  simp only [colUnit, Units.val_mk0] at h'
  have hi := (div97_path.1 i).2.2.1
  have hj := (div97_path.1 j).2.2.1
  exact div97_path.2.2.2 i j (by have := eq_of_natCast_eq_97 (by omega) (by omega) h'; omega)

/-- The cells `(r_i, c_i)` are training cells. -/
lemma rowUnit_colUnit_mem (i : Fin 96) : (rowUnit i, colUnit i) ∈ unitSeen97 := by
  have h := mem_divPart (p := 97) (T := mask97) (div97_path.1 i).2.1 (div97_path.1 i).2.2.1
    (div97_path.1 i).2.2.2
  exact h

/-- The cells `(r_j, c_{j+1})` are training cells. -/
lemma rowUnit_colUnit_succ_mem (j : Fin 95) :
    (rowUnit j.castSucc, colUnit j.succ) ∈ unitSeen97 := by
  have h := mem_divPart (p := 97) (T := mask97) (div97_path.1 j.castSucc).2.1
    (div97_path.1 j.succ).2.2.1 (div97_path.2.1 j)
  exact h

/-- **The training cells of `a / b` with `a, b ≠ 0` connect the units** at `p = 97`, along the
path `c₀ r₀ c₁ r₁ … c₉₅ r₉₅`. -/
theorem connected_unitSeen97 : (patternGraph unitSeen97).Connected := by
  have hrow (i : Fin 96) :
      (patternGraph unitSeen97).Reachable (.inl (rowUnit 0)) (.inl (rowUnit i)) := by
    induction i using Fin.induction with
    | zero => rfl
    | succ j ih =>
      exact ih.trans ((patternGraph_adj_inl_inr.mpr (rowUnit_colUnit_succ_mem j)).reachable.trans
        (patternGraph_adj_inr_inl.mpr (rowUnit_colUnit_mem j.succ)).reachable)
  have hall : ∀ x, (patternGraph unitSeen97).Reachable (.inl (rowUnit 0)) x
    | .inl u => by
      obtain ⟨i, rfl⟩ := rowUnit_bijective.2 u
      exact hrow i
    | .inr v => by
      obtain ⟨i, rfl⟩ := colUnit_bijective.2 v
      exact (hrow i).trans (patternGraph_adj_inl_inr.mpr (rowUnit_colUnit_mem i)).reachable
  exact (connected_iff _).mpr ⟨fun u v => (hall u).symm.trans (hall v), ⟨.inl (rowUnit 0)⟩⟩

/-- **The training cells of `a / b` with `a, b ≠ 0` hold the graph of a permutation** at
`p = 97`: `r_i ↦ c_i`. -/
theorem exists_perm_unitSeen97 : ∃ σ : Equiv.Perm (ZMod 97)ˣ, ∀ a, (a, σ a) ∈ unitSeen97 := by
  refine ⟨(Equiv.ofBijective _ rowUnit_bijective).symm.trans
    (Equiv.ofBijective _ colUnit_bijective), fun a => ?_⟩
  obtain ⟨i, rfl⟩ := rowUnit_bijective.2 a
  have h : (Equiv.ofBijective _ rowUnit_bijective).symm (rowUnit i) = i :=
    Equiv.ofBijective_symm_apply_apply _ rowUnit_bijective i
  simpa [h] using rowUnit_colUnit_mem i

/-- **M returns `[χ((a / b)^k)]` on the units from the training half at `p = 97`**, for every
multiplicative character `χ` and every `k` (`review/flat_spectrum.md`, *The readout decides*,
on the split of PT6; added). -/
theorem returned_div97 (χ : MulChar (ZMod 97) ℂ) (k : ℕ) (X : Matrix (ZMod 97)ˣ (ZMod 97)ˣ ℂ)
    (hfit : ∀ ij ∈ unitSeen97, X ij.1 ij.2 = powerKernel χ k ij.1 ij.2) :
    IsMinOn nuclearNorm {Y | ∀ ij ∈ unitSeen97, Y ij.1 ij.2 = powerKernel χ k ij.1 ij.2} X ↔
      X = powerKernel χ k :=
  powerKernel_minimum_iff χ k connected_unitSeen97 exists_perm_unitSeen97 X hfit

example := returned_div97 1 1 (powerKernel 1 1) fun _ _ => rfl

/-- **The readout decides on the training half of `(a / b)^k`, `k = 1, 5`, at `p = 97`**
(`review/flat_spectrum.md`, *The readout decides*; added for this split): through `ψ` M does not
return the kernel, through every multiplicative character it returns the kernel on the units and
nothing else. -/
theorem readout_decides_div97 {k : ℕ} (hk : k ∈ [1, 5]) :
    ¬ IsMinOn nuclearNorm {X | ∀ ij ∈ divSeen 97 mask97, X ij.1 ij.2 = divKernel 97 k ij.1 ij.2}
      (divKernel 97 k) ∧
    ∀ (χ : MulChar (ZMod 97) ℂ) (X : Matrix (ZMod 97)ˣ (ZMod 97)ˣ ℂ),
      (∀ ij ∈ unitSeen97, X ij.1 ij.2 = powerKernel χ k ij.1 ij.2) →
      (IsMinOn nuclearNorm {Y | ∀ ij ∈ unitSeen97, Y ij.1 ij.2 = powerKernel χ k ij.1 ij.2} X ↔
        X = powerKernel χ k) :=
  ⟨not_returned_div97 hk, fun χ X hfit => returned_div97 χ k X hfit⟩

example := readout_decides_div97 (k := 1) (by simp)

end Transformer.Grokking.FlatSpectrum.TablePart.E6
