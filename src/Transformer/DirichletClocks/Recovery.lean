module

public import Transformer.DirichletClocks.Characters
public import Transformer.Grokking.FlatSpectrum.FeatureCodes.PoweredDivision
public import Transformer.Grokking.FlatSpectrum.TablePart.E6DivParts

/-!
# Seed 11's training half returns every character table of division

Source: the Field Notes article *Capri-Micro divides with Dirichlet clocks*, § How can it answer a
pair it never saw? Through a character, `χ(a / b) = χ(a) · χ̄(b)` is a column times a row, and
chains of known cells reach the rest. Here the minimum-nuclear-norm method M is shown to recover
such tables from the training half of seed 11, the split that the article's figures read.

The split is data (`Split::new(11)` of `experiments/capri_micro_v2`, made by its test
`print_recovery11`; `lean_mask11_is_the_training_half` and `lean_staircase11_is_generated` check
this file): the mask `mask11` of its 4,656 cells, and a Hamiltonian path `c₀ r₀ c₁ r₁ … c₉₅ r₉₅`
(`rows11`, `cols11`) of the graph of its cells with `a, b ≠ 0`, whose cells the kernel checks.
The path connects the units (`connected_unitTrain11`) and holds the graph of `r_i ↦ c_i`
(`exists_perm_unitTrain11`). So M returns `[χ((a / b)^k)]` on the units for every multiplicative
character `χ` and every `k` (`returned_div11`), and the tables `[χₖ(a / b)]` of the article's
characters (`returned_chi11`). Row `0` is left out: `0` is not a unit.
-/

@[expose] public section

namespace Transformer.DirichletClocks

open Grokking.FlatSpectrum Grokking.FlatSpectrum.FeatureCodes SimpleGraph
open Grokking.FlatSpectrum.TablePart.E6 (fromWords)

local instance fact97Recovery : Fact (Nat.Prime 97) := ⟨by decide⟩

/-- The training half of seed 11 (`Split::new(11)` of `experiments/capri_micro_v2`): bit
`a · 96 + (b − 1)` is set when the cell `(a, b)` is a training cell. -/
def mask11 : ℕ := fromWords 368 [
  0x286cd352ee41748ac4b5a952f70e74c35e2eae6b71b41a3be25450f1fbf752fbe8f916699f62a07c0b311e0a59ba,
  0x15bf91ba12b33a98b23787f89b186cf0257b51377df464153b582821b367c75d847188958cbbfad152dc91f3f500,
  0xbde848d5475f8ea535a6409fbe008c15a3fbd72669f82eaa59aad9f7c3672c092e179e7e0bcb14e253bda9864e02,
  0x61e4ab5730e02384d8f10933372aa0371f623323807c39cfc174e8a51292513e3a82077a96c63165f83542046c10,
  0xcd4a272e6f902d12489ba963e52cf66bd91dcfe3b75e088003914753d27bcda8dbb4e0a1fa87136e8d896c556fdf,
  0x0dd4b4fead38a55ec7c623e13dba189b8142a61a449d9be4c0c0bae7686b9320510750c90b7492ed111790d89680,
  0xb640cac834d0b032283afaf2a0a199f17721ab6b94c4ee0152939cf124cb5ee888ee4a67d22503497bebdbd1f9c4,
  0x3f88f6096ecb67c1b6175153360399e36bb73ac143814f1a2df63e439207521198eb3bfb0dd952a54f729df39958,
  0x6e021802da92a4f892211e0244a5ff2f647095b1aeffb499cd08509adf79f07a254967bd9ee71262779573a968d9,
  0x973212555241915765aef3335bf79d129cd1f6d6e15a11c9849f76d3e25d0e4c7fb8ee304a3c7edd7548837c4be0,
  0xfed2f353a273d78984dbcaf6c2808082d6ead4a2f867ed3ec2f9d8e30ab95f0707c46ede82fd2228b503dcc4fcd1,
  0x64391076183e6543888d8ab89145398ebce25cd050e24fbafa793895ca911b4aa43f8f944dddf1eb8595f3e8eb0c,
  0x1cd5e9d46f6a3afe38b5a479e14c9fc1b6fb460fe3863c270ce303666b66321d4ab5e54f66bc529eb433bf8a7869,
  0x0dab75092adbee9ef5ff93113a8784d9fdffaebc4a6384d24cd588a0a7b357b5a3beeabb9211f0b12822dde81206,
  0x0724431efabd47d12a5dd086e3b4f223875a3eb3fb784a10dc6775f66296e1f7aedcf38d24be0a110cef8fb02490,
  0xd59ffa3228cb4e8ccd96bd5e2669832cb3239f2c88cddd8712f3599f85e860cbbbecea29caed7dbcaa90f5c28fee,
  0x458b35b6b2ab97fda097520f6ac118c96c861ce99dfa767b54f5ac00b2e1b2a7fbbeca3533e3919d7f75a5270726,
  0x6a19e0dfe74125788a2507923c0ccc2ea997f6ec2226f4b7261b72c804e0b7e10401415375b3687cb6573a2d9caf,
  0xd01af8a541208edf58382901e7dc36f6532176024ec115f63a9510696f79508611badca7086922df0576cef2f2a7,
  0x6e0a89d17e5bfe9f2c365889fa12e9cfa5c22b4e5dc51a752fd400f2f633bc65c4db61d8034034254df145651e69,
  0x5c96fc38d0401cac896ba11f8deac07b5de1917bd950f2940161c9669998f26800ed1a6dead807f2a842595c7cd3,
  0xdbd2874665bc0a2f110e0989db228a593a59bf105fe87c1f458cfc5bea2bc95decaec8ef035fed8bd0fd61ce6180,
  0x6d71872a013fa4600043f62265233ef91c8cf468e660f5fb551bde2037378f1639862e29dcd3569f089b4746d7b8,
  0x2b8cdc2644e28789a5a030bf369f2351e5588ed4b17bdfb51869ff8202459c7b00a665e6ae178a4b83c06e7b589e,
  0x8122ba0c56d0cc57eece75b1b6914e7483223e7628d7ef8a1deb4a074e8df1df5e39f62cc668cc51ff612053e8a1,
  0x00000000000000000000000000000000000000000000000000000000000000006786440ccc125411b6291447ef8d]

/-- The training cells of seed 11: the cells `(a, b)`, `b ≠ 0`, whose bit is set. -/
def train11 : Set (ZMod 97 × ZMod 97) :=
  {c | c.2 ≠ 0 ∧ mask11.testBit (96 * c.1.val + (c.2.val - 1)) = true}

/-- The training cells of seed 11 with `a, b ≠ 0`, on the units. -/
def unitTrain11 : Set ((ZMod 97)ˣ × (ZMod 97)ˣ) :=
  {c | ((c.1 : ZMod 97), (c.2 : ZMod 97)) ∈ train11}

/-- The rows `r_i = a` of a Hamiltonian path `c₀ r₀ c₁ r₁ … c₉₅ r₉₅` of the unit training cells. -/
def rows11 : List ℕ := [
  66, 87, 14, 20, 26, 45, 34, 96, 91, 83, 19, 10, 3, 71, 28, 7, 38, 12, 77, 44, 80, 47, 70, 8,
  13, 56, 46, 18, 5, 78, 33, 73, 72, 89, 40, 60, 22, 2, 65, 50, 51, 75, 11, 85, 95, 36, 68, 82,
  54, 62, 94, 15, 23, 64, 17, 21, 57, 25, 88, 43, 92, 24, 42, 53, 93, 61, 48, 29, 58, 9, 16, 4,
  84, 6, 35, 67, 74, 31, 37, 59, 27, 49, 32, 81, 30, 76, 1, 79, 39, 41, 52, 55, 63, 69, 86, 90]

/-- Its columns `c_i = b`. -/
def cols11 : List ℕ := [
  1, 54, 73, 25, 4, 52, 70, 2, 75, 83, 89, 67, 63, 30, 50, 29, 51, 27, 61, 37, 66, 35, 55, 42,
  53, 32, 95, 74, 62, 79, 87, 33, 84, 77, 6, 88, 9, 78, 28, 45, 82, 44, 46, 7, 92, 11, 19, 36,
  58, 72, 80, 34, 41, 14, 94, 10, 64, 57, 85, 90, 86, 49, 91, 12, 96, 20, 16, 17, 24, 3, 47, 60,
  59, 68, 38, 13, 40, 26, 56, 5, 22, 65, 69, 71, 76, 15, 48, 8, 31, 18, 21, 23, 39, 43, 81, 93]

/-- The entries are residues `1, …, 96`, each list without repeats, and the cells `(r_i, c_i)`
and `(r_j, c_{j+1})` are bits of the mask. -/
lemma path11 :
    (∀ i : Fin 96, 0 < rows11.getD i 0 ∧ rows11.getD i 0 < 97 ∧ 0 < cols11.getD i 0 ∧
      cols11.getD i 0 < 97 ∧ mask11.testBit (96 * rows11.getD i 0 + (cols11.getD i 0 - 1)) = true) ∧
    (∀ j : Fin 95,
      mask11.testBit (96 * rows11.getD j.castSucc 0 + (cols11.getD j.succ 0 - 1)) = true) ∧
    (∀ i j : Fin 96, rows11.getD i 0 = rows11.getD j 0 → i = j) ∧
    (∀ i j : Fin 96, cols11.getD i 0 = cols11.getD j 0 → i = j) := by
  decide +kernel

/-- A natural number strictly between `0` and `97` is a nonzero residue. -/
lemma natCast_ne_zero_of_lt_97 {n : ℕ} (h0 : 0 < n) (h : n < 97) : (n : ZMod 97) ≠ 0 := by
  rw [Ne, ZMod.natCast_eq_zero_iff]
  exact fun hd => absurd (Nat.le_of_dvd h0 hd) (by omega)

example : ((5 : ℕ) : ZMod 97) ≠ 0 := natCast_ne_zero_of_lt_97 (by norm_num) (by norm_num)

/-- The row `r_i` of the path as a unit. -/
noncomputable def row11 (i : Fin 96) : (ZMod 97)ˣ :=
  Units.mk0 (rows11.getD i 0 : ZMod 97) (natCast_ne_zero_of_lt_97 (path11.1 i).1 (path11.1 i).2.1)

/-- The column `c_i` of the path as a unit. -/
noncomputable def col11 (i : Fin 96) : (ZMod 97)ˣ :=
  Units.mk0 (cols11.getD i 0 : ZMod 97)
    (natCast_ne_zero_of_lt_97 (path11.1 i).2.2.1 (path11.1 i).2.2.2.1)

/-- The 96 rows of the path are the 96 units. -/
lemma row11_bijective : Function.Bijective row11 := by
  refine (Fintype.bijective_iff_injective_and_card _).2
    ⟨fun i j h => path11.2.2.1 i j ?_, by rw [Fintype.card_fin, ZMod.card_units]⟩
  have h' := congrArg (fun u : (ZMod 97)ˣ => (u : ZMod 97).val) h
  simpa only [row11, Units.val_mk0, ZMod.val_natCast_of_lt (path11.1 i).2.1,
    ZMod.val_natCast_of_lt (path11.1 j).2.1] using h'

/-- The 96 columns of the path are the 96 units. -/
lemma col11_bijective : Function.Bijective col11 := by
  refine (Fintype.bijective_iff_injective_and_card _).2
    ⟨fun i j h => path11.2.2.2 i j ?_, by rw [Fintype.card_fin, ZMod.card_units]⟩
  have h' := congrArg (fun u : (ZMod 97)ˣ => (u : ZMod 97).val) h
  simpa only [col11, Units.val_mk0, ZMod.val_natCast_of_lt (path11.1 i).2.2.2.1,
    ZMod.val_natCast_of_lt (path11.1 j).2.2.2.1] using h'

/-- The cells `(r_i, c_i)` are training cells. -/
lemma row11_col11_mem (i : Fin 96) : (row11 i, col11 i) ∈ unitTrain11 := by
  have h := path11.1 i
  simp only [unitTrain11, train11, Set.mem_ofPred_eq, row11, col11, Units.val_mk0,
    ZMod.val_natCast_of_lt h.2.1, ZMod.val_natCast_of_lt h.2.2.2.1]
  exact ⟨natCast_ne_zero_of_lt_97 h.2.2.1 h.2.2.2.1, h.2.2.2.2⟩

/-- The cells `(r_j, c_{j+1})` are training cells. -/
lemma row11_col11_succ_mem (j : Fin 95) : (row11 j.castSucc, col11 j.succ) ∈ unitTrain11 := by
  have hr := path11.1 j.castSucc
  have hc := path11.1 j.succ
  simp only [unitTrain11, train11, Set.mem_ofPred_eq, row11, col11, Units.val_mk0,
    ZMod.val_natCast_of_lt hr.2.1, ZMod.val_natCast_of_lt hc.2.2.2.1]
  exact ⟨natCast_ne_zero_of_lt_97 hc.2.2.1 hc.2.2.2.1, path11.2.1 j⟩

/-- **Seed 11's training cells with `a, b ≠ 0` connect the units**, along the path
`c₀ r₀ c₁ r₁ … c₉₅ r₉₅`. -/
theorem connected_unitTrain11 : (patternGraph unitTrain11).Connected := by
  have hrow (i : Fin 96) :
      (patternGraph unitTrain11).Reachable (.inl (row11 0)) (.inl (row11 i)) := by
    induction i using Fin.induction with
    | zero => rfl
    | succ j ih =>
      exact ih.trans ((patternGraph_adj_inl_inr.mpr (row11_col11_succ_mem j)).reachable.trans
        (patternGraph_adj_inr_inl.mpr (row11_col11_mem j.succ)).reachable)
  have hall : ∀ x, (patternGraph unitTrain11).Reachable (.inl (row11 0)) x
    | .inl u => by
      obtain ⟨i, rfl⟩ := row11_bijective.2 u
      exact hrow i
    | .inr v => by
      obtain ⟨i, rfl⟩ := col11_bijective.2 v
      exact (hrow i).trans (patternGraph_adj_inl_inr.mpr (row11_col11_mem i)).reachable
  exact (connected_iff _).mpr ⟨fun u v => (hall u).symm.trans (hall v), ⟨.inl (row11 0)⟩⟩

/-- **Seed 11's training cells with `a, b ≠ 0` hold the graph of a permutation**: `r_i ↦ c_i`. -/
theorem exists_perm_unitTrain11 : ∃ σ : Equiv.Perm (ZMod 97)ˣ, ∀ a, (a, σ a) ∈ unitTrain11 := by
  refine ⟨(Equiv.ofBijective _ row11_bijective).symm.trans
    (Equiv.ofBijective _ col11_bijective), fun a => ?_⟩
  obtain ⟨i, rfl⟩ := row11_bijective.2 a
  have h : (Equiv.ofBijective _ row11_bijective).symm (row11 i) = i :=
    Equiv.ofBijective_symm_apply_apply _ row11_bijective i
  simpa [h] using row11_col11_mem i

/-- **M returns `[χ((a / b)^k)]` on the units from seed 11's training half**, for every
multiplicative character `χ` and every `k` (the article, § How can it answer a pair it never saw?;
the products criterion of `ConnectedRecovery.lean`, checked for division on this split): among the
tables that agree with it on the training cells, the table has the least nuclear norm, and no other
table does. -/
theorem returned_div11 (χ : MulChar (ZMod 97) ℂ) (k : ℕ) (X : Matrix (ZMod 97)ˣ (ZMod 97)ˣ ℂ)
    (hfit : ∀ ij ∈ unitTrain11, X ij.1 ij.2 = powerKernel χ k ij.1 ij.2) :
    IsMinOn nuclearNorm {Y | ∀ ij ∈ unitTrain11, Y ij.1 ij.2 = powerKernel χ k ij.1 ij.2} X ↔
      X = powerKernel χ k :=
  powerKernel_minimum_iff χ k connected_unitTrain11 exists_perm_unitTrain11 X hfit

example := returned_div11 1 1 (powerKernel 1 1) fun _ _ => rfl

/-- **M returns the article's character tables `[χₖ(a / b)]` from seed 11's training half**, for
every frequency `k` (the article, § How can it answer a pair it never saw?). -/
theorem returned_chi11 (k : ZMod 96) (X : Matrix (ZMod 97)ˣ (ZMod 97)ˣ ℂ)
    (hfit : ∀ ij ∈ unitTrain11, X ij.1 ij.2 = chi k ((ij.1 / ij.2 : (ZMod 97)ˣ) : ZMod 97)) :
    IsMinOn nuclearNorm
        {Y | ∀ ij ∈ unitTrain11, Y ij.1 ij.2 = chi k ((ij.1 / ij.2 : (ZMod 97)ˣ) : ZMod 97)} X ↔
      X = fun a b => chi k ((a / b : (ZMod 97)ˣ) : ZMod 97) := by
  have h (a b : (ZMod 97)ˣ) :
      chi k ((a / b : (ZMod 97)ˣ) : ZMod 97) = powerKernel (chi k) 1 a b := by
    simp [powerKernel]
  simp only [h] at hfit ⊢
  exact returned_div11 (chi k) 1 X hfit

example := returned_chi11 1 (fun a b => chi 1 ((a / b : (ZMod 97)ˣ) : ZMod 97)) fun _ _ => rfl

end Transformer.DirichletClocks
