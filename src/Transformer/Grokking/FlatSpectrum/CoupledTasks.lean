module

public import Transformer.Grokking.FlatSpectrum.ConnectedRecovery
public import Transformer.Grokking.FlatSpectrum.FlatSupport
public import Transformer.Grokking.FlatSpectrum.ReadoutChoice

/-!
# Separable and coupled tasks: the six tasks of Xu (2026)

Source: `review/flat_spectrum.md`, Proposition 2 and Theorem A, applied to the six tasks of
Y. Xu, *Spectral Edge Dynamics Reveal Functional Modes of Learning* (2026), §2.1, in
`papers/arXiv-2604.06256v1/main.tex`:
`a + b`, `a − b`, `a b`, `a² + b²`, `a² + a b + b²` and `a³ + a b` modulo `p = 97`. In that paper
the first four grok and the last two do not (§2.1, Table 1).

Each of the six is `f(a, b) = g(a) + h(b) + c a b`. Read through `ψ_r`, `r ≠ 0`:

* `c = 0`, separable: `[ψ_r(f)] = ψ_r(g) ψ_r(h)ᵀ` has rank 1 (`rank_taskKernel_separable`), and
  M recovers it from `Ω` exactly when the cells of `Ω` connect the rows with the columns and
  contain the graph of a permutation (`forall_isMinOn_taskKernel_separable_iff_connected`).
  This covers `a + b`, `a − b` and `a² + b²`.
* `c ≠ 0`, coupled: the rows are orthogonal, `K Kᴴ = p I`
  (`taskKernel_coupled_mul_conjTranspose`), so `K` is flat and is the minimum of M from no
  proper set of cells (`not_isMinOn_taskKernel_coupled`). This covers `a b`, `a² + a b + b²`
  and `a³ + a b`.

`a b` is separable through a multiplicative character instead: `[χ(a b)] = χ χᵀ`
(`rank_taskKernel_mul_mulChar`). So each task that groks in §2.1 has a character readout of
rank 1, and each task that does not is flat through every non-trivial additive character
(`rank_one_and_flat_sixTasks`). `a² + b²` and `a² + a b + b²` differ by the term `a b` alone.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum

open Matrix

section Separable

variable {p : ℕ} [NeZero p]

/-- A separable task is rank one through `ψ_r`: `[ψ_r(g a + h b)] = ψ_r(g) ψ_r(h)ᵀ`. -/
lemma taskKernel_separable (g h : ZMod p → ZMod p) (r : ZMod p) :
    taskKernel (fun a b => g a + h b) (fun x => ZMod.stdAddChar (r * x)) =
      vecMulVec (fun a => ZMod.stdAddChar (r * g a)) fun b => ZMod.stdAddChar (r * h b) := by
  ext a b
  simp [taskKernel, vecMulVec_apply, mul_add, AddChar.map_add_eq_mul]

example := taskKernel_separable (p := 5) (· ^ 2) (· ^ 2) 1

/-- **A separable task has rank 1** through every `ψ_r` (`review/flat_spectrum.md`,
Proposition 2, for `g a + h b` in place of `a + b`). -/
theorem rank_taskKernel_separable (g h : ZMod p → ZMod p) (r : ZMod p) :
    (taskKernel (fun a b => g a + h b) fun x => ZMod.stdAddChar (r * x)).rank = 1 := by
  refine le_antisymm (taskKernel_separable g h r ▸ rank_vecMulVec_le _ _) ?_
  rw [Nat.one_le_iff_ne_zero, Ne, ← finrank_span_range_col, Submodule.finrank_eq_zero,
    Submodule.span_eq_bot]
  intro hz
  have := congrFun (hz _ ⟨0, rfl⟩) 0
  simp only [taskKernel, col] at this
  exact norm_ne_zero_iff.mp (by simp) this

example := rank_taskKernel_separable (p := 5) (· ^ 2) (· ^ 2) 1

/-- `a − b` has rank 1 through every `ψ_r` (Xu 2026, §2.1: it groks). -/
theorem rank_taskKernel_sub (r : ZMod p) :
    (taskKernel (· - ·) fun x => ZMod.stdAddChar (r * x)).rank = 1 := by
  simpa only [sub_eq_add_neg, id] using rank_taskKernel_separable (p := p) id Neg.neg r

example := rank_taskKernel_sub (p := 4) 1

/-- **M recovers a separable task exactly from the connected sets** (`review/flat_spectrum.md`,
Theorem E with graphs, for `g a + h b`): through `ψ_r`, every minimum of M from `Ω` is the
kernel exactly when the cells of `Ω` connect the rows with the columns and contain the graph
of a permutation. -/
theorem forall_isMinOn_taskKernel_separable_iff_connected (g h : ZMod p → ZMod p) (r : ZMod p)
    (Ω : Set (ZMod p × ZMod p)) :
    (∀ X ∈ {X' : Matrix (ZMod p) (ZMod p) ℂ | ∀ ij ∈ Ω, X' ij.1 ij.2 =
        taskKernel (fun a b => g a + h b) (fun x => ZMod.stdAddChar (r * x)) ij.1 ij.2},
      (IsMinOn nuclearNorm {X' : Matrix (ZMod p) (ZMod p) ℂ | ∀ ij ∈ Ω, X' ij.1 ij.2 =
          taskKernel (fun a b => g a + h b) (fun x => ZMod.stdAddChar (r * x)) ij.1 ij.2} X ↔
        X = taskKernel (fun a b => g a + h b) fun x => ZMod.stdAddChar (r * x))) ↔
      (patternGraph Ω).Connected ∧ ∃ σ : Equiv.Perm (ZMod p), ∀ i, (i, σ i) ∈ Ω := by
  rw [taskKernel_separable]
  exact forall_isMinOn_vecMulVec_iff_connected_of_entries fun i j => by simp [vecMulVec_apply]

/-- With every cell seen, M recovers `a² + b²` through `ψ`. -/
example := (forall_isMinOn_taskKernel_separable_iff_connected (p := 5) (· ^ 2) (· ^ 2) 1
  Set.univ).mpr ⟨(rigid_iff_connected _).mp fun _ _ h i j => h (i, j) (Set.mem_univ _), 1,
    fun _ => Set.mem_univ _⟩

end Separable

section Coupled

variable {p : ℕ} [Fact p.Prime]

/-- **The rows of a coupled task are orthogonal** (`review/flat_spectrum.md`, Proposition 2, for
`g a + h b + c a b` in place of `a³ + a b`): for `c ≠ 0` and `r ≠ 0`, `K Kᴴ = p I` with
`K = [ψ_r(g a + h b + c a b)]`. -/
theorem taskKernel_coupled_mul_conjTranspose (g h : ZMod p → ZMod p) {c r : ZMod p}
    (hc : c ≠ 0) (hr : r ≠ 0) :
    taskKernel (fun a b => g a + h b + c * a * b) (fun x => ZMod.stdAddChar (r * x)) *
      (taskKernel (fun a b => g a + h b + c * a * b) fun x => ZMod.stdAddChar (r * x))ᴴ =
      (p : ℂ) • 1 := by
  ext a a'
  simp only [Matrix.mul_apply, conjTranspose_apply, taskKernel, of_apply, Matrix.smul_apply,
    Matrix.one_apply, smul_eq_mul]
  have key (b : ZMod p) : ZMod.stdAddChar (r * (g a + h b + c * a * b)) *
      star (ZMod.stdAddChar (r * (g a' + h b + c * a' * b))) =
      ZMod.stdAddChar (r * (g a - g a')) * ZMod.stdAddChar (b * (r * c * (a - a'))) := by
    rw [mul_comm, star_stdAddChar_mul, ← AddChar.map_add_eq_mul]
    ring_nf
  rw [Finset.sum_congr rfl fun b _ => key b, ← Finset.mul_sum, sum_stdAddChar_mul]
  by_cases haa : a = a'
  · subst haa
    simp
  · have hx : r * c * (a - a') ≠ 0 := mul_ne_zero (mul_ne_zero hr hc) (sub_ne_zero.2 haa)
    simp [hx, haa]

example := taskKernel_coupled_mul_conjTranspose (p := 3) (· ^ 3) 0 (c := 1) (r := 1)
  (by decide) (by decide)

/-- **A coupled task is flat** with squared singular value `p`. -/
theorem isFlat_taskKernel_coupled (g h : ZMod p → ZMod p) {c r : ZMod p} (hc : c ≠ 0)
    (hr : r ≠ 0) :
    IsFlat (taskKernel (fun a b => g a + h b + c * a * b) fun x => ZMod.stdAddChar (r * x)) p :=
  Or.inr (by rw [taskKernel_coupled_mul_conjTranspose g h hc hr]; push_cast; rfl)

example := isFlat_taskKernel_coupled (p := 3) (· ^ 3) 0 (c := 1) (r := 1) (by decide) (by decide)

/-- **Theorem A for a coupled task** (`review/flat_spectrum.md`, Theorem A, for
`g a + h b + c a b`): for `c ≠ 0`, `r ≠ 0` and every proper `Ω`, some matrix equal to
`[ψ_r(g a + h b + c a b)]` on `Ω` has a smaller nuclear norm. -/
theorem not_isMinOn_taskKernel_coupled (g h : ZMod p → ZMod p) {c r : ZMod p} (hc : c ≠ 0)
    (hr : r ≠ 0) {Ω : Set (ZMod p × ZMod p)} (hΩ : Ω ≠ Set.univ) :
    ¬ IsMinOn nuclearNorm {X' : Matrix (ZMod p) (ZMod p) ℂ | ∀ ij ∈ Ω, X' ij.1 ij.2 =
        taskKernel (fun a b => g a + h b + c * a * b) (fun x => ZMod.stdAddChar (r * x))
          ij.1 ij.2}
      (taskKernel (fun a b => g a + h b + c * a * b) fun x => ZMod.stdAddChar (r * x)) :=
  (isFlat_taskKernel_coupled g h hc hr).not_isMinOn (Nat.cast_pos.2 (Fact.out : p.Prime).pos)
    (fun a b => norm_ne_zero_iff.mp (by simp [taskKernel])) hΩ

example := not_isMinOn_taskKernel_coupled (p := 3) (· ^ 2) (· ^ 2) (c := 1) (r := 1)
  (by decide) (by decide) (Ω := ∅) Set.empty_ne_univ

end Coupled

section SixTasks

variable {p : ℕ} [Fact p.Prime]

/-- `a² + a b + b²` is flat through every `ψ_r`, `r ≠ 0` (Xu 2026, §2.1: it does
not grok). -/
theorem isFlat_taskKernel_sq_add_mul_add_sq {r : ZMod p} (hr : r ≠ 0) :
    IsFlat (taskKernel (fun a b => a ^ 2 + a * b + b ^ 2) fun x => ZMod.stdAddChar (r * x)) p := by
  have e : (fun a b : ZMod p => a ^ 2 + a * b + b ^ 2) = fun a b => a ^ 2 + b ^ 2 + 1 * a * b := by
    funext a b
    ring
  rw [e]
  exact isFlat_taskKernel_coupled (· ^ 2) (· ^ 2) one_ne_zero hr

example := isFlat_taskKernel_sq_add_mul_add_sq (p := 3) (r := 1) (by decide)

/-- `a³ + a b` is flat through every `ψ_r`, `r ≠ 0`; `isFlat_cubicKernel` is `r = 1`. -/
theorem isFlat_taskKernel_cube_add_mul {r : ZMod p} (hr : r ≠ 0) :
    IsFlat (taskKernel (fun a b => a ^ 3 + a * b) fun x => ZMod.stdAddChar (r * x)) p := by
  have e : (fun a b : ZMod p => a ^ 3 + a * b) = fun a b => a ^ 3 + (fun _ => 0) b + 1 * a * b := by
    funext a b
    ring
  rw [e]
  exact isFlat_taskKernel_coupled (· ^ 3) (fun _ => 0) one_ne_zero hr

example := isFlat_taskKernel_cube_add_mul (p := 3) (r := 1) (by decide)

/-- **Theorem A for `a² + a b + b²`**: for `r ≠ 0` and every proper `Ω`, M does not return
`[ψ_r(a² + a b + b²)]`. -/
theorem not_isMinOn_taskKernel_sq_add_mul_add_sq {r : ZMod p} (hr : r ≠ 0)
    {Ω : Set (ZMod p × ZMod p)} (hΩ : Ω ≠ Set.univ) :
    ¬ IsMinOn nuclearNorm {X' : Matrix (ZMod p) (ZMod p) ℂ | ∀ ij ∈ Ω, X' ij.1 ij.2 =
        taskKernel (fun a b => a ^ 2 + a * b + b ^ 2) (fun x => ZMod.stdAddChar (r * x))
          ij.1 ij.2}
      (taskKernel (fun a b => a ^ 2 + a * b + b ^ 2) fun x => ZMod.stdAddChar (r * x)) := by
  have e : (fun a b : ZMod p => a ^ 2 + a * b + b ^ 2) = fun a b => a ^ 2 + b ^ 2 + 1 * a * b := by
    funext a b
    ring
  rw [e]
  exact not_isMinOn_taskKernel_coupled (· ^ 2) (· ^ 2) one_ne_zero hr hΩ

example := not_isMinOn_taskKernel_sq_add_mul_add_sq (p := 3) (r := 1) (by decide)
  (Ω := ∅) Set.empty_ne_univ

/-- **The six tasks of Xu (2026, §2.1) split by their kernels** (added): through
`ψ_r`, `r ≠ 0`, the additive tasks that grok there, `a + b`, `a − b` and `a² + b²`, have rank 1,
and so has `a b` through every multiplicative character; the two tasks that do not grok,
`a² + a b + b²` and `a³ + a b`, are flat with squared singular value `p`. -/
theorem rank_one_and_flat_sixTasks {r : ZMod p} (hr : r ≠ 0) :
    (taskKernel (· + ·) fun x => ZMod.stdAddChar (r * x)).rank = 1 ∧
    (taskKernel (· - ·) fun x => ZMod.stdAddChar (r * x)).rank = 1 ∧
    (taskKernel (fun a b => a ^ 2 + b ^ 2) fun x => ZMod.stdAddChar (r * x)).rank = 1 ∧
    (∀ χ : MulChar (ZMod p) ℂ, (taskKernel (· * ·) χ).rank = 1) ∧
    IsFlat (taskKernel (fun a b => a ^ 2 + a * b + b ^ 2) fun x => ZMod.stdAddChar (r * x)) p ∧
    IsFlat (taskKernel (fun a b => a ^ 3 + a * b) fun x => ZMod.stdAddChar (r * x)) p :=
  ⟨rank_taskKernel_separable id id r, rank_taskKernel_sub r,
    rank_taskKernel_separable (· ^ 2) (· ^ 2) r, rank_taskKernel_mul_mulChar,
    isFlat_taskKernel_sq_add_mul_add_sq hr, isFlat_taskKernel_cube_add_mul hr⟩

example := rank_one_and_flat_sixTasks (p := 3) (r := 1) (by decide)

end SixTasks

end Transformer.Grokking.FlatSpectrum
