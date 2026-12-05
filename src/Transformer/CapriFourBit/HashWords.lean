module

public import Mathlib.Tactic

/-!
# Hash words needed by short Capri rounding draws

Capri NVFP4 experiment, `experiments/rotate90_analytic/README.md`, “Can a
shorter draw remove a hash?”. In the SM120a encoder `cover_pack` one thread
encodes one packed byte: two coordinates. Each evaluation of the keyed hash
returns one 32-bit word, and every rank the thread compares is a function of
the words it hashed. We count words. The GPU time of one hash is measured in
the experiment, not assumed here.

The count is exact. Reaching every combination of `t` ranks of `k` bits takes
at least `t * k` source bits, and that many suffice. With two coordinates per
thread, widths from 1 to 16 bits need one word and widths from 17 to 32 need
two. Below 16 bits a narrower draw cannot remove another hash in this layout.
The `pair16` arm attains one word at 16 bits. Under a uniform word its two
decisions are independent, with the probabilities of two separate 16-bit draws.
-/

@[expose] public section
namespace Transformer.CapriFourBit

/-- The words one thread hashes. In the finite-coin model each is uniform on 32 bits. -/
abbrev HashWords (w : ℕ) := Fin w → Fin (2 ^ 32)

/-- One `k`-bit rank for each of the thread's `t` coordinates. -/
abbrev Ranks (t k : ℕ) := Fin t → Fin (2 ^ k)

theorem card_hashWords (w : ℕ) : Fintype.card (HashWords w) = 2 ^ (32 * w) := by
  rw [Fintype.card_fun, Fintype.card_fin, Fintype.card_fin, ← pow_mul]

theorem card_ranks (t k : ℕ) : Fintype.card (Ranks t k) = 2 ^ (t * k) := by
  rw [Fintype.card_fun, Fintype.card_fin, Fintype.card_fin, ← pow_mul, mul_comm]

/-- A draw that can produce every combination of ranks reads at least `t * k`
hash bits, whatever its bit layout or bias. -/
theorem hash_bits_needed {t k w : ℕ} (draw : HashWords w → Ranks t k)
    (h : Function.Surjective draw) : t * k ≤ 32 * w := by
  have hc := Fintype.card_le_of_surjective draw h
  rw [card_ranks, card_hashWords] at hc
  exact (Nat.pow_le_pow_iff_right (by norm_num)).mp hc

/-- An exactly uniform draw gives every combination the same number `c` of
source words. In particular it reaches all of them, so the bound applies. -/
theorem uniform_hash_bits_needed {t k w : ℕ} (draw : HashWords w → Ranks t k) (c : ℕ)
    (h : ∀ r, (Finset.univ.filter fun x => draw x = r).card = c) : t * k ≤ 32 * w := by
  apply hash_bits_needed draw
  intro r
  have hc : 0 < c := by
    rw [← h (draw fun _ => 0)]
    exact Finset.card_pos.mpr ⟨fun _ => 0, by simp⟩
  obtain ⟨x, hx⟩ := Finset.card_pos.mp ((h r).symm ▸ hc)
  exact ⟨x, (Finset.mem_filter.mp hx).2⟩

/-- When the words carry `t * k` bits, some draw reaches every combination. -/
theorem hash_bits_suffice {t k w : ℕ} (h : t * k ≤ 32 * w) :
    ∃ draw : HashWords w → Ranks t k, Function.Surjective draw := by
  have hc : Fintype.card (Ranks t k) ≤ Fintype.card (HashWords w) := by
    rw [card_ranks, card_hashWords]
    exact Nat.pow_le_pow_right (by norm_num) h
  obtain ⟨e⟩ := Function.Embedding.nonempty_of_card_le hc
  have : Nonempty (Ranks t k) := ⟨fun _ => ⟨0, by positivity⟩⟩
  exact ⟨Function.invFun e, Function.invFun_surjective e.injective⟩

/-- The `cover_pack` layout, two coordinates per thread. The fewest hash
words reaching every pair of `k`-bit ranks is one for `k ≤ 16` and two for
`17 ≤ k ≤ 32`. -/
theorem pair_hash_words {k w : ℕ} (hk : 1 ≤ k) (hk' : k ≤ 32) :
    (∃ draw : HashWords w → Ranks 2 k, Function.Surjective draw) ↔
      (if k ≤ 16 then 1 else 2) ≤ w := by
  constructor
  · rintro ⟨draw, h⟩
    have := hash_bits_needed draw h
    split_ifs <;> omega
  · intro h
    apply hash_bits_suffice
    split_ifs at h <;> omega

/-- A warp issues each hash instruction for its 32 lanes at once, so `s`
issued hash sequences yield `32 * s` words. Lanes may exchange words by
shuffles. For the 64 coordinates of a warp the fewest sequences are again one
for `k ≤ 16` and two for `17 ≤ k ≤ 32`. -/
theorem warp_hash_sequences {k s : ℕ} (hk : 1 ≤ k) (hk' : k ≤ 32) :
    (∃ draw : HashWords (32 * s) → Ranks 64 k, Function.Surjective draw) ↔
      (if k ≤ 16 then 1 else 2) ≤ s := by
  constructor
  · rintro ⟨draw, h⟩
    have := hash_bits_needed draw h
    split_ifs <;> omega
  · intro h
    apply hash_bits_suffice
    split_ifs at h <;> omega

/-- Every width from 1 to 16 bits needs exactly as many hash words per
packed byte as 16 bits. -/
theorem narrow_pair_same_words {k w : ℕ} (hk : 1 ≤ k) (hk16 : k ≤ 16) :
    (∃ draw : HashWords w → Ranks 2 k, Function.Surjective draw) ↔
      ∃ draw : HashWords w → Ranks 2 16, Function.Surjective draw := by
  rw [pair_hash_words hk (by omega), pair_hash_words (by norm_num) (by norm_num)]
  simp [hk16]

/-- The `pair16` arm of `tools/nvfp4_sass/hash-floor.sh`. One word per packed
byte: the even coordinate takes its high sixteen bits, the odd one the low sixteen. -/
def pairDraw (x : HashWords 1) : Ranks 2 16 :=
  ![⟨(x 0).val / 65536, by have := (x 0).isLt; norm_num at this ⊢; omega⟩,
    ⟨(x 0).val % 65536, by norm_num; omega⟩]

/-- Rebuild the word from the two halves. -/
def pairWord (r : Fin (2 ^ 16) × Fin (2 ^ 16)) : HashWords 1 :=
  fun _ => ⟨65536 * r.1.val + r.2.val, by have := r.1.isLt; have := r.2.isLt; norm_num at *; omega⟩

theorem pairDraw_pairWord (r : Fin (2 ^ 16) × Fin (2 ^ 16)) :
    (pairDraw (pairWord r) 0, pairDraw (pairWord r) 1) = r := by
  have h₁ : r.1.val < 65536 := r.1.isLt
  have h₂ : r.2.val < 65536 := r.2.isLt
  refine Prod.ext (Fin.ext ?_) (Fin.ext ?_)
  · change (65536 * r.1.val + r.2.val) / 65536 = r.1.val
    omega
  · change (65536 * r.1.val + r.2.val) % 65536 = r.2.val
    omega

theorem pairWord_pairDraw (x : HashWords 1) :
    pairWord (pairDraw x 0, pairDraw x 1) = x := by
  funext i
  rw [Subsingleton.elim i 0]
  ext
  simp [pairDraw, pairWord]
  omega

/-- The two halves of one word cover every pair of 16-bit ranks once. -/
def pairDrawEquiv : HashWords 1 ≃ Ranks 2 16 where
  toFun := pairDraw
  invFun r := pairWord (piFinTwoEquiv _ r)
  left_inv := pairWord_pairDraw
  right_inv r := by
    funext i
    have h := pairDraw_pairWord (piFinTwoEquiv _ r)
    fin_cases i
    · exact congrArg Prod.fst h
    · exact congrArg Prod.snd h

/-- Capri `pair16` draw. Under a uniform word the even coordinate picks its
upper endpoint on `c₀` of the 2¹⁶ high halves and the odd one on `c₁` of the
low halves. Jointly they do so on `c₀ * c₁` of the 2³² words: the decisions are
independent, with the probabilities of two separate 16-bit draws. -/
theorem pairDraw_high_count {c₀ c₁ : ℕ} (h₀ : c₀ ≤ 2 ^ 16) (h₁ : c₁ ≤ 2 ^ 16) :
    (Finset.univ.filter fun x : HashWords 1 =>
      (pairDraw x 0).val < c₀ ∧ (pairDraw x 1).val < c₁).card = c₀ * c₁ := by
  -- Count through subtypes: a hypothesis `x ∈ univ` over 2³² words would be unfolded by linters.
  let halves : HashWords 1 ≃ Fin (2 ^ 16) × Fin (2 ^ 16) :=
    ⟨fun x => (pairDraw x 0, pairDraw x 1), pairWord, pairWord_pairDraw, pairDraw_pairWord⟩
  rw [← Fintype.card_subtype, Fintype.card_congr (halves.subtypeEquiv
      (p := fun x => (pairDraw x 0).val < c₀ ∧ (pairDraw x 1).val < c₁)
      (q := fun r => r.1.val < c₀ ∧ r.2.val < c₁) fun _ => Iff.rfl),
    Fintype.card_subtype, ← Finset.univ_product_univ,
    Finset.filter_product (fun a : Fin (2 ^ 16) => a.val < c₀) fun b : Fin (2 ^ 16) => b.val < c₁,
    Finset.card_product,
    Fin.card_filter_val_lt, Fin.card_filter_val_lt, min_eq_right h₀, min_eq_right h₁]

example : 2 * 16 ≤ 32 * 1 := hash_bits_needed pairDraw pairDrawEquiv.surjective

example : 2 * 16 ≤ 32 * 1 := by
  refine uniform_hash_bits_needed pairDraw 1 fun r => Finset.card_eq_one.mpr ⟨pairDrawEquiv.symm r, ?_⟩
  ext x
  simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_singleton]
  exact (pairDrawEquiv.eq_symm_apply).symm

example : ∃ draw : HashWords 2 → Ranks 2 24, Function.Surjective draw :=
  hash_bits_suffice (by norm_num)

/-- 24-bit draws for both coordinates of a byte cannot come from one word. -/
example : ¬ ∃ draw : HashWords 1 → Ranks 2 24, Function.Surjective draw := by
  rw [pair_hash_words (by norm_num) (by norm_num)]
  norm_num

example : (∃ draw : HashWords (32 * 1) → Ranks 64 16, Function.Surjective draw) ∧
    ¬ ∃ draw : HashWords (32 * 1) → Ranks 64 24, Function.Surjective draw := by
  rw [warp_hash_sequences (by norm_num) (by norm_num),
    warp_hash_sequences (by norm_num) (by norm_num)]
  norm_num

example : (∃ draw : HashWords 1 → Ranks 2 1, Function.Surjective draw) ↔
    ∃ draw : HashWords 1 → Ranks 2 16, Function.Surjective draw :=
  narrow_pair_same_words le_rfl (by norm_num)

example : (Finset.univ.filter fun x : HashWords 1 =>
    (pairDraw x 0).val < 8192 ∧ (pairDraw x 1).val < 2 ^ 16).card = 8192 * 2 ^ 16 :=
  pairDraw_high_count (by norm_num) le_rfl

end Transformer.CapriFourBit
