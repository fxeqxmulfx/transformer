import type { Article } from "./articles.ts";
import leanNormFloor from "../../../../src/Transformer/CapriCenti/NormFloor.lean?url&no-inline";
import leanAfterRelu from "../../../../src/Transformer/Rotate90/Scale/ProjectedAfterReluNorm.lean?url&no-inline";
import leanEmbeddingScale from "../../../../src/Transformer/Rotate90/CapriMicro/EmbeddingScale.lean?url&no-inline";

export const normAfterSilu: Article = {
  id: "capri-centi-norm-after-silu",
  title: "Does Capri-Centi need an RMSNorm after SiLU? (WIP)",
  lead: "Capri-Centi’s feed-forward branch normalizes after SiLU and again after Down, with only a matrix between the two. What does the first norm do that the second can’t?",
  topic: "methods",
  createdAt: "2026-12-10T14:28:00Z",
  updatedAt: "2026-12-10T14:28:00Z",
  minutes: 9,
  sections: [
    {
      title: "TL;DR",
      paragraphs: [
        "Capri-Centi’s feed-forward branch computes rms(rms(silu(Y·W_up))·W_down). Down is linear, so it passes the first norm’s division straight through, and the second norm cancels it. Lean proves, for every linear map and every input, that the pair is one RMSNorm of silu(Y·W_up)·W_down whose ε has changed from ε to ε·(ε + mean square of the activations). With ε = 0 the first norm does nothing at all.",
        "So the branch writes in exactly the same direction with or without the first norm, and only the length of the write differs. Lean bounds the relative difference in that length by |change in ε| / (ε + mean square of the raw write). At a typical initialization that is below 2·10⁻⁵. It grows large only for an almost silent write, with a mean square near ε = 10⁻⁵, and an earlier Lean example shows that such a write can flip a prediction.",
        "The closest measurement is the same switch after ReLU in Capri-Norm: 53 perfect runs out of 60 without it and 56 with it, a split a fair coin gives with probability 0.55. We drop the norm from the next Capri-Centi specification. We have not trained Capri-Centi with and without it.",
      ],
      sources: [
        { label: "Lean: rmsNorm_map_rmsNorm and the bounds on the factor", href: leanNormFloor },
      ],
    },
    {
      title: "Two norms with a matrix between them",
      paragraphs: [
        "Here is how Capri-Centi’s feed-forward branch, its FFN, ends: OUT = Y + γ·rms(rms(silu(Y·W_up))·W_down). Read it from the inside out. Up mixes the row Y into the FFN’s channels, SiLU bends each channel, an RMSNorm divides by the root mean square, Down mixes back, a second RMSNorm divides again, γ shrinks the write, and the skip adds it to Y.",
        "That is two norms with nothing but a matrix between them. Mask 675 put them there, and Capri-Centi inherited the mask. Does the first one do anything?",
        "Forget ε for a moment and try two channels. Let SiLU give a = (0.6, 0.8), and let Down be the matrix with rows (1, 1) and (1, −1). Without the first norm, Down gives b = (1.4, −0.2). Its mean square is (1.96 + 0.04)/2 = 1, so the second norm returns (1.4, −0.2) unchanged.",
        "Now put the first norm back. The mean square of a is 0.5, so the norm divides a by √0.5 ≈ 0.707 and gets (0.849, 1.131). Down turns that into (1.980, −0.283), with mean square 2. Before reading on: what does the second norm return?",
        "(1.4, −0.2) again. The first norm divided by √0.5. Down is linear, so it carried that factor straight through: multiplying by a number and then by a matrix is the same as the other way around. The second norm measured a mean square twice as large and divided by √2 more. The two factors cancel.",
        "No particular number made this work. Whatever positive c the first norm divides by, Down hands c⁻¹·b to the second norm, and an RMSNorm can’t see a positive factor. That is the whole job of an RMSNorm: it keeps the direction and throws the length away. The second norm already throws away any positive factor on a, so the first has nothing left to remove.",
      ],
      relatedArticle: "capri-centi-explained",
    },
    {
      title: "Where the first norm survives",
      paragraphs: [
        "Nothing, apart from ε. The real norm adds ε = 10⁻⁵ under its square root: rms(v) = v/√(mean(v²) + ε). Read it as: divide v by the square root of its mean square plus ε. The ε keeps the division finite when v is zero.",
        "Follow the divisors with ε in place. The first norm divides a by c = √(mean(a²) + ε). Down gives b/c, with mean square mean(b²)/c². The second norm divides by √(mean(b²)/c² + ε). Together, b is divided by c times that, which is √(mean(b²) + ε·c²) = √(mean(b²) + ε·(mean(a²) + ε)).",
        "That’s all the pair of norms does. It is a single RMSNorm of b = a·W_down whose ε has been replaced by ε·(mean(a²) + ε). In our example mean(a²) = 0.5, so ε = 10⁻⁵ becomes 5.0001·10⁻⁶. The first coordinate comes out as 1.3999930 without the first norm and 1.3999965 with it.",
        "Lean proves this identity for any linear map in place of Down and any vector a, provided the first norm’s radicand mean(a²) + ε is positive, which a positive ε guarantees. Nothing in the proof mentions SiLU. Step 11 of the Capri-Norm article derives the same product of divisors after ReLU. With ε = 0 in both norms, Lean proves the two branches are equal for every input, the zero vector included.",
        "Notice one odd thing about the first norm. With it, the ε of the branch is proportional to the activations’ mean square, so the safeguard against dividing by zero depends on the size of what Up produced. Without it, ε is a constant.",
      ],
      sources: [
        { label: "Zhang and Sennrich, Root Mean Square Layer Normalization", href: "https://arxiv.org/abs/1910.07467" },
        { label: "Lean: rmsNorm_map_rmsNorm and rmsNorm_zero_map_rmsNorm_zero", href: leanNormFloor },
        { label: "Lean: rmsNorm_mul, a positive factor becomes ε/c²", href: leanEmbeddingScale },
      ],
      relatedArticle: "normalization-order-and-residual-scaling-matter",
    },
    {
      title: "How large is the difference?",
      paragraphs: [
        "Both versions divide b by one positive number. So they write in exactly the same direction, and the write with the first norm is a positive factor times the write without it. Call ε₁ = ε and ε₂ = ε·(mean(a²) + ε), and m = mean(b²). The write without the first norm is √((ε₂ + m)/(ε₁ + m)) times the write with it. Lean proves that this factor lies within |ε₂ − ε₁|/(ε₁ + m) of 1.",
        "Plug in the start of training. Up’s entries are independent draws of variance 1/d, so each entry of Y·W_up is exactly normal with variance mean(Y²), given Y. As a simplification, take mean(Y²) = 1. A standard normal z gives mean(silu(z)²) ≈ 0.356, and Down, drawn with variance 1/I, gives a raw write whose expected mean square is that same 0.356. The bound then says the factor is within 1.8·10⁻⁵ of 1; the actual factor is 1 − 9·10⁻⁶. Whenever both mean squares lie between 0.1 and 1, the bound stays below 9·10⁻⁵.",
        "When does the difference grow? Only when m comes down to the size of ε. Shrink Down in our example a thousandfold. Now b = (0.0014, −0.0002), with mean square 10⁻⁶, a tenth of ε. Before reading on: which branch writes more, the one with the first norm or the one without?",
        "The one with it. Its ε is 5·10⁻⁶ instead of 10⁻⁵, so it lifts a nearly silent write closer to unit size: (0.572, −0.082) against (0.422, −0.060) without it, a factor of 0.74. Step 11 of the Capri-Norm article builds a model whose last write is of this kind, with mean square below ε, and Lean proves that turning on the norm after ReLU changes the predicted class at fixed weights.",
        "So the first norm is not a no-op. It is a change in how the branch treats writes near zero, and nothing else.",
      ],
      sources: [
        { label: "Lean: rmsNorm_map_eq_smul_rmsNorm_map_rmsNorm and eps_change_factor_le", href: leanNormFloor },
        { label: "Lean: the post-ReLU norm changes a prediction at fixed weights", href: leanAfterRelu },
      ],
    },
    {
      title: "What the runs say",
      paragraphs: [
        "We have no Capri-Centi runs with and without the first norm. The closest evidence is step 11 of the Capri-Norm search, which flipped the same switch after ReLU in a 32-channel model of division modulo 97, at depths 32, 64 and 128, on ten seeds, for 10,000 updates.",
        "There the norm raised the number of runs reaching 100% from 27 to 28 out of 30 for one pair of masks, 643 against 675, and from 26 to 28 for the other, 659 against 691. Across all 60 pairs, 4 succeeded only without it and 7 only with it. A fair coin gives a split at least that uneven with probability 0.55. Capri-Norm kept the norm because its rule keeps the setting with more perfect runs, however small the margin; that article itself calls step 11 a tie-break. Capri-Centi then took over mask 675 as a whole.",
        "Those runs differ from Capri-Centi in the activation, the task, the width and the depth. The identity carries over, because it holds for any activation and any linear map. The counts don’t carry over by themselves.",
      ],
      table: {
        caption: "Capri-Norm step 11: runs reaching 100% by 10,000 updates on seeds 11 to 53, with steps 1–10 fixed",
        headings: ["Depth", "Pairs", "Norm after ReLU off", "Norm after ReLU on"],
        rows: [
          ["32", "20", "20", "20"],
          ["64", "20", "17", "18"],
          ["128", "20", "16", "18"],
          ["All", "60", "53", "56"],
        ],
      },
      relatedArticle: "normalization-order-and-residual-scaling-matter",
    },
    {
      title: "What we change, and what we don’t know",
      paragraphs: [
        "The next Capri-Centi specification writes the branch as OUT = Y + γ·rms(silu(Y·W_up)·W_down). That is one RMSNorm fewer per block visit, forward and backward. We counted the operations; we didn’t time them.",
        "The proofs work in real arithmetic. The GPU rounds every product and every square root, and we haven’t analyzed how the extra norm changes that rounding. Equal functions have equal gradients, so the old branch trains like a single norm with ε·(mean(a²) + ε). That ε depends on a, which gives Up’s weights one extra gradient term, proportional to ε. We haven’t formalized it.",
        "The one open question is empirical. The first norm matters only for FFN writes whose mean square falls near 10⁻⁵. Whether a trained Capri-Centi has such writes, we haven’t measured. Logging mean(b²) in every block of a trained run would answer it.",
        "An RMSNorm says one thing: keep the direction, forget the length. Two of them with only a linear map between them say it twice. The second copy adds nothing but a different idea of how small a write must be before it counts as zero.",
      ],
    },
  ],
};
