import type { Article } from "./articles.ts";

export const modularDivision: Article = {
  id: "modular-division-mod-97",
  title: "a / b mod 97 = q",
  lead: "A table of 9,312 solutions, its algebraic structure, and the half of the table Rotate90 learns from.",
  topic: "methods",
  date: "2026-12-01",
  minutes: 4,
  sections: [
    {
      title: "One solution per cell",
      paragraphs: [
        "Pick a numerator a from 0 to 96 and a denominator b from 1 to 96. The entry q is the representative from 0 to 96 that satisfies bq ≡ a (mod 97). Since 97 is prime, every allowed b has a unique multiplicative inverse, so q = a · b⁻¹ mod 97. For example, 1 / 2 mod 97 = 49 because 2 × 49 = 98, which leaves remainder 1.",
        "The solution table has 97 rows and 96 columns. For b = 0 the equation has no solution when a ≠ 0 and all 97 answers when a = 0, so the table excludes that column. Select a cell or use the two menus to inspect any entry.",
      ],
      divisionTable: true,
    },
    {
      title: "Discrete and neither convex nor concave",
      paragraphs: [
        "Both the inputs and the output belong to finite sets. To discuss convexity, put the residues in their usual integer order from 0 to 96. Along a fixed column b, discrete convexity would require q(a − 1, b) + q(a + 1, b) − 2q(a, b) ≥ 0 at every interior row.",
        "In the column b = 2, the first four entries are 0, 49, 1, 50. At a = 1 the second difference is −97, which violates convexity. At a = 2 it is +97, which violates concavity. Each step increases the residue by 49 modulo 97. Wraparound makes the signed change between integer representatives alternate here between +49 and −48.",
      ],
    },
    {
      title: "Permutations, balance, and symmetry",
      paragraphs: [
        "In any column, multiplication by b⁻¹ permutes all 97 residues. In any nonzero row, taking inverses and then multiplying by a permutes the 96 nonzero residues. The zero row is constant. Each label q therefore occurs 96 times in the full table, once in every column.",
        "For any nonzero residue t, multiplying both inputs by t preserves the answer: q(ta, tb) = q(a, b), with both products reduced modulo 97. Every pair giving a particular answer q has the form (bq mod 97, b). The table stores the values of one deterministic rule on all valid input pairs.",
      ],
    },
    {
      title: "Train on half the table",
      paragraphs: [
        "Rotate90 shuffles all 9,312 input pairs using the experiment seed. It takes the first 4,656 cells for training and reserves the remaining 4,656 for evaluation. Held-out accuracy is the fraction of those reserved cells whose predicted q matches the table.",
      ],
      relatedArticle: "normalization-order-matters",
    },
  ],
};
