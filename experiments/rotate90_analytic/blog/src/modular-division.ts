import type { Article } from "./articles.ts";

export const modularDivision: Article = {
  id: "modular-division-mod-97",
  title: "a / b mod 97 = q",
  lead: "Can you double a whole number and get a remainder of 1? The answer gives us a way to divide modulo 97.",
  topic: "methods",
  createdAt: "2026-12-01T21:17:25Z",
  updatedAt: "2026-12-05T06:08:22Z",
  minutes: 5,
  sections: [
    {
      title: "TL;DR",
      paragraphs: [
        "Work in progress (WIP).",
        "For a numerator a from 0 to 96 and a nonzero denominator b from 1 to 96, the quotient is the unique residue q for which b × q leaves remainder a when divided by 97.",
      ],
    },
    {
      title: "What goes in row 1, column 2?",
      paragraphs: [
        "Pick a whole number from 0 to 96 and double it. Can you make the remainder after division by 97 equal to 1?",
        "The candidates run from 0 to 96, so their doubles range from 0 to 192. In that doubled range, the numbers with remainder 1 are 1 and 98. A double is even, so we want 98. Half of 98 is 49, which gives us 1 / 2 mod 97 = 49.",
        "Put 49 in row 1, column 2. The row tells us the remainder we want, the column tells us what to multiply by, and the cell holds the number that makes it work. Try row 3 in the same column. What would you add to 49 to make the doubled value rise by 2?",
        "One more gives 50. Doubling it gives 100, which is 3 past 97. In the table, 3 / 2 mod 97 = 50.",
        "In general, take a from 0 to 96 and b from 1 to 96. In a / b mod 97 = q, the quotient q is the representative from 0 to 96 that satisfies bq ≡ a (mod 97). Read that as “b times q is congruent to a modulo 97.” In other words, multiplying b by q and keeping the remainder after division by 97 gives a.",
        "For the experiment shown in Figure 1 (left), Power et al. trained a transformer on half of the modulo-97 division dataset, using the same operand ranges as this table (see “Binary operations” in the appendix).",
      ],
      divisionTable: true,
      sources: [
        {
          label: "Power et al., Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets (PDF)",
          href: "https://arxiv.org/pdf/2201.02177v1",
        },
      ],
    },
    {
      title: "Why does each cell get one answer?",
      paragraphs: [
        "Pause at column 3. Can two different candidates give the same remainder when you multiply each by 3? Think about the difference between their products.",
        "Call the gap between the candidates d. If their products leave the same remainder, 3d is a multiple of 97. Since 97 = 3 × 32 + 1, multiplying by d and rearranging gives d = 97d − 32(3d). Both terms on the right are multiples of 97, so 97 divides d. A gap between distinct candidates is at least 1 and at most 96, so that cannot happen.",
        "Euclid’s lemma gives the general version of that step. If a prime divides a product, it divides at least one factor. Here the prime is 97. A collision in column b would make 97 divide bd. A denominator b from 1 through 96 is too small to be a multiple of 97, so 97 would have to divide d. The same bound on the gap rules that out. The 97 candidates then give 97 different remainders, so each remainder gets exactly one candidate.",
        "The candidate that lands on 1 is called the multiplicative inverse of b, written b⁻¹. For b = 2, the inverse is 49, since 2 × 49 leaves remainder 1. Now take q = (a · b⁻¹) mod 97. That means multiply a by the inverse of b and keep the remainder. To check it, multiply back by b. The product has the same remainder as a · (b · b⁻¹), and the pair in parentheses leaves remainder 1. What remains is a.",
        "Multiplying by zero always lands on zero. Column 0 would give all 97 candidates to row 0 and zero to every other row. With denominators 1 through 96, the table has 97 rows and 96 columns, or 9,312 cells.",
      ],
    },
    {
      title: "Can we count the solutions in JavaScript?",
      paragraphs: [
        "Start with row 3, column 2: which candidates q make 2q leave remainder 3? Begin at q = 0. Up to q = 48, the product 2q is at most 96, so it is its own remainder, and it is even. None of these gives 3. At q = 49, the product 98 leaves remainder 1. At q = 50, the product 100 leaves remainder 3, so count one match. From q = 51 to q = 96, the remainders are the odd numbers 5, 7, …, 95, so the count stays at one.",
        "The loop does this for each numerator a and denominator b, testing all 97 candidates from q = 0 to q = 96. It counts how many satisfy bq ≡ a (mod 97). The table computes its displayed quotients using inverses. This count just uses multiplication and remainders.",
      ],
      divisionProof: true,
    },
    {
      title: "Why does column 2 zigzag?",
      paragraphs: [
        "Read the first four entries in column 2. They are 0, 49, 1, 50. Can you predict the fifth?",
        "Add 49 to a candidate and its double increases by 2 × 49 = 98. Since 98 is one past 97, the doubled remainder advances by 1 modulo 97. So to move down one row, add 49 to the current answer and keep its remainder modulo 97. Each column has its own step, the inverse of its denominator.",
        "Picture the displayed answers as ordinary integer heights. If adding 49 stays below 97, the height rises by 49. If the sum reaches 97 or more, subtract 97 to wrap around. The change in height is then 49 − 97 = −48. So after 50 comes 2, since 50 + 49 = 99.",
        "At row 1 you come in with a rise of 49 and go out with a fall of 48. Subtract the incoming change from the outgoing change and you get −48 − 49 = −97. This change in slope is called the second difference. You can also get it by adding the neighboring heights and subtracting twice the middle height, as in 0 + 1 − 2 × 49.",
        "What happens at row 2? Use the neighboring heights on either side of 1 and compare your answer with the one under 49.",
      ],
      table: {
        caption: "Second differences in column 2. Row 0 has no preceding row. Row 4 supplies the last neighbor.",
        headings: ["Row a", "0", "1", "2", "3", "4"],
        rows: [
          ["a / 2 mod 97", "0", "49", "1", "50", "2"],
          ["Second difference", "—", "−97", "+97", "−97", "…"],
        ],
      },
      closingParagraphs: [
        "At row 2 the incoming change is −48 and the outgoing change is +49, so the second difference is +97. At row 3, the neighbors are 1 and 2, giving 1 + 2 − 2 × 50 = −97.",
        "The pattern runs all the way down: from row 1 through row 95, the second differences alternate −97 and +97. Read as ordinary integers, column 2 is a saw blade, not a smooth curve. Yet one rule draws every tooth: add 49 and wrap. Put the 97 remainders around a circle, like hours on a clock, and each step down the column is the same turn of 49 hours. The jagged shape comes only from cutting that circle open at 0.",
      ],
    },
    {
      title: "Follow all the cells that say 49",
      paragraphs: [
        "Start again at row 1, column 2. Now double both coordinates to get row 2, column 4. What happens to the answer? Four times 49 is 196, which is 2 past twice 97. The cell still says 49.",
        "Now try doubling (48, 96), where 96 × 49 leaves remainder 48. The doubled coordinates are (96, 192). Since 192 leaves remainder 95, we land at (96, 95), where 95 × 49 leaves remainder 96. Both cells say 49.",
        "To scale a cell, multiply both coordinates by the same nonzero residue and take their remainders modulo 97. The new column stays nonzero because 97 is prime. Both sides of a ≡ bq (mod 97) have been multiplied by the same number, so the quotient stays q.",
        "There is one cell for a given answer in every column. If you want the answer q in column b, multiply b by q and use the remainder as the row number. There are 96 columns, so every answer occurs exactly 96 times.",
        "You can also read across. Every nonzero row contains each nonzero answer once, since taking the inverse of each denominator and then multiplying by the row number permutes the nonzero residues. Row 0 contains only zeros.",
        "Follow the 49s across all 96 columns. How does their path compare with the 1s, which lie on the diagonal where row and column agree? Pick a column to see which two rows carry the marks.",
      ],
      divisionTrace: true,
      closingParagraphs: [
        "The 49s jump by 49 rows from one column to the next, wrapping at 97. Now follow every other column. Two steps add 98, so you move down a single row. That is where the two diagonal bands of 49s come from.",
      ],
    },
  ],
};
