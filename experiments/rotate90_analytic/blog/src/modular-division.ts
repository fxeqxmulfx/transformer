import type { Article } from "./articles.ts";

export const modularDivision: Article = {
  id: "modular-division-mod-97",
  title: "a / b mod 97 = q",
  lead: "Double a whole number and ask for a remainder of 1. That puzzle opens up a table of 9,312 answers.",
  topic: "methods",
  createdAt: "2026-12-01T21:17:25Z",
  updatedAt: "2026-12-02T08:53:35Z",
  minutes: 4,
  sections: [
    {
      title: "What goes in row 1, column 2?",
      paragraphs: [
        "Pick a whole number from 0 to 96. Double it. Can you make the remainder after division by 97 equal to 1? The product could be 1 or 98 within this range. The even one is 98, so the number you want is 49.",
        "Put 49 in row 1, column 2. The row tells us the remainder we want, the column tells us what to multiply by, and the cell holds the number that makes it work. Try row 3 in the same column. What would you add to 49 to make the doubled value rise by 2?",
      ],
      divisionTable: true,
      closingParagraphs: [
        "One more gives 50. Doubling it gives 100, which is 3 past 97. The table writes this as 3 / 2 mod 97 = 50. The equation bq ≡ a (mod 97) describes that check. Multiply the denominator b by the answer q and keep the remainder to get the numerator a.",
      ],
    },
    {
      title: "Why does each cell get one answer?",
      paragraphs: [
        "Pick column 3 and imagine multiplying each candidate by 3, then keeping its remainder. Could two different candidates land on the same remainder? If they did, three times their difference would be a multiple of 97. Since 97 is prime and 3 shares no factor with it, the difference itself would have to be a multiple of 97. Two distinct numbers from 0 to 96 are too close together for that.",
        "The same argument works for every column from 1 to 96. The 97 candidates land on 97 different remainders, so each remainder gets exactly one candidate. The candidate that lands on 1 is called the multiplicative inverse, written b⁻¹ for column b. In column 2 it is 49. Multiplying that candidate by the desired remainder a gives the general rule q = a · b⁻¹ mod 97. Take a times the inverse of b, then keep the remainder.",
        "Column 0 would behave differently. Multiplying by zero always lands on zero, which gives all 97 candidates to row 0 and zero candidates to every other row. The usable table therefore has 97 rows and 96 columns, or 9,312 cells.",
        "What would it take to check every one of those cells? For each row a and column b, try all 97 candidates q. Count a match whenever q × b leaves remainder a. The JavaScript prints ok if every cell gets exactly one match.",
      ],
      divisionProof: true,
    },
    {
      title: "Why does column 2 zigzag?",
      paragraphs: [
        "Read the first four entries in column 2. They are 0, 49, 1, 50. Try predicting the fifth. Every step adds 49 and keeps the remainder, so after 50 comes 2. Each column has its own fixed modular step, the inverse of its denominator.",
        "The table is discrete. We can compare slopes using the ordinary integer order of the rows and entries. Going from 0 to 49 is a rise of 49. Going from 49 to 1 is a fall of 48. Subtract the first change from the second and you get −97, the second difference shown by the table at row 1. That is the same as adding the two neighbors and subtracting twice the middle value, 0 + 1 − 2 × 49. At row 2 the second difference is +97.",
        "A discretely convex column would have slopes that stay level or increase, so all its second differences would be nonnegative. A concave column would have nonpositive second differences. Column 2 displays both signs in successive rows, which rules out both properties for the table on this integer grid.",
      ],
    },
    {
      title: "Follow all the cells that say 49",
      paragraphs: [
        "Start again at row 1, column 2. Now double both coordinates to get row 2, column 4. What happens to the answer? Four times 49 is 196, which is 2 past twice 97. The cell still says 49.",
        "There is one such cell in every column. If you want the answer q in column b, choose the row given by the remainder of b × q. There are 96 columns, so every answer occurs exactly 96 times. Multiplying both coordinates by any nonzero residue preserves the answer for the same reason doubling did. It multiplies both sides of the equation bq ≡ a by the same number.",
        "You can also read across. Every nonzero row contains each nonzero answer once, since taking the inverse of each denominator and then multiplying by the row number permutes the nonzero residues. Row 0 contains only zeros.",
        "Try tracing a different answer, such as 1. Its cells form the diagonal where row and column agree. The 49s wrap around the table, following the same multiplication rule one column at a time.",
      ],
    },
  ],
};
