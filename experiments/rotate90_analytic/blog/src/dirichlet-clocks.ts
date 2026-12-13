import type { Article } from "./articles.ts";

export const dirichletClocks: Article = {
  id: "capri-micro-dirichlet-clocks",
  title: "Capri-Micro divides with Dirichlet clocks (WIP)",
  lead: "Train a one-block network on half of the table a / b mod 97 and it fills in the other half. How can it answer 68 / 52 when it never saw that pair? The answer runs through waves that Dirichlet built in 1837 to study prime numbers.",
  topic: "experiments",
  createdAt: "2026-12-13T19:39:52Z",
  updatedAt: "2026-12-13T19:39:52Z",
  minutes: 30,
  sections: [
    {
      title: "TL;DR",
      paragraphs: [
        "Capri-Micro, one block of width 128, is trained with plain Adam on a random half of the 9,312 cells of a / b mod 97. On each of the 10 seeds we ran, it reaches a stretch of 1,000 epochs in which it answers every cell of the other half. Inside, its hidden units respond to Dirichlet characters, waves over the discrete logarithm, and their votes add up to a clock that strikes at the answer. Every unseen answer is a quotient the model has already seen, on other pairs.",
        "Two working hypotheses are supported by these runs but not proved. H1: the held-out loss goes to 0; once it is below log 2 / 4,656 ≈ 1.5 × 10⁻⁴, a one-line bound keeps every held-out answer right. H2: the hidden units learn exactly this basis.",
      ],
    },
    {
      title: "Half of a table, hidden",
      paragraphs: [
        "Here is a table of 9,312 cells. Row a runs from 0 to 96, column b from 1 to 96, and the cell holds the quotient a / b mod 97: the number q from 0 to 96 with b × q ≡ a (mod 97). Shuffle the cells, hide half of them, and train a small network on the visible half. Then ask it about the hidden half.",
        "The network in this note is Capri-Micro with a single block. On ten random seeds, each with its own random half, it learned to answer every hidden cell.",
        "Before reading on, think about what that takes. Say the cell (68, 52) is hidden. Its answer is 61, since 52 × 61 = 3,172 = 32 × 97 + 68. The network never saw 68 divided by 52. What could the visible cells have taught it about this pair?",
        "The answer we found runs through a piece of nineteenth-century number theory: waves that Peter Gustav Lejeune Dirichlet built to study prime numbers. We will build them from scratch. All it takes is the complex exponential and the idea of an average, the kind you compute with an integral.",
        "How the table itself is built, and why each cell has exactly one answer, is the subject of an earlier note.",
      ],
      relatedArticle: "modular-division-mod-97",
    },
    {
      title: "What does a shift do to a wave?",
      paragraphs: [
        "Start on a circle. The function exp(iθ) = cos θ + i sin θ is the point at angle θ on the unit circle of the complex plane: an arrow from 0 that turns once as θ runs from 0 to 2π. For a whole number k, the function exp(ikθ) turns k times as fast. Call it the wave of frequency k.",
        "Now shift the wave by an angle φ, so that θ becomes θ + φ. Before reading on, predict how exp(ik(θ + φ)) compares with exp(ikθ).",
        "It is exp(ikφ) · exp(ikθ): the old wave times one fixed number. Every arrow of the wave has turned by the same angle kφ, and that is all. A shift scrambles the values of most functions, but a wave comes through intact, only turned.",
        "Here is a bit of jargon. When an operation only multiplies a function by a number, the function is called an eigenfunction of the operation, from the German eigen, “own”. Each wave is an eigenfunction of every shift at once.",
        "The second fact is about overlap. To measure what two functions f and g on the circle have in common, average f times the complex conjugate of g over one turn: (1/2π) ∫ f(θ) ḡ(θ) dθ, with θ from 0 to 2π. The bar means the complex conjugate, the mirror image across the real axis, which turns an arrow back by its own angle. Pause here and compute the overlap of the waves of frequency 1 and 2.",
        "The integrand is exp(iθ) · exp(−2iθ) = exp(−iθ), an arrow that turns once, backwards. Its antiderivative i·exp(−iθ) takes the same value at θ = 0 and at θ = 2π, so the integral is 0. The same happens for any two different frequencies k and m: the integrand exp(i(k − m)θ) turns a whole number of times and averages to 0. For k = m the integrand is 1, and so is the average. Waves with this property are called orthogonal, the word for perpendicular vectors, whose dot product is 0.",
        "These two facts are why Fourier analysis builds functions out of waves. The overlap of a function with the wave of frequency k says how much of that wave the function contains, and shifting the function only turns each of those amounts.",
      ],
    },
    {
      title: "What if the circle has only 96 points?",
      paragraphs: [
        "Our numbers will come in a circle of 96, not a continuum. So keep only the 96 equally spaced angles θ = 2πt/96, for t = 0, 1, …, 95. The wave of frequency k becomes exp(2πi·kt/96), an arrow that turns by k/96 of a full turn at each step, and the integral over the circle becomes the average over the 96 points.",
        "A shift is now a step along the points, t → t + s, counted around the circle, so that 95 + 1 lands back on 0. This is addition modulo 96. It still only turns each wave: exp(2πi·k(t + s)/96) = exp(2πi·ks/96) · exp(2πi·kt/96).",
        "Does orthogonality survive? The overlap of the waves k and m is now the average of exp(2πi·(k − m)t/96) over the 96 points, and that is itself a wave, of frequency k − m. So the question is what one wave averages to. Guess the answer for frequency 1 before you play Figure 1.",
      ],
      dirichlet: "roots",
      closingParagraphs: [
        "Laid tip to tail, the 96 arrows of frequency 1 each turn 1/96 further than the one before. Together they trace a regular polygon with 96 sides and arrive back where they began, so their sum is exactly 0. Frequency 3 goes around a polygon of 32 sides three times, and frequency 32 points in only three directions, 32 times each, yet both come back to 0 as well. Only frequency 0, an arrow that never turns, walks off in a straight line: its 96 arrows sum to 96, and their average is 1.",
        "Here is why, for every frequency k from 1 to 95. Turn all the arrows by one more step, exp(2πi·k/96). Arrow t becomes arrow t + 1 and the last becomes the first, so the sum S of all 96 does not change: exp(2πi·k/96) · S = S. A turn by less than a full turn moves every point except the origin, so S = 0.",
        "So on 96 points the waves k = 0, 1, …, 95 are still orthogonal: each has overlap 1 with itself and 0 with every other. Orthogonal functions are independent: none of them can be built out of the others. There are as many of these as there are points, so every function on the points is a sum of waves, in exactly one way: f(t) = Σₖ cₖ exp(2πi·kt/96). To find the amount cₖ, take the overlap of f with wave k; orthogonality wipes out every other term. This is the discrete Fourier transform.",
        "Waves on 96 points are the natural coordinates for addition modulo 96. Division modulo 97 does not look like addition at all. Or does it?",
      ],
    },
  ],
};
