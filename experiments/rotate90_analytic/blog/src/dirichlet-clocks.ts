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
    {
      title: "What are the waves of multiplication?",
      paragraphs: [
        "Division undoes multiplication, so the waves we want should come through multiplication the way exp(ikθ) comes through a shift: multiplying the input should only turn them. On the positive real numbers you already know the tool for this. The natural logarithm turns multiplication into addition, ln(xy) = ln x + ln y.",
        "So read a wave through the logarithm: w(x) = exp(iω ln x), an arrow that turns as ln x grows, at a rate set by the real number ω. Before reading on, work out what happens to w when x is multiplied by a constant c.",
        "w(cx) = exp(iω(ln c + ln x)) = exp(iω ln c) · w(x). Multiplying the input by c only turns the arrow, by the angle ω ln c. These are the waves of multiplication, and they are nothing new: Fourier waves, read through the logarithm. (Analysts know this change of variables as the Mellin transform; we will not need it.)",
        "Our numbers are the remainders 1, …, 96, multiplied modulo 97. To copy the trick, we need a logarithm for them: some way to turn multiplying remainders into adding numbers.",
      ],
    },
    {
      title: "Is there a logarithm for remainders?",
      paragraphs: [
        "Start at 1 and keep multiplying by 5, keeping only the remainder after division by 97: 1, 5, 25, then 125, which leaves 28, then 140, which leaves 43, then 215, which leaves 21. The walk goes on 8, 40, 6, 30. What comes after 30?",
        "5 × 30 = 150, which leaves 53. Keep going and something remarkable happens: the walk visits every remainder from 1 to 96 exactly once, and only at step 96 does it return to 1. Not every starting number does this. The powers of 2 return to 1 after 48 steps, and so do the powers of 3, each having visited only half of the remainders; the powers of 4 return after 24. A number whose powers visit every nonzero remainder is called a primitive root, and 5 is the smallest primitive root modulo 97.",
        "So every remainder a has a step number, the n with 5ⁿ ≡ a (mod 97). Call it the discrete logarithm of a and write it log a: log 1 = 0, log 5 = 1, log 25 = 2, log 28 = 3. Now test the property that made ln useful, on the smallest case we have. 5 × 25 = 125 ≡ 28, and log 5 + log 25 = 1 + 2 = 3 = log 28.",
        "It holds in general, with one twist. If 5ⁿ ≡ a and 5ᵐ ≡ b, then ab ≡ 5ⁿ⁺ᵐ, so log(ab) = log a + log b, where the sum is counted modulo 96: the step numbers go around a circle of 96, because 5⁹⁶ ≡ 1 brings the walk back to its start. The remainder 0 has no logarithm, since no power of 5 is 0. Row 0 of the table, where every answer is 0, will get its own remark later.",
        "Figure 2 draws the walk. The remainders sit around a circle, first in their natural order, 1 to 96 counterclockwise from the right, like the hours on a clock face run backwards. Before you switch the order, guess what the walk will look like when each remainder is placed by its logarithm instead.",
      ],
      dirichlet: "walk",
      closingParagraphs: [
        "In the natural order the walk is a tangle of chords: multiplying by 5 throws you across the circle with no visible rule. Placed by their logarithm, the same remainders line up so that every multiplication by 5 is a step of one notch, and the tangle unwinds into a polygon.",
        "Multiplying by any remainder c is then a turn by log c notches, the same turn wherever you start. Multiplication modulo 97 has become rotation of a circle of 96 notches, which is addition modulo 96. Division is turning back: log(a/b) = log a − log b. For example, log 28 − log 5 = 3 − 1 = 2 = log 25, and indeed 28 / 5 = 25, since 5 × 25 = 125 ≡ 28.",
        "And a circle of 96 notches is exactly where the waves of Figure 1 live.",
      ],
    },
    {
      title: "What does a wave look like on the remainders?",
      paragraphs: [
        "Put the two ideas together. Figure 1 has waves on a circle of 96 notches, and Figure 2 puts every remainder on such a circle, at notch log a. So read the wave of frequency k at the notch of a: χₖ(a) = exp(2πi · k · log a / 96). Read it as: find the notch of a, go around k times as fast, and point an arrow there. (χ is the Greek letter chi.)",
        "You have met one of these already. For k = 1 the arrow χ₁(a) points at the place of a in the logarithmic order of Figure 2.",
        "Numbers first. χ₁(5) is 1/96 of a turn, χ₁(25) is 2/96 of a turn and χ₁(28) is 3/96 of a turn. Multiplying two arrows of length 1 adds their angles, so χ₁(5) · χ₁(25) is 3/96 of a turn. It equals χ₁(28), and 28 is 5 × 25 mod 97.",
        "That is the first property, and it holds at every frequency: χₖ(ab) = χₖ(a) · χₖ(b), because the logarithm turns the product into a sum of notches and the wave turns a sum of angles into a product of arrows. It is the remainder version of w(cx) = w(c) · w(x) for the waves exp(iω ln x). Multiplying the input only turns the arrow.",
        "The second and third properties come straight from Figure 1. As a runs over the 96 remainders, log a runs over all 96 notches, so the overlap (1/96) Σₐ χₖ(a) χ̄ₘ(a) is the average of the wave of frequency k − m over the 96 points: 1 if k = m and 0 otherwise. And 96 orthogonal functions on 96 remainders form a basis, so every function of a nonzero remainder is a sum of the χₖ in exactly one way.",
        "Functions with these properties are called Dirichlet characters. Dirichlet introduced them in 1837 to prove that an arithmetic progression a, a + m, a + 2m, …, whose first term and step share no common factor, contains infinitely many primes. We will call the 96 characters modulo 97 the Dirichlet basis. Choosing 5 was a convenience: another primitive root numbers the notches differently, but it yields the same 96 characters, only under different values of k.",
        "One character deserves a second look. χ₄₈(a) = exp(πi · log a) = (−1)^(log a) is +1 when log a is even and −1 when it is odd. The remainders with an even logarithm are exactly the squares modulo 97, because 5^(2j) = (5^j)², so χ₄₈ answers the question “is a a square modulo 97?” Number theorists know it as the Legendre symbol.",
      ],
    },
    {
      title: "What does division do to the arrows?",
      paragraphs: [
        "Here is why characters suit our problem. Before reading on, write χₖ(a/b) in terms of χₖ(a) and χₖ(b).",
        "Since b × (a/b) ≡ a, the first property gives χₖ(b) · χₖ(a/b) = χₖ(a). So χₖ(a/b) = χₖ(a) / χₖ(b) = χₖ(a) · χ̄ₖ(b): take the arrow of a and turn it back by the angle of the arrow of b. (Dividing by an arrow of length 1 is the same as multiplying by its conjugate.) In Figure 3, pick a and b and watch the three arrows. Change k and they all spin, but the rule holds at every frequency.",
      ],
      dirichlet: "characters",
      closingParagraphs: [
        "For the hidden cell (68, 52) at k = 1, the arrow of 68 sits at 61 notches and the arrow of 52 at 93. Turning back gives 61 − 93 = −32, which is 64 notches around the circle, and the remainder at notch 64 is 61, the answer.",
        "Now turn the question around, the way a network meets it. It is given a and b and has to find q. For each candidate q, look at the arrow χₖ(a/(bq)) = χₖ(a) · χ̄ₖ(b) · χ̄ₖ(q). At the answer this arrow points straight at 1, at every frequency. Is that enough to pick out the answer?",
        "At k = 1 it is, in principle: χ₁ gives every remainder its own notch, so only the answer points at 1. But the runner-up is one notch away, where the real part is cos(2π/96) ≈ 0.998, hardly different. At k = 12 the arrow points at 1 for twelve candidates at once, because the wave of frequency 12 comes around every 8 notches. Pause: at k = 48, how many candidates point at 1?",
        "Forty-eight. χ₄₈ only knows whether a/(bq) is a square. No single character settles the question cleanly. Each one is a hint, and the next step is to combine them.",
      ],
    },
    {
      title: "How do you combine the hints?",
      paragraphs: [
        "Let every candidate q get a score, and let the answer be the candidate with the highest score. Each character offers a score of its own, the real part of its arrow: Re χₖ(a/(bq)) = cos(2π · k · d / 96). Here d = log a − log b − log q, counted modulo 96, is the number of notches between the candidate and the answer. At the answer d = 0 and the score is cos 0 = 1, as high as a cosine goes.",
        "To combine the hints, add them up, each with a weight: f(d) = Σₖ wₖ cos(2π · k · d / 96). Every term peaks at d = 0, so the sum does too. The question is by how much. Here is a piece of jargon we will use all the way through: the margin is f(0) − max f(d), the score of the answer minus the best score of a wrong candidate, d ≠ 0. A positive margin means the right answer wins, and the larger the margin, the more noise it can absorb.",
        "Two simplifications are hiding in that formula. The frequencies run only from 1 to 48, because χ₉₆₋ₖ is the mirror image of χₖ and has the same real part, while k = 0 adds the same constant to every candidate and never changes the winner. And every term is a plain cosine. A general function of d would also allow shifted waves, cos(2π · k · d / 96 + φₖ) with a phase φₖ; in the trained networks of this note the phases of all the main frequencies are within 0.05 radians of 0, so we leave them out.",
        "Before you open Figure 4, estimate the margin of k = 1 on its own, and of k = 12 on its own.",
      ],
      dirichlet: "clock",
      closingParagraphs: [
        "On its own, k = 1 has a margin of 1 − cos(2π/96) ≈ 0.002: the answer barely beats its neighbours. On its own, k = 12 has none, because every eighth notch ties with the answer. Each frequency is blind in its own way, but they are blind in different places. Switch on more of them and the bar at d = 0 grows by 1 with every frequency, while the wrong candidates’ scores partly cancel. With all 48 at weight 1, the answer scores 48 and every wrong candidate scores 0 or −1, a margin of 48.",
        "A few frequencies already do well. The preset “Seed 11” switches on 7, 12, 22, 23, 39, 43, 45, 47 and 48, the frequencies that one of our trained networks ended up using, as we will see. At equal weights they give a margin of 6.20 out of a possible 9.",
        "We will call such a sum a clock, after the way Figure 4 draws it: a dial of 96 notches that strikes at the answer.",
        "Notice what we never had to assume. Suppose some machine scores the candidates, and its score depends on a, b and q only through a/(bq). Then its score is a function of the single notch number d, and every function on 96 notches is a sum of waves in exactly one way. So the scores of anything that divides this way form a clock in the Dirichlet basis, automatically. All the freedom is in the weights and phases. That is a statement about outputs only: it says nothing about how a network computes its scores inside. That is where we go next.",
      ],
    },
  ],
};
