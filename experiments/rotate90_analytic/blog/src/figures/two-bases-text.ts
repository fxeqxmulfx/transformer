/** The words of the two-bases note's figures. */
const percent = (x: number, digits = 1) => `${(100 * x).toFixed(digits)}%`;

export const twoBasesText = {
  en: {
    percent,
    spectra: {
      caption:
        "Figure 1. One basis function written in the other basis. Choose an additive wave ψₘ or a Dirichlet character χₖ and its frequency; the bars give the share of its power held by each of the 97 waves (left) and each of the 96 characters (right).",
      kind: "Function",
      wave: "Wave ψₘ",
      character: "Character χₖ",
      frequency: (k: number) => `Frequency ${k}`,
      inWaves: "In the 97 waves ψ₀, …, ψ₉₆",
      inCharacters: "In the 96 characters χ₀, …, χ₉₅",
      label: (name: string, basis: string) => `The power of ${name} ${basis}`,
      name: (kind: "wave" | "character", k: number) => (kind === "wave" ? `ψ${subscript(k)}` : `χ${subscript(k)}`),
      readout: (name: string, waves: string, characters: string) => `${name}: ${waves}; ${characters}.`,
      single: (basis: string) => `all of its power in one ${basis}`,
      spread: (count: number, basis: string, share: string, rest: string) => `${count} ${basis} with ${share} each${rest}`,
      restZero: (name: string) => `, and none in ${name}`,
      restTrivial: (name: string, share: string) => `, and ${share} in ${name}`,
      waves: "waves",
      characters: "characters",
      oneWave: "wave",
      oneCharacter: "character",
    },
    route: {
      caption:
        "Figure 2. How the quotient x = a / b reaches each seed's scores: the share of the scores' mean square that each character of x carries (left) and each additive wave of x (right), each frequency with its mirror. Both panels write the same dependence on x, so each adds up to nearly the same total; the characters leave out x = 0.",
      seed: "Seed",
      inCharacters: "Characters χₖ of x, k = 1, …, 48",
      inWaves: "Waves ψₘ of x, m = 1, …, 48",
      label: (seed: number, basis: string) => `Seed ${seed}: the scores' shares by the ${basis} of x`,
      readout: (seed: number, characters: string, waves: string, best: string) =>
        `Seed ${seed}: the scores depend on x by ${characters} of their mean square written in characters, ${waves} in waves; the largest bars are ${best}.`,
    },
    units: {
      caption:
        "Figure 3. The 128 units of the last feed-forward layer, one dot each. Across: the share of the unit's input, averaged over x, that lies in its best single wave or character of c. Up: the same for x, averaged over c. A dot is dark when a character holds more of x than any wave does, warm when a wave does; the larger the unit's share of the rest, the larger the dot. The dashed lines mark where a random function falls on average.",
      seed: "Seed",
      label: (seed: number) => `Seed ${seed}: the units of the last feed-forward layer, by how simple their inputs are in x and in c`,
      across: "Across: c. Up: x. Each the share of the unit's input in its best single wave or character",
      random: "random",
      readout: (seed: number, additive: string, x: string, basis: string, c: string) =>
        `Seed ${seed}: ${additive} of the variance of the units' input is a function of x plus a function of c. The median unit holds ${x} of its dependence on x in one ${basis}, and ${c} of its dependence on c in one wave or character.`,
    },
  },
} as const;

/** `n` in subscript digits. */
export function subscript(n: number) {
  return String(n).replace(/\d/g, (d) => "₀₁₂₃₄₅₆₇₈₉"[Number(d)]);
}
