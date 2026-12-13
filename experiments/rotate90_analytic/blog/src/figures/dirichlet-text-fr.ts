import { frenchSpacing, mapStrings, nbsp, numbers } from "../i18n.ts";
import type { DirichletText } from "./dirichlet-text.ts";

/** The French figure texts, written with plain spaces; `frenchSpacing` puts in the no-break ones. */

const n = numbers("fr");
/** The plural ending after a count: none for 0 and 1. */
const s = (count: number) => (count > 1 ? "s" : "");
const list = (values: readonly number[]) => values.map((x) => n.fixed(x)).join(" ; ");
const threshold = `ln${nbsp}2${nbsp}/${nbsp}${n.int(4656)}`;

export const dirichletTextFr: DirichletText = mapStrings<DirichletText>(
  {
    numbers: n,
    play: "Lecture",
    pause: "Pause",
    order: "Ordre",
    natural: "Naturel",
    byLogarithm: "Selon le logarithme",
    roots: {
      caption: "Figure 1. Les 96 flèches d’une onde, exp(2πi·kt/96) pour t = 0, …, 95, mises bout à bout",
      circleLabel: (laid, visited) => `Les 96 points du cercle unité ; les flèches posées jusqu’ici (${laid}) pointent vers ${visited} d’entre eux`,
      circle: "Chaque flèche depuis 0",
      chainLabel: (laid, end) => `Les premières flèches (${laid}) bout à bout ; elles finissent en ${end}`,
      chain: "Les mêmes flèches bout à bout",
      frequency: "Fréquence k",
      laid: (laid, total) => `Flèches posées : ${laid} sur ${total}`,
      sum: (laid, sum) => `Somme des flèches posées (${laid}) : ${sum}`,
      average: (average) => ` · moyenne sur les 96 : ${average}`,
    },
    walk: {
      caption: "Figure 2. Multiplier par 5 encore et encore, modulo 97, avec les restes dans leur ordre naturel ou placés selon leur logarithme",
      label: (byLog, steps) => `Les restes de 1 à 96 sur un cercle, ${byLog ? "placés selon leur logarithme" : "dans l’ordre naturel"} ; pas de la marche tracés comme des cordes : ${steps}`,
      group: "Ordre des restes",
      steps: (steps, total) => `Pas : ${steps} sur ${total}`,
      start: "5⁰ = 1, donc log 1 = 0",
      back: "5⁹⁶ ≡ 1 (mod 97) : retour au départ après avoir visité les 96 restes",
      step: (power, reached, steps) => `5${power} ≡ ${reached} (mod 97), donc log ${reached} = ${steps}`,
    },
    characters: {
      caption: "Figure 3. Le caractère χₖ en a, en b et en a / b : diviser fait tourner la flèche de a en arrière de l’angle de b",
      label: (k, a, b, q, notches) => `À la fréquence ${k}, la flèche de ${a} est au cran ${notches.a}, celle de ${b} au cran ${notches.b}, et celle de ${a} / ${b} = ${q} au cran ${notches.q}`,
      frequency: (k) => `Fréquence k : ${k}`,
      notches: (chi, a, b, q, notches) => `${chi}(${a}) au cran ${notches.a}, ${chi}(${b}) au cran ${notches.b} ; ${notches.a} − ${notches.b} ≡ ${notches.q} (mod 96), le cran de ${chi}(${q}), et ${a} / ${b} = ${q}.`,
      candidates: (chi, a, b, count, shown) => `${chi}(${a} / (${b} q)) = 1 pour ${count === 1 ? "un seul candidat q : " : `${count} candidats q : `}${shown}`,
    },
    clock: {
      caption: "Figure 4. L’horloge f(d) = Σ cos(2π·k·d/96) sur les fréquences choisies, chacune de poids 1, ou l’horloge entraînée de la graine 11 avec ses propres poids et phases. La réponse est le cran d = 0, en haut ; les barres pointent vers l’extérieur pour un score positif et vers l’intérieur pour un score négatif",
      empty: "Un cadran vide : aucune fréquence choisie",
      label: (trained, frequencies, readout) => `L’horloge ${trained ? "de la graine 11 après entraînement" : `sur ${frequencies} fréquence${s(frequencies)}`} : ${readout}`,
      answer: "réponse",
      presets: "Préréglages",
      presetNames: { seed11: "Graine 11", all: "Les 48", none: "Aucune" },
      trained: "Graine 11 entraînée",
      frequencies: "Fréquences k de 1 à 48",
      readout: (answer, rival, rivalScore, margin) => `f(0) = ${answer} · meilleur mauvais candidat d = ${rival} : ${rivalScore} · marge ${margin}`,
      choose: "Choisissez au moins une fréquence.",
    },
    neurons: {
      caption: "Figure 5. Un neurone de la graine 11 au fil de l’entraînement : u, v et w sur les 96 crans du logarithme (chacun mis à l’échelle de sa propre valeur maximale), leur puissance aux fréquences 1 à 48, et la phase φu − φv − φw à la fréquence dominante de u",
      panels: ["u(a) en fonction de log a", "v(b) en fonction de log b", "w(q) en fonction de log q"],
      power: (panel) => `Puissance de ${panel} par fréquence`,
      phase: "Phase φu − φv − φw",
      phaseLabel: "La différence de phase du neurone sous forme de flèche ; tournée vers la droite, elle signifie que le neurone vote pour la réponse",
      forAnswer: ["pour la", "réponse"],
      unit: "Neurone",
      epoch: "Époque",
      readout: (unit, epoch, ks, conc, k, align) => `Neurone ${unit} à l’époque ${n.int(epoch)} : fréquence dominante de u, v, w ${ks.join(", ")} · concentration ${list(conc)} · alignement cos(φu − φv − φw) à k = ${k} : ${n.fixed(align)}`,
      cohort: (conc, percent, align) => `Les 128 neurones à cette époque : concentration médiane ${list(conc)} · ${percent} % de la force dans les neurones dont u, v et w partagent une fréquence · alignement médian ${n.fixed(align)}`,
    },
    table: {
      caption: "Figure 6. Le tableau a / b mod 97, avec la moitié d’entraînement de la graine 11 en gris et, en couleur, les cases qui partagent la réponse de la case choisie, dans l’ordre naturel ou selon le logarithme. Cliquez sur une case pour la choisir.",
      label: (byLog, q) => `Le tableau de a / b mod 97, ${byLog ? "lignes et colonnes placées selon le logarithme" : "dans l’ordre naturel"} ; les cases de réponse ${q} sont mises en évidence`,
      column: (byLog) => (byLog ? "colonne b, selon log b →" : "colonne b →"),
      row: (byLog) => (byLog ? "← ligne a, selon log a" : "← ligne a"),
      group: "Ordre des lignes et des colonnes",
      numerator: "Numérateur a",
      denominator: "Dénominateur b",
      cell: (a, b, q, hidden) => `${a} / ${b} = ${q}, et la graine 11 ${hidden ? "n’a jamais vu cette case" : "s’est entraînée sur cette case"}.`,
      count: (count, q) => `${count} des 96 cases de réponse ${q} sont dans sa moitié d’entraînement.`,
      rowZero: "La ligne 0 n’a pas de logarithme et reste en haut : toutes ses réponses valent 0.",
      diagonal: (q, log) => `Selon le logarithme, elles tombent sur une seule diagonale : log a − log b ≡ log ${q} = ${log} (mod 96).`,
    },
    margins: {
      caption: "Figure 7. La case cachée la plus faible de chaque graine à son arrêt : l’avance que l’horloge donne à la réponse sur son rival le plus fort, puis ce que chacune des autres parties ajoute ou retire, jusqu’à la marge qui reste",
      parts: "Parties",
      partNames: ["horloge", "biais", "partie a", "partie b", "reste"],
      label: "Pour chacune des dix graines, l’horloge donne à la case cachée la plus faible une avance de 23 à 30 points, et les parties a, b et le reste en prennent tout sauf une marge comprise entre 0,02 et 2,5 ; le tableau ci-dessous donne les chiffres",
      lead: "avance de la réponse sur son rival le plus fort",
      margin: "marge",
      seed: (seed) => `Graine ${seed}`,
      bar: (seed, cell, answer, rival, part, value) => `Graine ${seed}, case ${cell}, réponse ${answer} contre ${rival} : ${part} ${value}`,
    },
    loss: {
      caption: `Figure 8. La perte sur la moitié cachée des dix graines en fonction de l’époque, les deux axes en échelle logarithmique, une graine au premier plan ; la ligne pointillée est ${threshold}, et la bande du bas marque les époques où une réponse est fausse dans l’une ou l’autre moitié`,
      label: (seed, readout) => `Perte sur la moitié cachée de la graine ${seed} en fonction de l’époque, les neuf autres graines en gris. ${readout}`,
      heldLoss: "perte sur la moitié cachée",
      epoch: "époque",
      threshold,
      stop: "arrêt",
      wrong: "erreurs",
      front: "Graine au premier plan",
      seed: "Graine",
      history: (seed, first, epochs, most, last, stop) =>
        `Graine ${seed} : toutes les réponses justes pour la première fois à l’époque ${n.int(first)}. Ensuite, des réponses fausses lors de ${epochs} époque${s(epochs)}, jamais plus de ${most} case${s(most)} à la fois, la dernière fois à l’époque ${n.int(last)} ; puis ${n.int(1000)} époques avec toutes les réponses justes, et l’arrêt à l’époque ${n.int(stop)}.`,
      wrongAgain: (continued, epochs, first, last, most) =>
        `Prolongée jusqu’à l’époque ${n.int(continued)} : de nouveau des erreurs lors de ${epochs} époque${s(epochs)}, de ${n.int(first)} à ${n.int(last)}, jamais plus de ${most} case${s(most)} cachée${s(most)} à la fois.`,
      allRight: (continued) => `Prolongée jusqu’à l’époque ${n.int(continued)}, avec toutes les réponses justes.`,
      below: (first, from, end) => `Perte sur la moitié cachée sous ${threshold} pour la première fois à l’époque ${n.int(first)}, et à chaque époque depuis l’époque ${n.int(from)} jusqu’à la fin, où elle vaut ${end}.`,
      end: (end, below, first) =>
        `Perte sur la moitié cachée à la fin : ${end}, ${below ? "sous" : "au-dessus de"} ${threshold}${first !== null ? `, seuil sous lequel elle est passée pour la première fois à l’époque ${n.int(first)}` : ""}.`,
    },
  },
  frenchSpacing,
);
