import type { Article } from "./articles.ts";
import { aboveSpan, answer61, answerSpan, concSpan, crossed, early, end, heldLift, late23, main, mains, marginSpan, rowZero, mostWrong, partSpan, seed23, seedOf, start, stop, takeSpan, traced, trainMarginSpan, weakest } from "./dirichlet-facts.ts";
import { runs } from "./dirichlet-runs.ts";
import { lapses } from "./figures/dirichlet-loss.ts";
import { frenchSpacing, mapStrings, nbsp, numbers } from "./i18n.ts";

/**
 * The French translation of the Dirichlet-clocks note (`dirichlet-clocks.ts`), written with
 * plain spaces; `frenchSpacing` puts in the no-break ones before : ; ? ! % and inside « ».
 */

const { fixed, int, plus, scientific } = numbers("fr");
const two = (x: number) => fixed(x);
const range = (values: readonly number[]) => `de ${two(Math.min(...values))} à ${two(Math.max(...values))}`;
const between = (values: readonly number[]) => `entre ${two(Math.min(...values))} et ${two(Math.max(...values))}`;
/** The plural ending after a count: none for 0 and 1. */
const s = (n: number) => (n > 1 ? "s" : "");
const percent = (x: number) => `${Math.round(100 * x)} %`;
const THRESHOLD = `ln${nbsp}2${nbsp}/${nbsp}${int(4656)}`;
const BETA = `β = (${fixed(0.9, 1)} ; ${fixed(0.98)})`;
const LIFTS = `Sur les cases d’entraînement, elles aident. Mesurez le relèvement que chaque partie apporte à la réponse : la valeur de la partie sur la réponse, qui dit de combien elle élève la réponse au-dessus d’un candidat moyen, puisque chaque partie a une moyenne nulle sur les candidats d’une case. Pour la graine 11, en moyenne sur ses cases d’entraînement, les parties a, b et le reste relèvent la réponse de ${traced.lift.train.map((x) => plus(x)).join(" ; ")}. En moyenne sur ses cases cachées, de ${traced.lift.held.map((x) => plus(x)).join(" ; ")}. Les mêmes nombres, au signe près. Est-ce une coïncidence ?`;
const BILL = `Très peu. L’avance de l’horloge sur ces cases va ${range(partSpan(0))}, et les parties a, b et le reste en prennent presque tout : la marge restante va de ${two(marginSpan[0])} sur la graine ${seedOf((m) => Math.min(...m))} à ${two(marginSpan[1])} sur la graine ${seedOf((m) => Math.max(...m))}. Les plus grosses bouchées viennent du reste, qui prend ${range(takeSpan(4))}, et de la partie a, ${range(takeSpan(2))} ; la partie b prend ${range(takeSpan(3))}, et le biais déplace la marge d’une quantité comprise ${between(partSpan(1))}. Comparez avec la moitié d’entraînement, dont la plus petite marge va ${range(trainMarginSpan)} selon les graines. Les mêmes parties qui portent si loin les réponses d’entraînement coûtent presque tout aux réponses cachées les plus faibles.`;
const SEED_23 = `La graine 23 s’est arrêtée à l’époque ${int(seed23.stop)} avec la plus petite marge cachée des dix, ${two(seed23.weakest.margin)} (figure 7). Pendant ses ${int(1000)} époques suivantes, une réponse cachée est redevenue fausse, lors de ${late23.epochs} époque${s(late23.epochs)} entre ${int(late23.first!)} et ${int(late23.last!)}, jamais plus d’une case à la fois, tandis que toutes les réponses d’entraînement restaient justes. Sa perte sur la moitié cachée a fini à ${scientific(end(seed23))}, ${fixed(end(seed23) / runs.certificate, 1)} fois le seuil : le certificat n’a donc jamais rien promis. La graine 31, prolongée de la même façon, n’a fait aucune erreur.`;
const CROSSED = `Trois graines ont franchi la ligne et sont restées en dessous jusqu’à la fin de leurs entraînements : ${crossed
  .map((run) => `la graine ${run.seed} à partir de l’époque ${int(run.curve.belowFrom!)}${run.continued > run.stop ? ", dans son prolongement" : ""} (pour la première fois en dessous à l’époque ${int(run.curve.firstBelow!)})`)
  .reduce((text, item, i, all) => (i === 0 ? item : `${text}${i === all.length - 1 ? " et " : ", "}${item}`), "")}. À chacune de ces époques, toutes les réponses cachées de ces graines étaient justes, et le certificat le dit sans regarder une seule case. Les sept autres ont fini au-dessus de la ligne, entre ${scientific(aboveSpan[0])} et ${scientific(aboveSpan[1])}.`;
const H1 = `Voici donc la première hypothèse de travail de cette note. H1 : avec cette recette, un bloc de largeur 128 entraîné par Adam au taux d’apprentissage ${fixed(0.001, 3)} avec ${BETA} et ε = 10⁻⁸, la perte sur la moitié cachée finit par passer sous ${THRESHOLD} et y reste pour de bon, si bien qu’à partir de là chaque réponse cachée est juste. Elle ne peut pas descendre jusqu’à 0 : chaque vecteur normalisé a une longueur d’au plus √128, donc aucun score ne dépasse (2 + 1/√2) · 128 ≈ 346 en valeur absolue, et la perte de chaque case reste au-dessus d’environ 10⁻²⁹⁹. C’est la ligne qui compte. Trois des dix graines sont passées sous la ligne et y sont restées jusqu’à la fin de leurs entraînements, et après sa première époque avec toutes les réponses justes, aucune graine n’a jamais eu plus de ${mostWrong} case${s(mostWrong)} fausse${s(mostWrong)} à la fois. La graine 23 montre ce que H1 ajouterait à notre règle d’arrêt : ${int(1000)} époques justes, à elles seules, ne promettent rien. Nous n’avons pas démontré H1, et la figure 7 montre pourquoi elle n’a rien d’évident : l’entraînement continue de façonner les parties qui coûtent aux cases cachées, et il ne voit jamais ce qu’elles coûtent.`;
const HOLD_TABLE = {
  caption: `Comment chaque graine a tenu ses réponses : la première époque avec toutes les réponses justes ; les époques avec une réponse fausse après elle, le plus grand nombre de cases fausses à la fois et la dernière de ces époques ; l’arrêt, ${int(1000)} époques plus tard ; la dernière époque entraînée, au-delà de l’arrêt pour les graines 23 et 31 ; la perte sur la moitié cachée à ce moment ; et l’époque à partir de laquelle elle est restée sous ${THRESHOLD}.`,
  headings: ["Graine", "Première fois tout juste", "Époques fausses ensuite", "Plus de cases fausses à la fois", "Dernière erreur avant l’arrêt", "Arrêt", "Fin de l’entraînement", "Perte cachée à la fin", `Sous ${THRESHOLD} à partir de`],
  rows: runs.seeds.map((run) => {
    const { before, after } = lapses(run);
    return [
      String(run.seed),
      int(run.firstFull),
      after.epochs ? `${before.epochs} + ${after.epochs} après l’arrêt` : String(before.epochs),
      String(Math.max(before.most, after.most)),
      int(run.lastMiss),
      int(run.stop),
      int(run.continued),
      scientific(end(run)),
      run.curve.belowFrom === null ? "—" : int(run.curve.belowFrom),
    ];
  }),
};
const MARGIN_TABLE = {
  caption: "La case cachée la plus faible de chaque graine à son arrêt, a ≠ 0 : sa réponse et son rival le plus fort, les cinq parties de sa marge, la marge, et, pour comparaison, la plus petite marge sur les cases d’entraînement.",
  headings: ["Graine", "Case", "Réponse / rival", "Horloge", "Biais", "Partie a", "Partie b", "Reste", "Marge", "Plus petite marge d’entraînement"],
  rows: runs.seeds.map((run) => [
    String(run.seed),
    `(${run.weakest.a}, ${run.weakest.b})`,
    `${run.weakest.label} / ${run.weakest.rival}`,
    ...run.weakest.parts.map(two),
    two(run.weakest.margin),
    two(run.minMargin.train),
  ]),
};

const TRAINED_CLOCK = `Le bouton « Graine 11 entraînée » montre l’horloge qu’un réseau entraîné calcule réellement. Pour l’obtenir, prenez les scores du réseau sur les cases où a ≠ 0, retranchez de chacun le score moyen de sa case, et faites la moyenne sur toutes les cases où le candidat se trouve au même nombre de crans d de la réponse. Il reste une fonction du seul d. Ses poids sont loin d’être égaux, mais ses fréquences principales sont les neuf mêmes, ses phases sont à moins de ${fixed(0.01)} radian de 0, et sa marge vaut ${fixed(traced.clock.margin, 1)}.`;
const TRACED_STORY = `À l’époque 0, les neurones ne sont que du bruit : le neurone médian met ${percent(start.conc[0])} de sa puissance sur sa fréquence dominante, et l’alignement médian vaut ${two(start.alignMedian)}. Dès l’époque 250, les fréquences se sont formées : ${percent(early.sameK)} de la force se trouve dans des neurones dont u, v et w partagent une fréquence, et l’alignement médian vaut ${two(early.alignMedian)}. Ensuite, l’image se précise lentement. À l’arrêt, à l’époque ${int(traced.stop)}, la concentration médiane va ${range(stop.conc)}, et les fréquences qui portent chacune au moins 5 % de la force sont ${main(stop.frequencies).sort((p, q) => p - q).join(", ")} : les neuf mêmes que celles qu’activait le préréglage « Graine 11 » de la figure 4.`;
const TABLE_INTRO = `Les dix graines racontent la même histoire. Chacune se fixe sur son propre ensemble de ${Math.min(...mains)} à ${Math.max(...mains)} fréquences principales, celles qui portent au moins 5 % de la force, et ces ensembles diffèrent d’une graine à l’autre : aucune fréquence particulière n’est donc indispensable. La concentration médiane va ${range(runs.seeds.flatMap((run) => run.units.conc))}, si bien que la plupart des neurones sont une onde dominante plus un reste notable, et l’alignement médian va ${range(runs.seeds.map((run) => run.units.alignMedian))}.`;
const UNIT_TABLE = {
  caption: "Les neurones de chaque graine à son arrêt : concentration médiane de u, v et w ; part de la force dans les neurones dont u, v et w partagent une fréquence ; alignement médian, avec entre parenthèses la moyenne pondérée par la force ; et les fréquences principales, celles qui portent au moins 5 % de la force, de la plus forte à la plus faible.",
  headings: ["Graine", "Époque d’arrêt", "Concentration u / v / w", "Même fréquence", "Alignement", "Fréquences principales"],
  rows: runs.seeds.map((run) => [
    String(run.seed),
    int(run.stop),
    run.units.conc.map(two).join(" / "),
    two(run.units.sameK),
    `${two(run.units.alignMedian)} (${two(run.units.alignWeighted)})`,
    main(run.units.frequencies).join(", "),
  ]),
};
const whole = (x: number) => fixed(x, 0);
const wholes = (s: readonly number[]) => `de ${whole(s[0])} à ${whole(s[1])}`;
const mid = (s: readonly number[]) => (s[0] + s[1]) / 2;
const tens = (x: number) => int(10 * Math.round(x / 10));
const ROW_ZERO = [
  "Une remarque sur la ligne 0. Le reste 0 n’a pas de logarithme, donc les cases (0, b), dont la réponse est toujours 0, et le candidat q = 0 sur chaque case échappent à l’horloge. Comment le réseau y répond-il juste ? Avant de lire la suite, remarquez ce que la ligne 0 a de particulier : 0 / b = 0, donc la réponse est le numérateur lui-même.",
  `Le réseau a un chemin qui vote exactement pour cela. L’entrée x₀ = r_a + J r_b atteint directement les scores, et le candidat q la lit à travers le même plongement normalisé, si bien que le terme ⟨r_a, r_q⟩ place q = a devant tous les autres candidats. Appelons-le le vote de l’identité. À l’initialisation, quand les plongements pointent dans des directions aléatoires d’un espace de dimension 128, il vaut environ ${whole(mid(rowZero.voteStart))}. Sur la ligne 0, il a raison. Sur toutes les autres lignes, il a tort, sauf dans la colonne b = 1.`,
  `L’entraînement y répond de deux façons. Le bloc apprend à écrire contre q = a, d’environ ${whole(mid(rowZero.against))} sur chaque graine. Et les 96 plongements non nuls se rassemblent autour d’un axe commun, qui porte de ${percent(rowZero.axis[0])} à ${percent(rowZero.axis[1])} de leur puissance à l’arrêt, contre environ ${percent(mid(rowZero.axisStart))} à l’initialisation ; deux d’entre eux se recouvrent désormais d’environ ${tens(mid(rowZero.overlap))}, si bien que q = a ne devance le candidat non nul moyen que ${wholes(rowZero.vote)}. Ce qui reste du vote appartient à la partie a de la section suivante.`,
  `Le plongement de 0 reste en dehors de cet axe : son cosinus avec lui ne dépasse pas ${two(rowZero.zeroCos)}, le niveau d’une direction aléatoire, et rien ne le pousse non plus hors du cercle, où il garde de ${percent(rowZero.share[0])} à ${percent(rowZero.share[1])} de sa puissance, contre ${percent(rowZero.random[0])} à ${percent(rowZero.random[1])} pour une direction aléatoire. Sur la ligne 0, le vote de l’identité survit donc presque entier. Il donne au candidat 0 une avance moyenne ${wholes(rowZero.lead)} ; le bloc en reprend ${wholes(rowZero.takeBack)} et le terme ⟨J r_b, r_q⟩ la déplace de ${plus(rowZero.leadB[0], 0)} à ${plus(rowZero.leadB[1], 0)}, ce qui laisse sur la ligne 0 une marge minimale ${wholes(rowZero.margin)} à l’arrêt, tandis que les cases cachées les plus faibles des autres lignes gardent ${range(marginSpan)}. La ligne 0 était déjà juste à l’initialisation, avec une marge minimale ${wholes(rowZero.marginStart)}. Sur les autres lignes, il manque au candidat 0 le recouvrement d’environ ${tens(mid(rowZero.overlap))} que partagent tous les candidats non nuls, si bien qu’il reste ${wholes(rowZero.below)} sous la réponse et n’est jamais le rival le plus fort.`,
];

const PROVED = "Démontré en Lean";
const CHECKED = "Démontré en Lean, vérifié sur les entraînements";
const MEASURED = "Mesuré sur les dix graines";
const SUPPOSED = "Hypothèse de travail";
const STATUS_TABLE = {
  caption: "Ce que cette note démontre, ce qu’elle mesure et ce qu’elle suppose.",
  headings: ["Énoncé", "Statut"],
  rows: [
    ["5 est la plus petite racine primitive modulo 97, et son logarithme transforme la multiplication modulo 97 en addition modulo 96", PROVED],
    ["Les ondes sur 96 points et les 96 caractères sont orthogonaux, et χ₄₈ est le symbole de Legendre", PROVED],
    ["La marge de l’horloge vaut 1 − cos(2π/96) pour k = 1, 0 pour k = 12 et 48 pour les 48 fréquences", PROVED],
    ["Pour |h| ≤ 1, SiLU(h) s’écarte d’au plus |h|⁶ / 100 de h/2 + h²/4 − h⁴/48, et un produit de trois ondes de fréquence k contient une onde de l’horloge, décalée de φu − φv − φw", PROVED],
    ["Tout ce qui note les candidats à travers le seul a/(bq) est une horloge", CHECKED],
    ["Une horloge juste sur une case est juste sur toutes", CHECKED],
    ["Les parties a, b et le reste relèvent les réponses d’exactement 0 sur tout le tableau", CHECKED],
    [`Une perte sur la moitié cachée sous ${THRESHOLD} rend juste chaque réponse cachée`, CHECKED],
    ["Aucun score ne dépasse (2 + 1/√2) · 128 ≈ 346 en valeur absolue, donc la perte de chaque case reste au-dessus de 10⁻²⁹⁹", PROVED],
    ["Écrit avec exp(2πi · q / 97), le tableau de la division est plat, et la méthode de la norme nucléaire ne le complète jamais à partir d’une partie", PROVED],
    ["Écrit à travers n’importe quel caractère, le tableau est complété à partir de la moitié d’entraînement de la graine 11", PROVED],
    [`Chaque graine répond juste à toutes les cases pendant ${int(1000)} époques d’affilée, et ses neurones se concentrent sur quelques fréquences aux phases alignées`, MEASURED],
    ["La ligne 0 est tranchée par le vote de l’identité, et le candidat 0 n’est jamais le rival le plus fort sur les autres lignes", MEASURED],
    [`À l’arrêt, toutes les réponses cachées sont justes, sur la case la plus faible de chaque graine avec une marge de ${two(marginSpan[0])} à ${two(marginSpan[1])}`, MEASURED],
    [`Sur les dix graines, ${crossed.length} finissent leur entraînement sous ${THRESHOLD}, et la graine 23 se trompe de nouveau après son arrêt`, MEASURED],
    [`H1 : la perte sur la moitié cachée finit par rester sous ${THRESHOLD}`, SUPPOSED],
    ["H2 : les neurones s’approchent de la base de Dirichlet", SUPPOSED],
  ],
};

const lean = "https://github.com/fxeqxmulfx/transformer/blob/main/src/Transformer/";

const article: Article = {
  id: "capri-micro-dirichlet-clocks",
  title: "Capri-Micro divise avec des horloges de Dirichlet (brouillon)",
  lead: "Entraînez un réseau d’un seul bloc sur la moitié du tableau a / b mod 97, et il complète l’autre moitié. Comment peut-il répondre à 68 / 52 alors qu’il n’a jamais vu cette paire ? La réponse passe par des ondes que Dirichlet a construites en 1837 pour étudier les nombres premiers.",
  topic: "experiments",
  createdAt: "2026-12-13T22:12:29Z",
  updatedAt: "2026-12-13T23:17:23Z",
  minutes: 45,
  sections: [
    {
      title: "TL;DR",
      paragraphs: [
        `Capri-Micro, un seul bloc de largeur 128, est entraîné avec Adam ordinaire sur une moitié aléatoire des ${int(9312)} cases de a / b mod 97. Sur chacune des 10 graines que nous avons lancées, il atteint une période de ${int(1000)} époques pendant laquelle il répond juste à toutes les cases de l’autre moitié. À l’intérieur, ses neurones cachés réagissent à des caractères de Dirichlet, des ondes sur le logarithme discret, et leurs votes s’additionnent en une horloge qui sonne sur la réponse. Chaque réponse qu’il n’a jamais vue est un quotient qu’il a déjà vu, sur d’autres paires.`,
        `Deux hypothèses de travail sont étayées par ces entraînements, sans être démontrées. H1 : la perte sur la moitié cachée finit par passer sous ${THRESHOLD} ≈ ${scientific(1.49e-4)} et y reste ; sous ce seuil, une borne d’une ligne, démontrée en Lean, montre que toutes les réponses cachées sont justes, et trois graines sur dix y sont parvenues. H2 : au fil de l’entraînement, les neurones cachés s’approchent exactement de cette base : chacun en vient à lire un seul caractère, le même pour a, b et q, avec ses phases alignées.`,
      ],
    },
    {
      title: "La moitié d’un tableau, cachée",
      paragraphs: [
        `Voici un tableau de ${int(9312)} cases. La ligne a va de 0 à 96, la colonne b de 1 à 96, et la case contient le quotient a / b mod 97 : le nombre q de 0 à 96 tel que b × q ≡ a (mod 97). Mélangez les cases, cachez-en la moitié et entraînez un petit réseau sur la moitié visible. Puis interrogez-le sur la moitié cachée.`,
        "C’est l’expérience dans laquelle Power et al. ont vu pour la première fois un réseau généraliser longtemps après s’être ajusté à ses données d’entraînement : la division modulo 97, avec la moitié du tableau pour l’entraînement. Le réseau de cette note est Capri-Micro avec un seul bloc. Sur dix graines aléatoires, chacune avec sa propre moitié aléatoire, il a appris à répondre à toutes les cases cachées.",
        `Avant de lire la suite, réfléchissez à ce que cela demande. Supposons que la case (68, 52) soit cachée. Sa réponse est 61, puisque 52 × 61 = ${int(3172)} = 32 × 97 + 68. Le réseau n’a jamais vu 68 divisé par 52. Qu’est-ce que les cases visibles ont bien pu lui apprendre sur cette paire ?`,
        "La réponse que nous avons trouvée passe par un morceau de théorie des nombres du XIXᵉ siècle : des ondes que Peter Gustav Lejeune Dirichlet a construites pour étudier les nombres premiers. Nous allons les construire à partir de rien. Il suffit de l’exponentielle complexe et de l’idée de moyenne, celle qu’on calcule avec une intégrale.",
        "Comment le tableau lui-même est construit, et pourquoi chaque case a exactement une réponse, fait l’objet d’une note précédente.",
      ],
      relatedArticle: "modular-division-mod-97",
      sources: [
        { label: "Power et al., « Grokking: generalization beyond overfitting on small algorithmic datasets » (arXiv 2201.02177)", href: "https://arxiv.org/abs/2201.02177" },
      ],
    },
    {
      title: "Que fait un décalage à une onde ?",
      paragraphs: [
        "Commençons sur un cercle. La fonction exp(iθ) = cos θ + i sin θ est le point d’angle θ sur le cercle unité du plan complexe : une flèche partant de 0 qui fait un tour quand θ va de 0 à 2π. Pour un entier k, la fonction exp(ikθ) tourne k fois plus vite. Appelons-la l’onde de fréquence k.",
        "Décalons maintenant l’onde d’un angle φ, de sorte que θ devienne θ + φ. Avant de lire la suite, prédisez comment exp(ik(θ + φ)) se compare à exp(ikθ).",
        "C’est exp(ikφ) · exp(ikθ) : l’ancienne onde multipliée par un nombre fixe. Chaque flèche de l’onde a tourné du même angle kφ, et c’est tout. Un décalage brouille les valeurs de la plupart des fonctions, mais une onde le traverse intacte, seulement tournée.",
        "Un peu de jargon. Quand une opération ne fait que multiplier une fonction par un nombre, on dit que la fonction est une fonction propre de l’opération ; en anglais, eigenfunction, de l’allemand eigen, « propre ». Chaque onde est une fonction propre de tous les décalages à la fois.",
        "Le second fait concerne le recouvrement. Pour mesurer ce que deux fonctions f et g sur le cercle ont en commun, on fait la moyenne de f fois le conjugué complexe de g sur un tour : (1/2π) ∫ f(θ) ḡ(θ) dθ, avec θ de 0 à 2π. La barre désigne le conjugué complexe, l’image miroir par rapport à l’axe réel, qui fait tourner une flèche en arrière de son propre angle. Arrêtez-vous ici et calculez le recouvrement des ondes de fréquence 1 et 2.",
        "L’intégrande est exp(iθ) · exp(−2iθ) = exp(−iθ), une flèche qui fait un tour, à l’envers. Sa primitive i·exp(−iθ) prend la même valeur en θ = 0 et en θ = 2π, donc l’intégrale vaut 0. Il en va de même pour deux fréquences différentes quelconques k et m : l’intégrande exp(i(k − m)θ) fait un nombre entier de tours et a pour moyenne 0. Pour k = m, l’intégrande vaut 1, et sa moyenne aussi. Des ondes ayant cette propriété sont dites orthogonales, le mot employé pour des vecteurs perpendiculaires, dont le produit scalaire est nul.",
        "Ces deux faits expliquent pourquoi l’analyse de Fourier construit les fonctions à partir d’ondes. Le recouvrement d’une fonction avec l’onde de fréquence k dit quelle quantité de cette onde la fonction contient, et décaler la fonction ne fait que tourner chacune de ces quantités.",
      ],
      sources: [
        { label: "Lean : wave_shift et wave_overlap, un décalage ne fait que tourner une onde, et deux ondes différentes ont un recouvrement nul", href: lean + "DirichletClocks/Waves.lean" },
      ],
    },
    {
      title: "Et si le cercle n’avait que 96 points ?",
      paragraphs: [
        "Nos nombres vivront sur un cercle de 96 points, pas sur un continuum. Ne gardons donc que les 96 angles régulièrement espacés θ = 2πt/96, pour t = 0, 1, …, 95. L’onde de fréquence k devient exp(2πi·kt/96), une flèche qui tourne de k/96 de tour à chaque pas, et l’intégrale sur le cercle devient la moyenne sur les 96 points.",
        "Un décalage est maintenant un pas le long des points, t → t + s, compté autour du cercle, de sorte que 95 + 1 retombe sur 0. C’est l’addition modulo 96. Elle ne fait toujours que tourner chaque onde : exp(2πi·k(t + s)/96) = exp(2πi·ks/96) · exp(2πi·kt/96).",
        "L’orthogonalité survit-elle ? Le recouvrement des ondes k et m est maintenant la moyenne de exp(2πi·(k − m)t/96) sur les 96 points, et c’est elle-même une onde, de fréquence k − m. La question est donc de savoir quelle est la moyenne d’une seule onde. Devinez la réponse pour la fréquence 1 avant de lancer la figure 1.",
      ],
      dirichlet: "roots",
      closingParagraphs: [
        "Mises bout à bout, les 96 flèches de fréquence 1 tournent chacune de 1/96 de tour de plus que la précédente. Ensemble, elles dessinent un polygone régulier à 96 côtés et reviennent à leur point de départ : leur somme vaut exactement 0. La fréquence 3 fait trois fois le tour d’un polygone à 32 côtés, et la fréquence 32 ne pointe que dans trois directions, 32 fois chacune, et pourtant toutes deux reviennent aussi à 0. Seule la fréquence 0, une flèche qui ne tourne jamais, part en ligne droite : ses 96 flèches ont pour somme 96, et leur moyenne vaut 1.",
        "Voici pourquoi, pour toute fréquence k de 1 à 95. Tournez toutes les flèches d’un pas de plus, exp(2πi·k/96). La flèche t devient la flèche t + 1 et la dernière devient la première, donc la somme S des 96 ne change pas : exp(2πi·k/96) · S = S. Une rotation de moins d’un tour complet déplace tous les points sauf l’origine, donc S = 0.",
        "Ainsi, sur 96 points, les ondes k = 0, 1, …, 95 sont encore orthogonales : chacune a un recouvrement de 1 avec elle-même et de 0 avec toutes les autres. Des fonctions orthogonales sont indépendantes : aucune ne peut s’obtenir à partir des autres. Il y en a autant que de points, donc toute fonction sur les points est une somme d’ondes, et d’une seule façon : f(t) = Σₖ cₖ exp(2πi·kt/96). Pour trouver la quantité cₖ, prenez le recouvrement de f avec l’onde k ; l’orthogonalité efface tous les autres termes. C’est la transformée de Fourier discrète.",
        "Les ondes sur 96 points sont les coordonnées naturelles de l’addition modulo 96. La division modulo 97 ne ressemble en rien à une addition. Vraiment ?",
      ],
      sources: [
        { label: "Lean : sum_wave, sum_wave_mul_conj et existsUnique_wave_expansion, les ondes sur 96 points", href: lean + "DirichletClocks/Waves.lean" },
      ],
    },
    {
      title: "Quelles sont les ondes de la multiplication ?",
      paragraphs: [
        "La division défait la multiplication ; les ondes que nous cherchons devraient donc traverser la multiplication comme exp(ikθ) traverse un décalage : multiplier l’entrée ne devrait que les faire tourner. Sur les réels positifs, vous connaissez déjà l’outil. Le logarithme naturel transforme la multiplication en addition, ln(xy) = ln x + ln y.",
        "Lisons donc une onde à travers le logarithme : w(x) = exp(iω ln x), une flèche qui tourne à mesure que ln x croît, à une vitesse fixée par le réel ω. Avant de lire la suite, calculez ce qui arrive à w quand x est multiplié par une constante c.",
        "w(cx) = exp(iω(ln c + ln x)) = exp(iω ln c) · w(x). Multiplier l’entrée par c ne fait que tourner la flèche, de l’angle ω ln c. Ce sont les ondes de la multiplication, et elles n’ont rien de nouveau : ce sont des ondes de Fourier lues à travers le logarithme. (Les analystes connaissent ce changement de variable sous le nom de transformée de Mellin ; nous n’en aurons pas besoin.)",
        "Nos nombres sont les restes 1, …, 96, multipliés modulo 97. Pour reproduire l’astuce, il nous faut un logarithme pour eux : un moyen de transformer la multiplication de restes en addition de nombres.",
      ],
    },
    {
      title: "Existe-t-il un logarithme pour les restes ?",
      paragraphs: [
        "Partez de 1 et multipliez sans cesse par 5, en ne gardant que le reste de la division par 97 : 1, 5, 25, puis 125, qui laisse 28, puis 140, qui laisse 43, puis 215, qui laisse 21. La marche continue : 8, 40, 6, 30. Que vient-il après 30 ?",
        "5 × 30 = 150, qui laisse 53. Continuez, et quelque chose de remarquable se produit : la marche visite chaque reste de 1 à 96 exactement une fois, et ce n’est qu’au pas 96 qu’elle revient à 1. Tous les nombres de départ ne font pas cela. Les puissances de 2 reviennent à 1 après 48 pas, celles de 3 aussi, chacune n’ayant visité que la moitié des restes ; les puissances de 4 reviennent après 24. Un nombre dont les puissances visitent tous les restes non nuls s’appelle une racine primitive, et 5 est la plus petite racine primitive modulo 97.",
        "Chaque reste a a donc un numéro de pas, le n tel que 5ⁿ ≡ a (mod 97). Appelons-le le logarithme discret de a et notons-le log a : log 1 = 0, log 5 = 1, log 25 = 2, log 28 = 3. Testons maintenant la propriété qui rendait ln utile, sur le plus petit cas dont nous disposons. 5 × 25 = 125 ≡ 28, et log 5 + log 25 = 1 + 2 = 3 = log 28.",
        "Cela vaut en général, à un détail près. Si 5ⁿ ≡ a et 5ᵐ ≡ b, alors ab ≡ 5ⁿ⁺ᵐ, donc log(ab) = log a + log b, où la somme est comptée modulo 96 : les numéros de pas font le tour d’un cercle de 96, parce que 5⁹⁶ ≡ 1 ramène la marche à son départ. Le reste 0 n’a pas de logarithme, puisque aucune puissance de 5 ne vaut 0. La ligne 0 du tableau, où toutes les réponses valent 0, aura droit plus loin à sa propre remarque.",
        "La figure 2 dessine la marche. Les restes sont disposés sur un cercle, d’abord dans leur ordre naturel, de 1 à 96 dans le sens inverse des aiguilles d’une montre en partant de la droite, comme les heures d’un cadran parcourues à l’envers. Avant de changer l’ordre, devinez à quoi ressemblera la marche quand chaque reste sera placé selon son logarithme.",
      ],
      dirichlet: "walk",
      closingParagraphs: [
        "Dans l’ordre naturel, la marche est un enchevêtrement de cordes : multiplier par 5 vous jette d’un bout à l’autre du cercle sans règle visible. Placés selon leur logarithme, les mêmes restes s’alignent de sorte que chaque multiplication par 5 soit un pas d’un cran, et l’enchevêtrement se déroule en un polygone.",
        "Multiplier par un reste c quelconque revient alors à tourner de log c crans, le même tour quel que soit le point de départ. La multiplication modulo 97 est devenue la rotation d’un cercle de 96 crans, c’est-à-dire l’addition modulo 96. Diviser, c’est tourner en arrière : log(a/b) = log a − log b. Par exemple, log 28 − log 5 = 3 − 1 = 2 = log 25, et en effet 28 / 5 = 25, puisque 5 × 25 = 125 ≡ 28.",
        "Power et al. ont fait la même observation sur leur expérience : une fois chaque reste non nul écrit comme une puissance d’une racine primitive, la division modulo 97 et la soustraction modulo 96 sont le même tableau, aux noms des symboles près. Un réseau qui ne voit chaque nombre que comme un symbole ne peut pas les distinguer.",
        "Et un cercle de 96 crans, c’est exactement là que vivent les ondes de la figure 1.",
      ],
      sources: [
        { label: "Lean : five_least_primitive_root, log_mul et log_div, le logarithme discret modulo 97", href: lean + "DirichletClocks/Log97.lean" },
      ],
    },
    {
      title: "À quoi ressemble une onde sur les restes ?",
      paragraphs: [
        "Réunissons les deux idées. La figure 1 a des ondes sur un cercle de 96 crans, et la figure 2 place chaque reste sur un tel cercle, au cran log a. Lisons donc l’onde de fréquence k au cran de a : χₖ(a) = exp(2πi · k · log a / 96). Lisez-la ainsi : trouvez le cran de a, faites le tour k fois plus vite, et pointez une flèche à cet endroit. (χ est la lettre grecque khi.)",
        "Vous en avez déjà rencontré une. Pour k = 1, la flèche χ₁(a) pointe vers la place de a dans l’ordre logarithmique de la figure 2.",
        "D’abord des nombres. χ₁(5) vaut 1/96 de tour, χ₁(25) 2/96 de tour et χ₁(28) 3/96 de tour. Multiplier deux flèches de longueur 1 additionne leurs angles, donc χ₁(5) · χ₁(25) vaut 3/96 de tour. C’est χ₁(28), et 28 est bien 5 × 25 mod 97.",
        "C’est la première propriété, et elle vaut à toute fréquence : χₖ(ab) = χₖ(a) · χₖ(b), parce que le logarithme transforme le produit en une somme de crans et que l’onde transforme une somme d’angles en un produit de flèches. C’est la version pour les restes de w(cx) = w(c) · w(x) pour les ondes exp(iω ln x). Multiplier l’entrée ne fait que tourner la flèche.",
        "La deuxième et la troisième propriété viennent directement de la figure 1. Quand a parcourt les 96 restes, log a parcourt les 96 crans, donc le recouvrement (1/96) Σₐ χₖ(a) χ̄ₘ(a) est la moyenne de l’onde de fréquence k − m sur les 96 points : 1 si k = m, et 0 sinon. Et 96 fonctions orthogonales sur 96 restes forment une base, donc toute fonction d’un reste non nul est une somme des χₖ, et d’une seule façon.",
        "Les fonctions ayant ces propriétés s’appellent des caractères de Dirichlet. Dirichlet les a introduits en 1837 pour démontrer qu’une progression arithmétique a, a + m, a + 2m, …, dont le premier terme et la raison n’ont aucun facteur commun, contient une infinité de nombres premiers. Nous appellerons les 96 caractères modulo 97 la base de Dirichlet. Le choix de 5 n’était qu’une commodité : une autre racine primitive numérote les crans autrement, mais elle donne les mêmes 96 caractères, seulement sous d’autres valeurs de k.",
        "Un caractère mérite un second regard. χ₄₈(a) = exp(πi · log a) = (−1)^(log a) vaut +1 quand log a est pair et −1 quand il est impair. Les restes de logarithme pair sont exactement les carrés modulo 97, car 5^(2j) = (5^j)² ; χ₄₈ répond donc à la question « a est-il un carré modulo 97 ? ». Les théoriciens des nombres le connaissent sous le nom de symbole de Legendre.",
      ],
      sources: [
        { label: "Lean : chi_mul, sum_chi_mul_conj et existsUnique_chi_expansion, les trois propriétés des caractères", href: lean + "DirichletClocks/Characters.lean" },
        { label: "Lean : existsUnique_chi et chi_48_eq_legendreSym, tout caractère est un χₖ, et χ₄₈ est le symbole de Legendre", href: lean + "DirichletClocks/Legendre.lean" },
      ],
    },
    {
      title: "Que fait la division aux flèches ?",
      paragraphs: [
        "Voici pourquoi les caractères conviennent à notre problème. Avant de lire la suite, écrivez χₖ(a/b) en fonction de χₖ(a) et de χₖ(b).",
        "Puisque b × (a/b) ≡ a, la première propriété donne χₖ(b) · χₖ(a/b) = χₖ(a). Donc χₖ(a/b) = χₖ(a) / χₖ(b) = χₖ(a) · χ̄ₖ(b) : prenez la flèche de a et tournez-la en arrière de l’angle de la flèche de b. (Diviser par une flèche de longueur 1 revient à multiplier par son conjugué.) Dans la figure 3, choisissez a et b et observez les trois flèches. Changez k : elles tournent toutes, mais la règle tient à chaque fréquence.",
      ],
      dirichlet: "characters",
      closingParagraphs: [
        "Pour la case cachée (68, 52) à k = 1, la flèche de 68 est au cran 61 et celle de 52 au cran 93. Tourner en arrière donne 61 − 93 = −32, soit 64 crans autour du cercle, et le reste au cran 64 est 61, la réponse.",
        "Retournons maintenant la question, comme un réseau la rencontre. On lui donne a et b, et il doit trouver q. Pour chaque candidat q, regardez la flèche χₖ(a/(bq)) = χₖ(a) · χ̄ₖ(b) · χ̄ₖ(q). Sur la réponse, cette flèche pointe droit sur 1, à toute fréquence. Est-ce suffisant pour isoler la réponse ?",
        `À k = 1, en principe oui : χ₁ donne à chaque reste son propre cran, donc seule la réponse pointe sur 1. Mais le deuxième est à un cran de distance, où la partie réelle vaut cos(2π/96) ≈ ${fixed(0.998, 3)}, presque pareil. À k = 12, la flèche pointe sur 1 pour douze candidats à la fois, parce que l’onde de fréquence 12 revient tous les 8 crans. Une pause : à k = 48, combien de candidats pointent sur 1 ?`,
        "Quarante-huit. χ₄₈ sait seulement si a/(bq) est un carré. Aucun caractère seul ne tranche proprement la question. Chacun est un indice, et l’étape suivante consiste à les combiner.",
      ],
      sources: [
        { label: "Lean : chi_div et chi_one_hidden, diviser tourne la flèche en arrière, et la case cachée (68, 52)", href: lean + "DirichletClocks/Characters.lean" },
        { label: "Lean : card_chi_eq_one, un caractère pointe sur 1 pour pgcd(k, 96) candidats", href: lean + "DirichletClocks/Candidates.lean" },
      ],
    },
    {
      title: "Comment combiner les indices ?",
      paragraphs: [
        "Donnons un score à chaque candidat q, et déclarons réponse le candidat au score le plus élevé. Chaque caractère propose son propre score, la partie réelle de sa flèche : Re χₖ(a/(bq)) = cos(2π · k · d / 96). Ici d = log a − log b − log q, compté modulo 96, est le nombre de crans entre le candidat et la réponse. Sur la réponse, d = 0 et le score vaut cos 0 = 1, le maximum d’un cosinus.",
        "Pour combiner les indices, additionnons-les, chacun avec un poids : f(d) = Σₖ wₖ cos(2π · k · d / 96). Chaque terme culmine en d = 0, donc la somme aussi. La question est de combien. Voici un terme de jargon qui nous servira jusqu’au bout : la marge est f(0) − max f(d), le score de la réponse moins le meilleur score d’un mauvais candidat, d ≠ 0. Une marge positive signifie que la bonne réponse gagne, et plus la marge est grande, plus elle peut absorber de bruit.",
        `Deux simplifications se cachent dans cette formule. Les fréquences ne vont que de 1 à 48, car χ₉₆₋ₖ est l’image miroir de χₖ et a la même partie réelle, tandis que k = 0 ajoute la même constante à chaque candidat et ne change jamais le gagnant. Et chaque terme est un simple cosinus. Une fonction générale de d admettrait aussi des ondes décalées, cos(2π · k · d / 96 + φₖ) avec une phase φₖ ; dans les réseaux entraînés de cette note, les phases de toutes les fréquences principales sont à moins de ${fixed(0.05)} radian de 0, et nous les laissons donc de côté.`,
        "Avant d’ouvrir la figure 4, estimez la marge de k = 1 seul, puis celle de k = 12 seul.",
      ],
      dirichlet: "clock",
      closingParagraphs: [
        `Seul, k = 1 a une marge de 1 − cos(2π/96) ≈ ${fixed(0.002, 3)} : la réponse bat à peine ses voisins. Seul, k = 12 n’en a aucune, parce que tous les huit crans un candidat fait jeu égal avec la réponse. Chaque fréquence est aveugle à sa manière, mais elles sont aveugles à des endroits différents. Activez-en davantage, et la barre en d = 0 grandit de 1 à chaque fréquence, tandis que les scores des mauvais candidats se compensent en partie. Avec les 48 de poids 1, la réponse obtient 48 et chaque mauvais candidat 0 ou −1, soit une marge de 48.`,
        `Quelques fréquences suffisent déjà à bien faire. Le préréglage « Graine 11 » active 7, 12, 22, 23, 39, 43, 45, 47 et 48, les fréquences qu’un de nos réseaux entraînés a fini par utiliser, comme nous le verrons. À poids égaux, elles donnent une marge de ${fixed(6.2)} sur 9 possibles.`,
        "Nous appellerons une telle somme une horloge, d’après la façon dont la figure 4 la dessine : un cadran de 96 crans qui sonne sur la réponse.",
        TRAINED_CLOCK,
        "Remarquez ce que nous n’avons jamais eu à supposer. Imaginons une machine qui attribue des scores aux candidats, et dont le score ne dépend de a, b et q qu’à travers a/(bq). Alors son score est une fonction du seul numéro de cran d, et toute fonction sur 96 crans est une somme d’ondes, d’une seule façon. Les scores de tout ce qui divise ainsi forment donc automatiquement une horloge dans la base de Dirichlet. Toute la liberté est dans les poids et les phases. C’est un énoncé sur les sorties seulement : il ne dit rien de la manière dont un réseau calcule ses scores à l’intérieur. C’est là que nous allons maintenant.",
      ],
      sources: [
        { label: "Lean : clockMargin_one, clockMargin_twelve et clockMargin_all, les marges de k = 1, de k = 12 et des 48 fréquences", href: lean + "DirichletClocks/ClockMargins.lean" },
        { label: "Lean : existsUnique_clock, des scores qui ne dépendent que de a/(bq) forment une horloge", href: lean + "DirichletClocks/Notches.lean" },
      ],
    },
    {
      title: "Voici Capri-Micro",
      paragraphs: [
        "Passons au réseau. Capri-Micro est assez petit pour être décrit entièrement ; faisons-le, pièce par pièce.",
        "Chaque reste r de 0 à 96 possède une liste de 128 nombres, son plongement E_r (embedding en anglais), que l’entraînement est libre de modifier. Voyez-le comme un point d’un espace à 128 dimensions. Avant usage, la liste est remise à l’échelle pour que sa moyenne quadratique vaille 1, une opération appelée RMSNorm : r = E / rms(E), où rms(E) est la racine carrée de la moyenne des carrés des 128 composantes. (Un minuscule 10⁻⁵ est ajouté sous cette racine pour ne jamais diviser par 0 ; nous l’ignorerons.)",
        "La question (a, b) devient un seul point, x₀ = r_a + J r_b. Ici J fait tourner chaque paire de composantes consécutives d’un quart de tour, (s, t) ↦ (−t, s), pour que le réseau puisse distinguer le numérateur du dénominateur : sans cela, (a, b) et (b, a) se confondraient.",
        "Vient ensuite l’unique bloc. Il calcule 128 nombres h = Up · x₀, chacun une somme pondérée des composantes de x₀ ; chacun d’eux s’appelle un neurone. Chaque neurone passe par le même coude, SiLU(h) = h / (1 + e^(−h)), proche de 0 pour h très négatif et proche de h pour h très positif. Une seconde somme pondérée, Down, ramène les 128 neurones courbés à 128 composantes, RMSNorm remet le résultat à l’échelle, et un facteur g = 1/√2 fixe sa taille avant qu’il soit ajouté à x₀ : x = x₀ + g · RMSNorm(Down · SiLU(Up · x₀)).",
        `Enfin, chaque candidat q reçoit un score, le produit scalaire z_q = ⟨x, r_q⟩ de x avec le plongement normalisé de q. C’est tout : 97 plongements et deux matrices 128 × 128, ${int(45184)} nombres en tout.`,
        `Les scores deviennent des probabilités par softmax, p_q = e^(z_q) / Σ_r e^(z_r), et sur chaque case le réseau est noté par la perte d’entropie croisée −ln p_label : proche de 0 quand il est sûr de la bonne réponse, grande quand il est sûr d’une mauvaise. Pour des scores 3, 1 et 0 sur trois candidats, le premier reçoit la probabilité e³ / (e³ + e¹ + e⁰) ≈ ${fixed(0.84)}, et si c’est le bon, la perte vaut environ ${fixed(0.17)}.`,
        `Voyez les ${int(45184)} nombres comme un seul point θ. La perte moyenne sur la moitié d’entraînement, L(θ), est alors une fonction sur un espace à ${int(45184)} dimensions, et l’entraînement descend sa pente, à peu près selon dθ/dt = −∇L. Nos entraînements utilisent un raffinement appelé Adam, qui lisse le gradient sur les pas récents et met à l’échelle le pas de chaque coordonnée par une estimation courante de la taille du gradient de cette coordonnée. Les réglages : taux d’apprentissage ${fixed(0.001, 3)}, ${BETA}, ε = 10⁻⁸, sans décroissance des poids, des lots de 512 cases, dix pas par époque, virgule flottante sur 32 bits. Chacune des dix graines fixe son propre départ aléatoire, sa propre moitié aléatoire du tableau et l’ordre de ses lots.`,
      ],
      sources: [
        { label: "Lean : Capri-Micro tel que décrit ici, card_paramIndex et softmax_example", href: lean + "DirichletClocks/Model.lean" },
      ],
    },
    {
      title: "Comment une somme peut-elle faire un produit ?",
      paragraphs: [
        "Regardez ce que voit un neurone. Son entrée est Up_k · x₀ = Up_k · r_a + Up_k · J r_b : un nombre qui dépend de a, plus un nombre qui dépend de b. Appelons-les u(a) et v(b). Rien avant le coude ne multiplie quoi que ce soit de a par quoi que ce soit de b. Pourtant, la division par les caractères demande exactement cela, χ(a) · χ̄(b). Arrêtez-vous ici : comment un neurone qui ne sait qu’additionner peut-il produire un produit ?",
        "C’est le coude qui le fait. Près de 0, SiLU(h) = h/2 + h²/4 − h⁴/48 + …, et le carré d’une somme contient un produit : (u + v)² = u² + 2uv + v². La sortie du neurone contient donc uv/2.",
        "Supposons maintenant que u et v soient des ondes sur le logarithme : u(a) = A cos(α + φ_u) avec α = 2π · k · log a / 96, et v(b) = B cos(β + φ_v) avec β = 2π · k · log b / 96. La formule trigonométrique qui transforme un produit en somme donne uv = (AB/2) [cos(α − β + φ_u − φ_v) + cos(α + β + φ_u + φ_v)]. La première onde dépend de log a − log b = log(a/b) : c’est un caractère du quotient, ce dont la division a besoin. La seconde dépend de log(ab), le produit, dont la division n’a pas besoin.",
        "Le neurone écrit ensuite dans chaque score à travers Down : le candidat q reçoit la sortie du neurone multipliée par un nombre w(q) = Down_k · r_q, à la normalisation et au facteur g près. Si w est aussi une onde, w(q) = C cos(γ + φ_w) avec γ = 2π · k · log q / 96, alors uv/2 · w contient (ABC/8) cos(2π · k · d / 96 + φ_u − φ_v − φ_w), où d est à nouveau le nombre de crans entre q et la réponse. C’est une onde de l’horloge de la figure 4, à la fréquence k, décalée de la phase φ_u − φ_v − φ_w.",
        "Avant de lire la suite : pour que cette onde culmine sur la réponse, d = 0, que doit valoir φ_u − φ_v − φ_w ?",
        "Zéro, ou un nombre entier de tours. Le vote du neurone est alors maximal sur la réponse. Si ses phases sont décalées d’un demi-tour, il vote pour tous les candidats sauf la réponse. Ainsi cos(φ_u − φ_v − φ_w), que nous appellerons l’alignement du neurone, dit à quel point il vote bien : 1 pour parfaitement, −1 pour parfaitement à contresens.",
        "C’est une image, pas une dérivation. Les neurones ne sont pas petits, donc SiLU est plus que ses deux premiers termes de Taylor, et les autres morceaux, u², v², l’onde de log(ab) et les puissances supérieures, atterrissent eux aussi dans les scores. Ils reviendront plus tard sous forme de bruit. L’espoir est que l’entraînement fasse de u, v et w des ondes d’une même fréquence, aux phases alignées. Que ce soit le cas ou non, nous pouvons le mesurer.",
      ],
      sources: [
        { label: "Lean : abs_silu_sub_taylor_le, unit_vote et forall_cos_add_le_iff, le coude, le vote d’un neurone et sa phase", href: lean + "DirichletClocks/Products.lean" },
      ],
    },
    {
      title: "À quoi ressemblent les neurones ?",
      paragraphs: [
        "Pour lire un neurone, listez u(a) pour les 96 restes a dans l’ordre de leur logarithme, et de même v(b) et w(q). Chaque liste est une fonction sur 96 crans, donc la transformée de Fourier de la figure 1 la décompose en fréquences. Trois mesures résument un neurone : la fréquence dominante de chacun de u, v et w ; leur concentration, la part de la puissance portée par la fréquence dominante, constante exclue (1 pour une onde pure) ; et l’alignement, lu à la fréquence dominante de u. La force d’un neurone est rms(u) · rms(v) · rms(w), la taille de son terme produit.",
        "La figure 5 suit les quatre neurones les plus forts de la graine 11 au fil de l’entraînement. Avant d’appuyer sur « Lecture », réfléchissez à quoi devraient ressembler les neurones à l’époque 0, quand tous les poids sont aléatoires.",
      ],
      dirichlet: "neurons",
      closingParagraphs: [TRACED_STORY, TABLE_INTRO],
      table: UNIT_TABLE,
    },
    {
      title: "A-t-on déjà surpris des réseaux à faire cela ?",
      paragraphs: [
        "Oui, et pas seulement pour l’addition. Nanda et al. ont analysé par rétro-ingénierie un transformeur à une couche entraîné sur l’addition modulo 113 et l’ont trouvé en train de calculer avec des sinus et des cosinus à cinq fréquences clés, combinés par les mêmes identités trigonométriques. Chughtai, Chan et Nanda ont ensuite montré que c’est un cas particulier d’un algorithme de composition valable dans tout groupe fini, et l’ont trouvé dans des réseaux entraînés sur sept groupes : envoyer chaque entrée sur une matrice d’une représentation irréductible du groupe, multiplier les deux matrices, et noter chaque candidat c par un caractère, la trace de la représentation en (ab)c⁻¹. Pour le groupe cyclique de l’addition modulo 113, les représentations sont des rotations d’angles multiples de 2πk/113, et l’algorithme est l’algorithme de Fourier de Nanda et al.",
        "Notre tâche est du même type. Les restes non nuls, munis de la multiplication modulo 97, forment un groupe cyclique d’ordre 96, engendré par 5, et ses représentations irréductibles sur les nombres complexes sont exactement les 96 caractères de Dirichlet. Parmi les sept groupes de Chughtai et al. figure le groupe cyclique d’ordre 118, un ordre composé comme le nôtre. Chughtai et al. travaillent sur les nombres réels, où, pour k de 1 à 47, les caractères χₖ et χ₉₆₋ₖ fusionnent en une seule rotation du plan, de caractère 2 cos(2π · k · log x / 96), et où χ₄₈ est la représentation signe ; voilà pourquoi l’horloge n’a besoin que des fréquences 1 à 48. La division a / b est la composition a · b⁻¹, qui ne fait que renommer la seconde entrée : l’horloge de la figure 4 est donc ce que leur algorithme produit pour ce groupe, lu à travers le logarithme.¹ Ils décrivent aussi ce qu’ils appellent l’universalité faible : des réseaux entraînés sur un même groupe avec des graines différentes apprennent des ensembles différents de représentations, et même des nombres différents de représentations. Le tableau des neurones de la section précédente montre la même chose ici.",
        "Nos coordonnées ont déjà été vues sur le jumeau de ce tableau, celui de la multiplication modulo 97 : diviser par b, c’est multiplier par 1/b. Xu a entraîné des transformeurs à deux couches avec AdamW sur la moitié du tableau de multiplication et a étudié les directions dominantes des mises à jour des poids, lues comme des changements de la fonction du réseau. Dans l’ordre ordinaire des restes, elles ne montrent aucune fréquence nette. Une fois les restes rangés selon leur logarithme discret, avec la même racine primitive, 5, les trois directions dominantes culminent toutes à une même fréquence. C’est un autre objet que nos neurones, avec un autre modèle et un autre optimiseur, mais ce sont les mêmes coordonnées.",
        "Morwani et al. ont démontré que les réseaux à une couche cachée avec le coude x² qui atteignent la marge maximale, mesurée dans une norme particulière, sur tout le tableau d’addition de ℤ_p pour un nombre premier p, sont formés de neurones à une seule fréquence dont les phases s’additionnent, et utilisent toutes les fréquences ; ils notent aussi que les réseaux ReLU entraînés avec décroissance des poids sont presque, mais pas exactement, à fréquence unique.",
        "Notre cadre diffère sur presque tous les points : SiLU et normalisation au lieu de x², la moitié du tableau au lieu du tableau entier, un cercle de 96 crans au lieu d’un nombre premier, et Adam sans aucune pénalité au lieu d’un problème de marge maximale. Leur théorème ne s’applique pas ici. La comparaison est pourtant parlante. Nos neurones rejoignent les leurs pour l’alignement, en partie seulement pour la fréquence unique, et s’en écartent en n’utilisant qu’une poignée de fréquences, comme les fréquences clés de Nanda et al.",
        `Voici donc la seconde hypothèse de travail de cette note. H2 : au fil de l’entraînement, les neurones de Capri-Micro s’approchent de la base de Dirichlet : chacun en vient à lire un caractère de a, le même caractère de b, à écrire le même caractère de q et à aligner ses phases. À l’arrêt, ils n’y sont pas encore : dans le neurone médian, la fréquence dominante porte de ${percent(concSpan[0])} à ${percent(concSpan[1])} de la puissance. Nous n’en avons pas de preuve.`,
      ],
      footnotes: ["¹ Zhong et al. appellent déjà l’algorithme de Nanda et al. l’horloge (Clock). Ils ont aussi trouvé des réseaux entraînés sur l’addition modulaire qui calculent un autre algorithme, qu’ils appellent la pizza (Pizza) ; nous ne l’avons pas cherché dans nos graines."],
      sources: [
        { label: "Nanda et al., « Progress measures for grokking via mechanistic interpretability » (arXiv 2301.05217)", href: "https://arxiv.org/abs/2301.05217" },
        { label: "Chughtai, Chan et Nanda, « A toy model of universality: reverse engineering how networks learn group operations » (arXiv 2302.03025)", href: "https://arxiv.org/abs/2302.03025" },
        { label: "Zhong et al., « The clock and the pizza: two stories in mechanistic explanation of neural networks » (arXiv 2306.17844)", href: "https://arxiv.org/abs/2306.17844" },
        { label: "Xu, « Spectral edge dynamics reveal functional modes of learning » (arXiv 2604.06256)", href: "https://arxiv.org/abs/2604.06256" },
        { label: "Morwani et al., « Feature emergence via margin maximization: case studies in algebraic tasks » (arXiv 2311.07568)", href: "https://arxiv.org/abs/2311.07568" },
      ],
    },
    {
      title: "Comment peut-il répondre à une paire qu’il n’a jamais vue ?",
      paragraphs: [
        "Revenons à la question du début. La case (68, 52) est cachée à la graine 11, et sa réponse est 61. Nous connaissons maintenant la forme des scores du réseau : une horloge, plus tout ce que les neurones écrivent d’autre. Laissons ce reste de côté un instant et demandons-nous ce qu’une horloge doit savoir de cette case.",
        "L’horloge note le candidat q par f(d), avec d = log a − log b − log q. Avant de lire la suite : quelles autres cases du tableau donnent à chaque candidat exactement le même score d’horloge que (68, 52) ?",
        `Toutes les cases de même réponse. Si a / b = 61, alors log a − log b ≡ log 61 (mod 96) quels que soient a et b, donc chaque candidat q se trouve au même cran d = log 61 − log q. Il y a 96 cases de ce genre, une par colonne, (61b mod 97, b), et ${answer61} d’entre elles sont dans la moitié d’entraînement de la graine 11. Le réseau n’a jamais vu 68 divisé par 52, mais il a vu la réponse 61 ${answer61} fois, sur d’autres paires, et une horloge ne peut pas distinguer ces cases-là de celle-ci.`,
        "La figure 6 dessine tout le tableau pour la graine 11, avec ses cases d’entraînement en gris et ses cases cachées en blanc. Les cases dont la réponse est celle de la case choisie sont en couleur, foncée là où le réseau s’est entraîné dessus, claire là où il ne l’a pas fait. Dans l’ordre naturel, elles sont éparpillées sur le tableau. Avant de passer à l’ordre du logarithme, comme la figure 2 a réarrangé le cercle, devinez quelle forme elles vont dessiner.",
      ],
      dirichlet: "table",
      closingParagraphs: [
        `Une diagonale. Avec les lignes et les colonnes placées selon leur logarithme, la réponse d’une case ne dépend que de sa ligne moins sa colonne, comptée autour du cercle de 96 ; les cases d’une même réponse forment donc une bande à 45 degrés qui repasse par les bords opposés du tableau. C’est le renommage de Power et al. rendu visible : le tableau de la division est devenu le tableau de la soustraction modulo 96. Chaque bande est à peu près à moitié grise et à moitié blanche ; la moitié aléatoire contient de ${answerSpan[0]} à ${answerSpan[1]} cases de chaque réponse non nulle.`,
        `Comptons maintenant ce que la moitié d’entraînement fixe. Un réseau qui l’aurait simplement apprise par cœur ne saurait rien des ${int(4656)} cases cachées : leurs 97 scores chacune, ${int(451632)} nombres en tout, pourraient valoir n’importe quoi sans changer un seul score d’entraînement. Une horloge n’a pas cette liberté. Son score pour le candidat q sur la case (a, b) est f(d), une seule fonction sur 96 crans partagée par toutes les cases, et l’horloge de la graine 11 se réduit pour l’essentiel à neuf fréquences, avec un poids et une phase chacune, soit environ 18 nombres. Mieux encore, qu’une horloge réponde juste sur une case ne dépend pas du tout de la case. Sur chaque case où a ≠ 0, les 96 candidats non nuls occupent les 96 crans d = 0, 1, …, 95, une fois chacun, donc la réponse gagne exactement quand f(0) bat toutes les autres valeurs de f. Une horloge juste sur une telle case est juste sur toutes, vues ou cachées.`,
        "Voilà comment l’horloge transporte ce que le réseau a appris vers des cases qu’il n’a jamais vues. Remarquez qu’il a fallu les bonnes coordonnées. Une méthode générique standard pour compléter un tableau partiellement connu, la complétion par norme nucléaire minimale, remplit les cases manquantes de sorte que le tableau entier soit aussi simple que possible, ce qui veut dire à peu près proche d’une somme de quelques tableaux de la forme colonne fois ligne ; nous n’aurons pas besoin de la définition exacte. Codez chaque réponse q par la flèche exp(2πi · q / 97), l’onde ordinaire sur les restes, qui ignore tout des logarithmes. Alors les 96 colonnes du tableau sont perpendiculaires entre elles et toutes de même longueur, aussi loin d’être simples qu’un tableau puisse l’être, et nous avons démontré en Lean que la méthode préfère alors un autre tableau au vrai, à partir de n’importe quelle partie qui omet ne serait-ce qu’une case.",
        "Codez plutôt la réponse par un caractère. χₖ(a/b) = χₖ(a) · χ̄ₖ(b) est une colonne fois une ligne, le tableau le plus simple qui soit. Pour a ≠ 0, toute case se déduit de trois autres, χₖ(a′/b′) = χₖ(a′/b) · χₖ(a/b′) / χₖ(a/b), donc des chaînes de cases connues atteignent toutes les autres. Pour la graine 11, nous avons démontré en Lean que la méthode de la norme nucléaire renvoie alors le vrai tableau [χₖ(a/b)] sur les cases où a, b ≠ 0, pour tout k. Ce que la preuve prend dans la moitié d’entraînement, c’est une chaîne d’une forme particulière : un chemin qui alterne entre colonnes et lignes, b₀, a₀, b₁, a₁, …, visite une fois chacune des 96 colonnes non nulles et des 96 lignes non nulles, et ne passe que par des cases d’entraînement. Un tel chemin relie chaque ligne à chaque colonne, et ses cases (aᵢ, bᵢ) mettent une case connue dans chaque ligne et chaque colonne ; ensemble, ces deux faits contraignent la méthode au vrai tableau. Les données sont les mêmes dans les deux codages. Ce sont les coordonnées qui font la différence. L’analogie a pourtant une limite : le théorème porte sur une méthode convexe à laquelle on donne les coordonnées des caractères, alors que le réseau n’exécute pas cette méthode et ne reçoit pas ces coordonnées ; comment il les trouve, c’est ce que H2 laisse ouvert.",
        ...ROW_ZERO,
        `L’histoire s’arrêterait là si les scores du réseau étaient une horloge pure. Ils ne le sont pas. Retranchez l’horloge, et ce qui reste contient encore une partie qui ne dépend que de a, une partie qui ne dépend que de b, et un reste qui dépend de toute la case. Contrairement à l’horloge, ces parties ne sont ajustées que sur la moitié d’entraînement, et sur une case cachée rien ne les tient en bride. Sur la case cachée la plus faible de la graine 11, qui est justement (68, 52), l’horloge place la réponse ${fixed(weakest.parts[0], 1)} devant le rival le plus fort, ${weakest.rival}, et les autres parties mangent toute cette avance sauf ${two(weakest.margin)}. Combien elles mangent, graine par graine, c’est la question suivante.`,
      ],
      sources: [
        { label: "Lean : isFlat_divKernel et not_returned_div, le tableau plat de exp(2πi · (a/b)ᵏ / p)", href: lean + "Grokking/FlatSpectrum/TablePart/DivFlat.lean" },
        { label: "Lean : rank_taskKernel_mul_mulChar, le tableau d’un caractère de a × b est de rang 1", href: lean + "Grokking/FlatSpectrum/CharacterBases.lean" },
        { label: "Lean : returned_chi11, la méthode de la norme nucléaire renvoie [χₖ(a/b)] à partir de la moitié d’entraînement de la graine 11", href: lean + "DirichletClocks/Recovery.lean" },
        { label: "Lean : notch_bijOn et clock_right_iff_right, une horloge juste sur une case est juste sur toutes", href: lean + "DirichletClocks/Notches.lean" },
        { label: "Lean : chi_div_of_three, toute case du tableau d’un caractère se déduit de trois autres", href: lean + "DirichletClocks/Candidates.lean" },
      ],
    },
    {
      title: "Qu’est-ce qui mange l’avance de l’horloge ?",
      paragraphs: [
        "Pour voir ce qui se passe sur une case cachée, découpons les scores du réseau en morceaux. Prenons les cases et les candidats où a, b et q sont tous non nuls, là où les logarithmes existent, et retranchons de chaque score le score moyen de sa case. Ce qui reste se découpe en cinq parties : l’horloge f(d), une fonction du seul a/(bq) ; un biais h(q), une fonction du seul candidat ; une partie a, fonction de a et de q ; une partie b, fonction de b et de q ; et un reste, tout ce qui demeure. Chacune s’obtient par une moyenne. L’horloge est la moyenne sur toutes les cases au même cran d, comme pour l’horloge entraînée de la figure 4 ; le biais est la moyenne sur toutes les cases pour un candidat ; la partie a est la moyenne le long d’une ligne, moins le biais, et la partie b la moyenne le long d’une colonne, moins le biais. Ce découpage est de la comptabilité, pas un mécanisme : les parties sont des moyennes des sorties du réseau, pas des morceaux de son câblage.",
        "La marge d’une case se découpe de la même façon. Le score de la réponse moins celui du rival le plus fort est la part de l’horloge plus les parts du biais, de la partie a, de la partie b et du reste. La part de l’horloge est f(0) − f(d) au cran du rival, elle vaut donc au moins la marge de l’horloge, sur toutes les cases à la fois. Les autres parts changent d’une case à l’autre. Avant de lire la suite : sur une case où le réseau s’est entraîné, vous attendez-vous à ce que les parties a, b et le reste aident la réponse ou lui nuisent ? Et sur une case cachée ?",
        LIFTS,
        `Non, et la raison tient en un paragraphe. Prenez la partie a. Sur la case (a, b), elle relève la réponse de A(a, a/b). Fixez une ligne a et faites parcourir à b les 96 colonnes : la réponse a/b parcourt les 96 restes non nuls, une fois chacun. Le relèvement total de la ligne est donc la somme de A(a, q) sur tous les candidats q, qui vaut 0, puisque la partie a une moyenne nulle sur les candidats. Sommée sur tout le tableau, la partie a relève les réponses d’exactement 0. Le même argument vaut colonne par colonne pour la partie b. Pour le reste, le relèvement total sur le tableau vaut 96² fois sa moyenne sur les cases en d = 0, et cette moyenne est nulle, parce que tout ce qui ne dépend que de d est passé dans l’horloge. Ainsi, pour chacune des trois parties, le nombre de cases d’entraînement fois leur relèvement moyen, plus le nombre de cases cachées fois le leur, vaut 0. Hors de la ligne 0, la graine 11 a ${int(4612)} cases d’entraînement et ${int(4604)} cases cachées, des nombres presque égaux, donc les deux moyennes sont presque opposées.`,
        `Tout ce que le réseau apprend au-delà de l’horloge a donc un prix, et c’est la moitié cachée qui le paie. L’entraînement relève chaque réponse d’entraînement par tous les moyens dont il dispose, et chaque fois qu’il se sert pour cela de la partie a, de la partie b ou du reste, il abaisse les réponses cachées du même total. En moyenne, c’est peu : au plus ${two(heldLift)} par partie, sur n’importe quelle graine. Sur une case malchanceuse, cela peut être bien plus.`,
        "La figure 7 montre la facture sur la case la plus malchanceuse de chaque graine, la case cachée de plus petite marge à l’arrêt. La barre bleue est l’avance que l’horloge donne à la réponse sur le rival le plus fort ; chaque barre en dessous ajoute ou retire ce qu’apporte une partie de plus. Avant de regarder, devinez : d’une avance d’horloge d’environ 25, combien reste-t-il ?",
      ],
      dirichlet: "margins",
      closingParagraphs: [
        BILL,
        "Le réseau pourrait-il avoir toutes les cases justes sans l’horloge, par les autres parties seules ? Non, et l’argument est de nouveau une moyenne. Fixez un mauvais cran d. L’avance de l’horloge f(0) − f(d) est la moyenne, sur toutes les cases, du score de la réponse moins le score du candidat situé d crans plus loin. Sur chaque case, cette différence vaut au moins la marge de la case, puisque la marge retranche le rival le plus fort, le pire cas. En moyenne, f(0) − f(d) vaut donc au moins la marge moyenne, pour tout d ≠ 0. La marge de l’horloge vaut ainsi au moins la marge moyenne des cases, qui vaut au moins la plus petite. Si toutes les cases sont justes, l’horloge est juste.",
        "L’image est donc celle d’une course entre deux choses : l’horloge, partagée par toutes les cases et ajustée sur toutes les cases d’entraînement ensemble, et les parties qui ajustent les cases une à une, qui aident la moitié d’entraînement et coûtent à la moitié cachée. À l’arrêt, l’horloge gagne sur chaque case cachée de chaque graine. Sur les plus faibles, pourtant, elle gagne d’un cheveu. Un cheveu, est-ce que ça tient ?",
      ],
      table: MARGIN_TABLE,
      sources: [
        { label: "Lean : lift_balance et mean_margin_le_clock, les relèvements nuls et l’avance de l’horloge sur la marge moyenne", href: lean + "DirichletClocks/Ledger.lean" },
      ],
    },
    {
      title: "La réponse reste-t-elle juste ?",
      paragraphs: [
        `Chaque graine a été entraînée jusqu’à répondre juste à toutes les cases, dans les deux moitiés, pendant ${int(1000)} époques d’affilée, et arrêtée là. Cette règle est la nôtre, pas une loi de la nature : rien en elle ne promet l’époque suivante. L’entraînement ne regarde jamais la moitié cachée, et la figure 7 a montré que ce qu’il apprend en plus de l’horloge fait baisser les réponses cachées. Certaines sont à un cheveu au-dessus de la ligne. Nous avons donc laissé deux graines, 23 et 31, tourner ${int(1000)} époques au-delà de leur arrêt.`,
        `Existe-t-il un seul nombre à surveiller qui garantirait les ${int(4656)} réponses cachées d’un coup, sans les vérifier une à une ? Essayez de le trouver avant de lire la suite. Un indice : pensez à ce qu’une seule case fausse fait à une moyenne.`,
        `Il existe, et c’est la perte sur la moitié cachée : la moyenne de −ln p_réponse sur les cases cachées, la même entropie croisée que l’entraînement minimise sur l’autre moitié. Supposons qu’une case cachée soit fausse, donc qu’un rival obtienne un score au moins aussi élevé que la réponse. Softmax donne alors au rival au moins autant de probabilité qu’à la réponse, donc la réponse reçoit au plus 1/2, et cette case à elle seule a une perte d’au moins ln 2. Toutes les autres pertes sont positives. La moyenne sur les ${int(4656)} cases cachées vaut donc au moins ${THRESHOLD} ≈ ${fixed(1.49)} × 10⁻⁴. Dans l’autre sens : dès que la perte sur la moitié cachée est sous ${THRESHOLD}, toutes les réponses cachées sont justes. C’est tout l’argument, et il n’a besoin de rien savoir du réseau.`,
        "La figure 8 trace la perte sur la moitié cachée des dix graines, avec le seuil en pointillé ; la bande du dessous marque chaque époque où une réponse est fausse dans l’une ou l’autre moitié. Elle s’ouvre sur la graine 23. Regardez ensuite les graines 53, 43 et 31.",
      ],
      dirichlet: "loss",
      closingParagraphs: [SEED_23, CROSSED, H1],
      table: HOLD_TABLE,
      sources: [
        { label: "Lean : forall_correct_of_mean_lt, une perte sur la moitié cachée sous ln 2 / N rend juste chaque réponse cachée", href: lean + "DirichletClocks/Certificate.lean" },
        { label: "Lean : abs_score_le et crossEntropy_score_gt, aucun score ne dépasse (2 + 1/√2) · 128 en valeur absolue, donc la perte de chaque case reste au-dessus de 10⁻²⁹⁹", href: lean + "DirichletClocks/LossFloor.lean" },
      ],
    },
    {
      title: "Qu’est-ce qui reste ouvert ?",
      paragraphs: [
        "Voici où en sont les choses. Les arguments de cette note sont démontrés en Lean ; les nombres qu’elle lit dans les entraînements sont des mesures, pas des théorèmes ; et deux énoncés sont des hypothèses de travail, étayées par les dix graines mais pas démontrées. Le tableau les range.",
      ],
      table: STATUS_TABLE,
      closingParagraphs: [
        `La lacune la plus profonde est celle que H2 masque. Rien dans Capri-Micro ne connaît les logarithmes, les racines primitives ou Dirichlet. Sa perte est une somme de termes softmax sur ${int(4656)} cases, et ses neurones additionnent un plongement de a à un plongement tourné de b, puis courbent la somme. Pourtant, dès l’époque 250, l’essentiel de la force des neurones de la graine 11 se trouve dans des neurones qui lisent chacun un caractère, avec leurs phases alignées. Quelque chose dans le gradient de cette perte préfère les caractères, et nous n’avons pas trouvé quoi.`,
        "La question pour finir est donc celle que la figure 5 a soulevée. Quand un réseau qui ne sait qu’additionner et courber est entraîné sur la moitié d’un tableau de division, pourquoi va-t-il chercher les ondes que Dirichlet a construites pour compter les nombres premiers ?",
      ],
      sources: [
        { label: "Lean : Transformer.DirichletClocks, les arguments de la note, module par module", href: lean + "DirichletClocks.lean" },
      ],
    },
  ],
};

export const dirichletClocksFr: Article = mapStrings(article, frenchSpacing);
