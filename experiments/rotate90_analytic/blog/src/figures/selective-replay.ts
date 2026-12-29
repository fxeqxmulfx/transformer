import type { State } from "../core.ts";
import { numbers, type Lang } from "../i18n.ts";

type Replay = State["selectiveReplay"];

// The next-bit weights from the four sampled answers 11, 10, 00, 00.
const weights = {
  root: { one: 1 / 3, mass: 0, label: "0" },
  zero: { one: 0, mass: -1 / 3, label: "−1/3" },
  one: { one: 1 / 2, mass: 1 / 3, label: "+1/3" },
};

export function replayPoint({ branch, logit }: Replay) {
  const { one, mass } = weights[branch];
  const probability = 1 / (1 + Math.exp(-logit));
  const partitionChange = Math.log1p(Math.exp(logit)) - Math.LN2;
  const ordinary = one * logit - mass * partitionChange;
  const centered = (one - mass / 2) * logit;
  return {
    probability, ordinary, centered,
    selective: mass < 0 ? centered : ordinary,
    slope: one - mass * (mass < 0 ? 0.5 : probability),
    penalty: Math.max(0, -mass) * (partitionChange - logit / 2),
  };
}

const horizontal = (logit: number) => 220 + 60 * logit;
const vertical = (change: number) => 116 - 78 * change;

function curves(branch: Replay["branch"]) {
  const points = Array.from({ length: 121 }, (_, index) => {
    const logit = (index - 60) / 20;
    return { logit, ...replayPoint({ branch, logit }) };
  });
  function path(method: "ordinary" | "centered" | "selective") {
    return points.map(point =>
      `${horizontal(point.logit)},${vertical(point[method]).toFixed(2)}`
    ).join(" ");
  }
  return {
    selected: path("selective"),
    comparison: branch === "root" ? undefined : path(branch === "zero" ? "ordinary" : "centered"),
  };
}

const plots = { root: curves("root"), zero: curves("zero"), one: curves("one") };

export function replayView(replay: Replay, language: Lang) {
  const { branch, logit } = replay;
  const point = replayPoint(replay);
  const { fixed, plus } = numbers(language);
  const words = (english: string, russian: string) => language === "ru" ? russian : english;
  const centered = words("full centering", "полное центрирование");
  const ordinary = words("ordinary score", "обычный скор");
  const legend = branch === "root" ? words("all three agree", "все три совпадают")
    : branch === "zero" ? centered : ordinary;
  return {
    branches: [
      { key: "root", name: words("First bit", "Первый бит") },
      { key: "zero", name: words("After 0", "После 0") },
      { key: "one", name: words("After 1", "После 1") },
    ] as const,
    caption: words("How the objective changes as one logit moves", "Как меняется цель при сдвиге одного логита"),
    prefix: words("Prefix", "Префикс"),
    legend: `Capri-RL v2 · ${legend}`,
    alternative: branch === "zero" ? ordinary : centered,
    description: branch === "root" ? words("One straight line.", "Одна прямая.")
      : branch === "zero" ? words("The green tangent lies below the convex curve.", "Зелёная касательная лежит под выпуклой кривой.")
      : words("The green concave curve lies below its tangent.", "Вогнутая зелёная кривая лежит под касательной."),
    plot: plots[branch],
    ticks: [-3, -2, -1, 0, 1, 2, 3].map(value => ({ position: horizontal(value), label: fixed(value, 0) })),
    levels: [-1, 0, 1].map(value => ({ position: vertical(value), label: fixed(value, 0) })),
    marker: { horizontal: horizontal(logit), vertical: vertical(point.selective) },
    logit: words("Logit", "Логит") + " z = " + fixed(logit, 3),
    mass: "M = " + weights[branch].label,
    readout: [
      `p(1) = ${fixed(point.probability, 3)}`,
      `ΔJ = ${plus(point.selective, 3)}`,
      words("Slope", "Наклон") + " " + plus(point.slope, 3),
      words("KL penalty", "Штраф KL") + " " + fixed(point.penalty, 3),
    ],
  };
}
