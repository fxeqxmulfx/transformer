import { describe, expect, it } from "vitest";
import { articleLanguages, articles, findArticle } from "./articles.ts";
import type { Article } from "./articles.ts";
import { routeFromHash, routeToHash } from "./core.ts";
import { runs } from "./dirichlet-runs.ts";
import { clockPresets, clockView, presetLabel } from "./figures/dirichlet-clock.ts";
import { lossView } from "./figures/dirichlet-loss.ts";
import { marginsView } from "./figures/dirichlet-margins.ts";
import { neuronView } from "./figures/dirichlet-neurons.ts";
import { tableView } from "./figures/dirichlet-table.ts";
import { dirichletText } from "./figures/dirichlet-text.ts";
import { walkView } from "./figures/dirichlet-walk.ts";
import { chrome, frenchSpacing, languages, nbsp as NBSP, numbers } from "./i18n.ts";

/** The narrow no-break space that French puts before ; ? ! % and between digit groups. */
const THIN = String.fromCharCode(0x202f);

/** Every piece of text a reader sees in an article. */
function texts(article: Article): string[] {
  return [
    article.title,
    article.lead,
    ...article.sections.flatMap((section) => [
      section.title,
      ...section.paragraphs,
      ...(section.closingParagraphs ?? []),
      ...(section.footnotes ?? []),
      ...(section.sources ?? []).map((source) => source.label),
      ...(section.table ? [section.table.caption, ...section.table.headings, ...section.table.rows.flat()] : []),
    ]),
  ];
}

/** Everything in an article but its words: figures, links and the shape of its tables. */
function skeleton(article: Article) {
  return {
    id: article.id,
    topic: article.topic,
    minutes: article.minutes,
    sections: article.sections.map((section) => ({
      paragraphs: section.paragraphs.length,
      closing: section.closingParagraphs?.length ?? 0,
      footnotes: section.footnotes?.length ?? 0,
      dirichlet: section.dirichlet,
      selectiveReplay: section.selectiveReplay,
      replayContinuation: section.replayContinuation,
      equation: section.equation,
      related: section.relatedArticle,
      sources: section.sources?.map((source) => source.href),
      table: section.table && { headings: section.table.headings.length, rows: section.table.rows.map((row) => row.length) },
    })),
  };
}

const translated = articles.flatMap((original) =>
  articleLanguages(original.id)
    .filter((lang) => lang !== "en")
    .map((lang) => ({ original, lang, article: findArticle(original.id, lang)! })),
);

describe("translations", () => {
  it("offers Capri-RL v2 in English only", () => {
    expect(articleLanguages("capri-rl-v2")).toEqual(["en"]);
  });

  it("exist for the Dirichlet note in every language", () => {
    expect(articleLanguages("capri-micro-dirichlet-clocks")).toEqual([...languages]);
  });

  it.each(translated.map(({ original, lang, article }) => [original.id, lang, original, article] as const))(
    "%s in %s keeps the original's figures, links, tables and TL;DR",
    (_, __, original, article) => {
      expect(skeleton(article)).toEqual(skeleton(original));
      expect(article.sections[0].title).toBe("TL;DR");
      expect(article.updatedAt >= article.createdAt).toBe(true);
    },
  );

  it.each(translated.map(({ original, lang, article }) => [original.id, lang, article] as const))("%s in %s has no unfilled values", (_, __, article) => {
    for (const text of texts(article)) expect(text).not.toMatch(/undefined|NaN|\$\{|\bnull\b/);
  });

  it.each(translated.map(({ original, lang, article }) => [original.id, lang, original, article] as const))(
    "%s in %s translates every paragraph",
    (_, __, original, article) => {
      // A reference to a paper by one author keeps its name and English title in every language.
      const reference = /\(arXiv \d{4}\.\d{4,5}\)$/;
      const oneAuthor = (text: string) => reference.test(text) && !/ et al\.|^[^,]*, [^,]* and /.test(text);
      const english = new Set(
        texts(original).filter((text) => text.length > 40 && !text.startsWith("Lean:") && !oneAuthor(text)),
      );
      for (const text of texts(article)) expect(english.has(text)).toBe(false);
    },
  );
});

describe("numbers", () => {
  it("are written the English way in English", () => {
    const n = numbers("en");
    expect([n.int(4656), n.fixed(-0.5), n.fixed(-0.001), n.plus(0.42), n.scientific(1.49e-4)]).toEqual(["4,656", "−0.50", "0.00", "+0.42", "1.5 × 10⁻⁴"]);
    expect(n.complex({ x: 96, y: -0.001 })).toBe("96.00 + 0.00i");
  });

  it("take a decimal comma and spaced digit groups in Russian", () => {
    const n = numbers("ru");
    expect([n.int(4656), n.fixed(-0.5), n.plus(0.42), n.scientific(1.49e-4)]).toEqual(["4 656", "−0,50", "+0,42", "1,5 × 10⁻⁴"]);
  });

  it("take a decimal comma and thin digit groups in French", () => {
    const n = numbers("fr");
    expect([n.int(4656), n.fixed(-0.5), n.plus(0.42), n.scientific(1.49e-4)]).toEqual([`4${THIN}656`, "−0,50", "+0,42", "1,5 × 10⁻⁴"]);
  });

  it("take a decimal point and comma groups in Japanese", () => {
    const n = numbers("ja");
    expect([n.int(4656), n.fixed(-0.5), n.plus(0.42), n.scientific(1.49e-4)]).toEqual(["4,656", "−0.50", "+0.42", "1.5 × 10⁻⁴"]);
  });
});

describe("French text", () => {
  const french = translated.filter(({ lang }) => lang === "fr").flatMap(({ article }) => texts(article));

  it("has no-break spaces before : ; ? ! % and inside « »", () => {
    expect(french.length).toBeGreaterThan(0);
    for (const text of french) expect(text).not.toMatch(/ [:;?!%»]|« /);
  });

  it("is spaced by frenchSpacing", () => {
    expect(frenchSpacing("« a » : b ; c ? 5 %")).toBe(`«${NBSP}a${NBSP}»${NBSP}: b${THIN}; c${THIN}? 5${THIN}%`);
  });
});

describe("the figures in every language", () => {
  const views = (lang: (typeof languages)[number]) => [
    ...[0, 5, 96].map((steps) => walkView(steps, 0, lang).readout),
    clockView([1], false, lang).readout,
    clockView([], true, lang).readout,
    ...clockPresets.map((preset) => presetLabel(preset.label, lang)),
    ...[0, 1, 2, 3].flatMap((unit) => [neuronView(unit, 0, lang).readout, neuronView(unit, 3, lang).cohort, ...neuronView(unit, 0, lang).panels.map((panel) => panel.name)]),
    ...tableView(1, 68, 52, runs.held, lang).readout,
    ...tableView(0, 0, 5, runs.held, lang).readout,
    ...marginsView(runs.seeds, lang).rows.flatMap((row) => [row.name.text, row.margin.text, ...row.bars.map((bar) => bar.title)]),
    ...runs.seeds.flatMap((run) => lossView(run.seed, runs.seeds, lang).readout),
  ];

  it.each([...languages])("fill every readout in %s", (lang) => {
    for (const text of views(lang)) expect(text).not.toMatch(/undefined|NaN|\$\{/);
  });

  it.each(languages.filter((lang) => lang !== "en"))("translate the readouts into %s", (lang) => {
    const english = views("en");
    const own = views(lang);
    const words = own.filter((text, i) => /[a-z]{4}/i.test(english[i]) && text === english[i] && !/^[fχ(]/.test(text));
    expect(words).toEqual([]);
    expect(dirichletText[lang].roots.caption).not.toBe(dirichletText.en.roots.caption);
    expect(chrome[lang].journal).not.toBe("");
  });
});

describe("navigation to a translation", () => {
  const id = "capri-micro-dirichlet-clocks";

  it.each(languages.filter((lang) => lang !== "en"))("round-trips the %s version", (lang) => {
    const hash = `#/notes/${id}/${lang}`;
    expect(routeFromHash(hash)).toEqual({ page: "article", id, lang });
    expect(routeToHash(routeFromHash(hash))).toBe(hash);
  });

  it.each([`#/notes/${id}/en`, `#/notes/${id}/xx`, "#/notes/capri-milli-v2/ru", "#/topic/experiments/ru"])("opens the journal for %s", (hash) => {
    expect(routeFromHash(hash)).toEqual({ page: "journal", filter: "all" });
  });
});
