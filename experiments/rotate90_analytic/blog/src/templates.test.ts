import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";

/** Every Marko template under `src`, with its path relative to `src`. */
function templates(dir = "src"): { path: string; source: string }[] {
  return readdirSync(dir, { withFileTypes: true }).flatMap((entry) => {
    const path = join(dir, entry.name);
    if (entry.isDirectory()) return templates(path);
    return entry.name.endsWith(".marko") ? [{ path, source: readFileSync(path, "utf8") }] : [];
  });
}

/** A template that re-renders in the browser: it handles events, keeps state, or reads the store. */
const updatesInBrowser = (source: string) => /\bon[A-Z]\w*=|<let\/|<store-slice\b/.test(source);

/** The names a template imports, as values, from a translation table: `*-text.ts` or `i18n.ts`. */
function translationImports(source: string): string[] {
  return [...source.matchAll(/^import \{([^}]*)\} from "[^"]*(?:-text|i18n)\.ts"/gm)].flatMap((match) =>
    match[1].split(",").map((name) => name.trim()).filter((name) => name && !name.startsWith("type ")),
  );
}

describe("templates that update in the browser", () => {
  // Marko 6 resumes a page from the values the server serialized, and it drops functions when it
  // serializes an object. A `<const>` that holds a translation table, whose entries include
  // functions such as `roots.laid`, reached the browser without them, and the first update of the
  // figure threw: every interactive figure of the Dirichlet note froze that way. Read the table at
  // each use.
  it("read their translation tables at each use, never through a <const>", () => {
    const offenders = templates()
      .filter(({ source }) => updatesInBrowser(source))
      .flatMap(({ path, source }) => {
        const names = translationImports(source);
        if (!names.length) return [];
        const table = new RegExp(`<const/[^=]+=\\(?\\s*(?:${names.join("|")})\\b`);
        return source.split("\n").flatMap((line, index) => (table.test(line) ? [`${path}:${index + 1}: ${line.trim()}`] : []));
      });
    expect(offenders).toEqual([]);
  });

  it("include the Dirichlet figures, so the rule above reaches them", () => {
    const figures = templates().filter(({ path }) => /dirichlet-[a-z]+\.marko$/.test(path));
    expect(figures.length).toBe(8);
    for (const { path, source } of figures) expect([path, translationImports(source)]).toEqual([path, ["dirichletText"]]);
    const updating = figures.filter(({ source }) => updatesInBrowser(source)).map(({ path }) => path.replace(/.*dirichlet-|\.marko$/g, ""));
    expect(updating.sort()).toEqual(["characters", "clock", "loss", "neurons", "roots", "table", "walk"]);
  });
});
