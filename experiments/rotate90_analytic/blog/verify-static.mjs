import assert from "node:assert/strict";
import { access, copyFile, readFile, readdir } from "node:fs/promises";
import { join } from "node:path";

const root = "dist/public";
const site = new URL(process.env.BASE_URL || "/transformer/", "https://field-notes.test");
const read = (path) => readFile(join(root, path), "utf8");
const home = await read("index.html");
const sections = ["notes", "topic"];
const pages = [""];

for (const section of sections) {
  const prefix = "./" + section + "/";
  const links = new Set([...home.matchAll(/<a\b[^>]*\bhref="([^"]*)"/g)]
    .map(match => match[1]).filter(href => href.startsWith(prefix)));
  const directories = await readdir(join(root, section), { withFileTypes: true });
  assert.ok(links.size, "Missing " + section + " links in journal HTML");
  assert.deepEqual(new Set(directories.filter(dir => dir.isDirectory()).map(dir => prefix + dir.name + "/")), links);
  pages.push(...Array.from(links, href => href.slice(2)));
}

// Translations are reached through each note's language links, which also fix each page's language.
const languageOf = new Map(pages.map(path => [path, "en"]));
for (let i = 0; i < pages.length; i++) {
  const path = pages[i];
  const html = await read(path + "index.html");
  const url = new URL(path, site);
  assert.match(html, /<h1\b[^>]*>[^<]+<\/h1>/);
  assert.match(html, new RegExp(`<html lang="?${languageOf.get(path)}[\\s">]`), url.pathname + " has the wrong language");
  if (path.startsWith("notes/")) {
    assert.match(html, /<article\b/);
    assert.match(html, /TL;DR/);
    for (const [, href, lang] of html.matchAll(/<a\b[^>]*\bhref="?([^"\s>]*)"?[^>]*\bhreflang="?([a-z-]+)/g)) {
      const target = decodeURIComponent(new URL(href, url).pathname.slice(site.pathname.length));
      if (languageOf.has(target)) assert.equal(languageOf.get(target), lang, target + " is linked under two languages");
      else {
        languageOf.set(target, lang);
        pages.push(target);
      }
    }
  }
  for (const [, attribute] of html.matchAll(/\b(?:href|src)="([^"]+)"/g)) {
    const link = new URL(attribute, url);
    if (link.origin !== site.origin) continue;
    assert.ok(link.pathname.startsWith(site.pathname), url.pathname + " links outside the deployment base");
    const relative = decodeURIComponent(link.pathname.slice(site.pathname.length));
    const file = relative.endsWith("/") || !relative ? relative + "index.html" : relative;
    await access(join(root, file)).catch(() => assert.fail(url.pathname + " links to missing " + file));
  }
}

// GitHub Pages serves this exact filename for unknown paths.
await copyFile(join(root, "404/index.html"), join(root, "404.html"));
console.log("Verified static HTML and local links for " + pages.length + " journal, topic, article and translation URLs.");
