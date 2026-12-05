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

for (const path of pages) {
  const html = await read(path + "index.html");
  const url = new URL(path, site);
  assert.match(html, /<h1\b[^>]*>[^<]+<\/h1>/);
  if (path.startsWith("notes/")) {
    assert.match(html, /<article\b/);
    assert.match(html, /TL;DR/);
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
console.log("Verified static HTML and local links for " + pages.length + " journal, topic and article URLs.");
