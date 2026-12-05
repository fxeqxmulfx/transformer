/** Old bookmarks reach the server as a request for the journal homepage. */
export function redirectBookmark(host: Window, home: string) {
  const match = /^#\/(?:(notes|topic)\/([a-z0-9-]+))?\/?$/.exec(host.location.hash);
  if (!match) return;
  const slug = match[1] === "notes" && match[2] === "capri-nvfp4" ? "capri-four-bit-training" : match[2];
  const target = new URL(home + (match[1] ? match[1] + "/" + slug + "/" : ""), host.location.href);
  target.search = host.location.search;
  host.location.replace(target.href);
}
