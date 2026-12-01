import { findArticle } from "./articles.ts";
import { initialState, routeToHash } from "./core.ts";
import type { Route } from "./core.ts";
import { createStore } from "./store.ts";

const savedKey = "rotate90-field-notes:saved";

function loadSaved(host: Window): unknown {
  try {
    return JSON.parse(host.localStorage.getItem(savedKey) ?? "[]") as unknown;
  } catch {
    return [];
  }
}

function titleFor(route: Route) {
  if (route.page === "article") return findArticle(route.id)?.title + " | Field Notes";
  return route.page === "saved" ? "Saved notes | Field Notes" : "Field Notes";
}

export function startBrowser(host: Window) {
  let previous = initialState(host.location.hash, loadSaved(host));
  const store = createStore(previous);
  let timer: number | undefined;
  host.document.title = titleFor(previous.route);

  store.subscribe((state, message) => {
    if (state.route !== previous.route) {
      const hash = routeToHash(state.route);
      if (message.type !== "location-changed" && host.location.hash !== hash) {
        host.history.pushState(null, "", hash);
      }
      host.document.title = titleFor(state.route);
      host.scrollTo(0, 0);
    }
    if (state.saved !== previous.saved) {
      try {
        host.localStorage.setItem(savedKey, JSON.stringify(state.saved));
      } catch {
        // Session state remains available if storage is disabled.
      }
    }
    if (state.demo !== previous.demo) {
      host.clearTimeout(timer);
      if (state.demo.playing) {
        timer = host.setTimeout(() => store.send({ type: "tick-demo" }), 950);
      }
    }
    previous = state;
  });

  const syncLocation = () => store.send({ type: "location-changed", hash: host.location.hash });
  host.addEventListener("popstate", syncLocation);
  host.addEventListener("hashchange", syncLocation);
  return store;
}
