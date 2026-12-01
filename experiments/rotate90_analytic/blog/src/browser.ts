import { findArticle } from "./articles.ts";
import { initialState, routeToHash } from "./core.ts";
import type { Route } from "./core.ts";
import { createStore } from "./store.ts";

function titleFor(route: Route) {
  if (route.page === "article") return findArticle(route.id)?.title + " | Field Notes";
  return "Field Notes";
}

export function startBrowser(host: Window) {
  function replaceArticleHash(route: Route) {
    if (route.page !== "article") return;
    const hash = routeToHash(route);
    if (host.location.hash !== hash) host.history.replaceState(null, "", hash);
  }

  const initial = initialState(host.location.hash);
  const store = createStore(initial);
  let readingLocation = false;
  replaceArticleHash(initial.route);
  host.document.title = titleFor(initial.route);

  store.subscribe(({ route }, previous) => {
    if (route === previous.route) return;
    const hash = routeToHash(route);
    if (!readingLocation && host.location.hash !== hash) {
      host.history.pushState(null, "", hash);
    }
    host.document.title = titleFor(route);
    host.scrollTo(0, 0);
  });

  const syncLocation = () => {
    readingLocation = true;
    try {
      store.send({ type: "location-changed", hash: host.location.hash });
      replaceArticleHash(store.getState().route);
    } finally {
      readingLocation = false;
    }
  };
  host.addEventListener("popstate", syncLocation);
  host.addEventListener("hashchange", syncLocation);
  return store;
}
