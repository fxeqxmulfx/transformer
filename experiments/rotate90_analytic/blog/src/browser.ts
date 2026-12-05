import { findArticle } from "./articles.ts";
import { initialState, routeToHash } from "./core.ts";
import type { DivisionResults, Route } from "./core.ts";
import { createStore } from "./store.ts";

function titleFor(route: Route) {
  if (route.page === "article") return findArticle(route.id)?.title + " | Field Notes";
  return "Field Notes";
}

export function startBrowser(host: Window) {
  const initial = initialState(host.location.hash);
  const store = createStore(initial);
  let readingLocation = false;
  let requestedDivisionResults = false;
  function replaceArticleAlias(route: Route) {
    if (route.page !== "article") return;
    const hash = routeToHash(route);
    if (host.location.hash !== hash) host.history.replaceState(host.history.state, "", hash);
  }
  replaceArticleAlias(initial.route);
  host.document.title = titleFor(initial.route);

  async function loadDivisionResults(route: Route) {
    if (requestedDivisionResults || route.page !== "article"
      || !findArticle(route.id)?.sections.some((section) => section.capriMilliGraph === "division")) return;
    requestedDivisionResults = true;
    const results = await host.fetch(import.meta.env.BASE_URL + "milli-division-results.json")
      .then((response) => response.ok ? response.json() as Promise<DivisionResults> : null)
      .catch(() => null);
    store.send({ type: "load-division-results", results });
  }

  store.subscribe(({ route }, previous) => {
    if (route === previous.route) return;
    const hash = routeToHash(route);
    if (!readingLocation && host.location.hash !== hash) {
      host.history.pushState(null, "", hash);
    }
    host.document.title = titleFor(route);
    host.scrollTo(0, 0);
    void loadDivisionResults(route);
  });

  const syncLocation = () => {
    readingLocation = true;
    try {
      store.send({ type: "location-changed", hash: host.location.hash });
      replaceArticleAlias(store.getState().route);
    } finally {
      readingLocation = false;
    }
  };
  host.addEventListener("popstate", syncLocation);
  host.addEventListener("hashchange", syncLocation);
  void loadDivisionResults(initial.route);
  return store;
}
