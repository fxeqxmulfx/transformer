import { findArticle } from "./articles.ts";
import { initialState, routeToHash } from "./core.ts";
import type { Route } from "./core.ts";
import { createStore } from "./store.ts";

function titleFor(route: Route) {
  if (route.page === "article") return findArticle(route.id)?.title + " | Field Notes";
  return "Field Notes";
}

export function startBrowser(host: Window) {
  const initial = initialState(host.location.hash);
  const store = createStore(initial);
  host.document.title = titleFor(initial.route);

  store.subscribe((state, message) => {
    const hash = routeToHash(state.route);
    if (message.type !== "location-changed" && host.location.hash !== hash) {
      host.history.pushState(null, "", hash);
    }
    host.document.title = titleFor(state.route);
    host.scrollTo(0, 0);
  });

  const syncLocation = () => store.send({ type: "location-changed", hash: host.location.hash });
  host.addEventListener("popstate", syncLocation);
  host.addEventListener("hashchange", syncLocation);
  return store;
}
