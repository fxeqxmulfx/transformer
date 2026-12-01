import { findArticle } from "./articles.ts";
import { initialState, routeToHash } from "./core.ts";
import type { Route } from "./core.ts";
import { createStore } from "./store.ts";

function titleFor(route: Route) {
  if (route.page === "article") return findArticle(route.id)?.title + " | Field Notes";
  return "Field Notes";
}

export function startBrowser(host: Window) {
  let previous = initialState(host.location.hash);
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
