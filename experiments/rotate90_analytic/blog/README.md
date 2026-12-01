# Field Notes

A local research blog built with React, TypeScript and Vite.

```sh
npm ci
npm run dev
```

`npm run build` type-checks the app and produces a static site in `dist/`.
`npm run preview` serves the production build locally.

## State and effects

```text
button, browser history or timer
                │ typed Message
                ▼
             store.send
                │ transition(state, message)
                ▼
           next snapshot
          ┌─────┼─────────┐
          ▼     ▼         ▼
        React  history  bookmarks
```

- `src/core.ts` contains the state, messages and pure transition. Its figure calculation uses a fixed illustrative activation and the depth-256 gain from the Rotate90 experiment.
- `src/store.ts` publishes a snapshot when a transition changes it. A consumer can subscribe without importing React or a browser API.
- `src/browser.ts` adapts the address bar, local storage and the replay timer. Timer ticks and browser navigation enter through the same message path as button clicks.
- React reads snapshots through `useSyncExternalStore`. The canvas and CSS interpolate between the selected figure stages. Each figure advances by explicit controls or by replay.
- Edit `src/articles.ts` to add or revise a note. Article links use hash routes, which work on a static server without rewrite rules.

The normalization graph reads the local projected sweep and replay `summary.csv`
and `protocol.txt` files under `../runs` when Vite builds the site. Rebuild to
include newly saved summaries. Missing scores display as `inf`, so the blog also
builds without experiment artifacts.
