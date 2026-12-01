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
button or browser history
                │ typed Message
                ▼
             store.send
                │ transition(state, message)
                ▼
           next snapshot
          ┌─────┴─────┐
          ▼           ▼
        React      history
```

- `src/core.ts` contains the navigation state, messages and pure transition.
- `src/store.ts` publishes a snapshot when a transition changes it. A consumer can subscribe without importing React or a browser API.
- `src/browser.ts` adapts the address bar. Browser navigation enters through the same message path as button clicks.
- React reads navigation snapshots through `useSyncExternalStore`. Article figures keep their controls local to each figure.
- Edit `src/articles.ts` to add or revise a note. Article links use hash routes, which work on a static server without rewrite rules.

The normalization article reads the local projected sweep and replay `summary.csv`,
`protocol.txt`, and selected `curve.csv` files under `../runs` when Vite builds the
site. Rebuild to include newly saved observations. Missing values display as `inf`,
so the blog also builds without experiment artifacts.
