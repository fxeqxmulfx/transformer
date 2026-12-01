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

The mask graph and scale comparison read the versioned
`src/embedding-grid.csv` snapshot. It contains all 36,864 mask summaries
from the completed width-32 ReLU sweep, with a 1,000-update cap. The
production build is a static frontend and can be hosted on GitHub Pages.

To refresh the snapshot explicitly, run `./snapshot-embedding-grid.sh`
with SQLite installed and the exported database in `../runs/`. The
script also accepts a database path as its first argument. Commit the
updated CSV with the frontend so both the build and the deployed page
have their data in a fresh checkout.
